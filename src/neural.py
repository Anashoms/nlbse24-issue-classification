"""Transformer models: fine-tuned RoBERTa-base and SetFit (all-mpnet-base-v2). Runs on Apple MPS, CUDA or CPU.

    python neural.py roberta [main|ablation]     # or: setfit
Already finished runs (results/runs/*.jsonl) are skipped.
"""
import copy
import gc
import logging
import os
import random
import sys
import time
import warnings

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import torch
from sklearn.metrics import f1_score

from common import LABELS, done_keys, inner_split, is_main, make_split, plan, run_key, save_run
from data import ROOT

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

ROBERTA = "FacebookAI/roberta-base"
MPNET = "sentence-transformers/all-mpnet-base-v2"
# Configuration fixed with a diagnosis on a training/validation split (results/logs/roberta_config_diagnosis.txt).
# The organisers' template trains 10 epochs; here: 8 epochs (<= 500 training issues) or 4 (larger sets),
# and the epoch with the best validation macro-F1 is kept.
ROBERTA_CFG = dict(lr=2e-5, batch_size=16, warmup=0.1, weight_decay=0.01, epochs_small=8, epochs_large=4)
SETFIT_CFG = dict(batch_size=16, num_epochs=1, num_iterations=1)       # template uses 20; reduced, see paper
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def free():
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- RoBERTa
_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(ROBERTA)
    return _tok


def batches(ids, labels, order, bs):
    pad = tokenizer().pad_token_id
    for s in range(0, len(order), bs):
        sel = order[s:s + bs]
        width = max(len(ids[i]) for i in sel)
        width = min(((width + 31) // 32) * 32, 512)      # few distinct shapes -> fast on MPS
        x = torch.full((len(sel), width), pad, dtype=torch.long)
        m = torch.zeros((len(sel), width), dtype=torch.long)
        for j, i in enumerate(sel):
            x[j, :len(ids[i])] = torch.tensor(ids[i]); m[j, :len(ids[i])] = 1
        y = torch.tensor([labels[i] for i in sel]) if labels is not None else None
        yield x.to(DEVICE), m.to(DEVICE), (None if y is None else y.to(DEVICE))


def predict_logits(model, ids, bs=32):
    model.eval()
    order = np.argsort([len(i) for i in ids])
    out = np.zeros((len(ids), len(LABELS)), dtype=np.float32)
    with torch.inference_mode():
        k = 0
        for x, m, _ in batches(ids, None, list(order), bs):
            logits = model(input_ids=x, attention_mask=m).logits.float().cpu().numpy()
            out[order[k:k + len(logits)]] = logits
            k += len(logits)
    return out


def run_roberta(cfg, tr, te):
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    set_seed(cfg["seed"])
    tok = tokenizer()
    fit, val = inner_split(tr, cfg["seed"])
    enc = lambda d: tok(list(d.text), truncation=True, max_length=cfg["max_len"])["input_ids"]
    lab = lambda d: [LABELS.index(l) for l in d.label]
    ids, y = enc(fit), lab(fit)
    val_ids, val_y = enc(val), lab(val)
    model = AutoModelForSequenceClassification.from_pretrained(ROBERTA, num_labels=len(LABELS)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=ROBERTA_CFG["lr"], weight_decay=ROBERTA_CFG["weight_decay"])
    bs = ROBERTA_CFG["batch_size"]
    epochs = ROBERTA_CFG["epochs_small"] if len(fit) <= 500 else ROBERTA_CFG["epochs_large"]
    steps = int(np.ceil(len(ids) / bs)) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(ROBERTA_CFG["warmup"] * steps), steps)
    rng = np.random.default_rng(cfg["seed"])
    best, best_state, best_epoch, history = -1.0, None, 0, []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        for x, m, t in batches(ids, y, list(rng.permutation(len(ids))), bs):
            loss = model(input_ids=x, attention_mask=m, labels=t).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        score = f1_score(val_y, predict_logits(model, val_ids).argmax(1), average="macro")
        history.append(round(float(score), 4))
        if score >= best:
            best, best_epoch = score, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    train_s = time.time() - t0
    t1 = time.time()
    pred = [LABELS[i] for i in predict_logits(model, enc(te)).argmax(1)]
    infer_s = time.time() - t1
    n_params = sum(p.numel() for p in model.parameters())
    del model, opt, best_state
    free()
    return pred, dict(train_s=round(train_s, 2), infer_s=round(infer_s, 2), val_history=history,
                      epochs=epochs, best_epoch=best_epoch, n_params=n_params)


# ---------------------------------------------------------------- SetFit
def run_setfit(cfg, tr, te):
    from datasets import Dataset, disable_progress_bars
    from setfit import SetFitModel, Trainer, TrainingArguments
    disable_progress_bars()
    set_seed(cfg["seed"])
    model = SetFitModel.from_pretrained(MPNET, labels=LABELS)
    model.to(DEVICE)
    model.model_body.max_seq_length = cfg["max_len"]
    args = TrainingArguments(output_dir=str(ROOT / ".cache" / "setfit"), seed=cfg["seed"], save_strategy="no",
                             report_to="none", show_progress_bar=False, logging_strategy="no", **SETFIT_CFG)
    train = Dataset.from_dict({"text": list(tr.text), "label": list(tr.label)})
    trainer = Trainer(model=model, args=args, train_dataset=train)
    t0 = time.time()
    trainer.train()
    train_s = time.time() - t0
    t1 = time.time()
    pred = [str(p) for p in model.predict(list(te.text), batch_size=32, show_progress_bar=False)]
    infer_s = time.time() - t1
    n_params = sum(p.numel() for p in model.model_body.parameters())
    del model, trainer
    free()
    return pred, dict(train_s=round(train_s, 2), infer_s=round(infer_s, 2), n_params=n_params)


def main(name, stage="all"):
    runner = {"roberta": run_roberta, "setfit": run_setfit}[name]
    done = done_keys(name)
    todo = [c for c in plan(name, transformer=True) if run_key(c) not in done
            and (stage == "all" or is_main(c) == (stage == "main"))]
    print(f"[{name}] device={DEVICE}  to run: {len(todo)}", flush=True)
    failed = 0
    for n, cfg in enumerate(todo, 1):
        repo = None if cfg["repo"] == "all" else cfg["repo"]
        tr, te = make_split(cfg["protocol"], repo, cfg["input"], cfg["frac"], cfg["seed"])
        t = time.time()
        try:
            pred, info = runner(cfg, tr, te)
        except RuntimeError as exc:          # e.g. MPS out of memory: log, free memory, retry in a later pass
            failed += 1
            print(f"[{name}] FAILED {run_key(cfg)}: {str(exc)[:160]}", flush=True)
            free()
            continue
        save_run(cfg, te, pred, n_train=len(tr), device=DEVICE, **info)
        print(f"[{name}] {n}/{len(todo)} {run_key(cfg)}  {time.time() - t:.0f}s  "
              f"F1={f1_score(te.label, pred, average='macro'):.3f}", flush=True)
        free()
    return failed


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "all") else 0)
