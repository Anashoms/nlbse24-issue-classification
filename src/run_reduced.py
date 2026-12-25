"""Reduced transformer plan actually used for the reported results (time budget).

The full pre-registered design is in common.plan() / run_experiments.sh. Because of the submission
deadline the transformer part was cut to the list below; the paper reports this as a deviation.
  * RoBERTa main runs: 3 seeds (42-44) from `neural.py roberta main` (not repeated here)
  * SetFit main runs: 1 seed (42)
  * RoBERTa training-size ablation: 25 % of the training data, 1 seed (for H3)
Already finished configurations are skipped, so this script can be re-run safely.
"""
import time

from sklearn.metrics import f1_score

from common import done_keys, make_split, plan, run_key, save_run, is_main
from neural import DEVICE, free, run_roberta, run_setfit


def queue():
    setfit = [c for c in plan("setfit", True) if is_main(c) and c["seed"] == 42]
    small = [c for c in plan("roberta", True) if c["frac"] == 0.25 and c["seed"] == 42]
    return ([c for c in setfit if c["protocol"] != "pooled"] + small
            + [c for c in setfit if c["protocol"] == "pooled"])


def main():
    todo = [c for c in queue() if run_key(c) not in done_keys(c["model"])]
    print(f"[reduced] device={DEVICE}  to run: {len(todo)}", flush=True)
    for n, cfg in enumerate(todo, 1):
        repo = None if cfg["repo"] == "all" else cfg["repo"]
        tr, te = make_split(cfg["protocol"], repo, cfg["input"], cfg["frac"], cfg["seed"])
        t = time.time()
        pred, info = {"roberta": run_roberta, "setfit": run_setfit}[cfg["model"]](cfg, tr, te)
        save_run(cfg, te, pred, n_train=len(tr), device=DEVICE, **info)
        print(f"[reduced] {n}/{len(todo)} {run_key(cfg)}  {time.time() - t:.0f}s  "
              f"F1={f1_score(te.label, pred, average='macro'):.3f}", flush=True)
        free()


if __name__ == "__main__":
    main()
