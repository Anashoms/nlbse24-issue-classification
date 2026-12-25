"""Shared experiment utilities: seeds, train/test construction, run logging.

A *run* is one model fit under one configuration. Every run is appended to results/runs/<model>.jsonl
(configuration, predictions on the official test issues, timings), so all tables, figures and tests are
derived from these files and the experiments can be resumed after an interruption.
"""
import json
import time

import numpy as np
from sklearn.model_selection import train_test_split

from data import LABELS, REPOS, ROOT, load_split

SEEDS = [42, 43, 44, 45, 46]
RUNS = ROOT / "results" / "runs"
CODE = {"bug": "b", "feature": "f", "question": "q"}
DECODE = {v: k for k, v in CODE.items()}

TRAIN, TEST = load_split("train"), load_split("test")


def with_input(df, variant):
    """Model input: 'both' = title + body (default), 'title' or 'body' for the ablation."""
    if variant == "both":
        return df
    return df.assign(text=df[variant].str.strip())


def subsample(df, frac, seed):
    """Stratified (project x class) subsample of the training data."""
    if frac >= 1:
        return df
    return df.groupby(["repo", "label"]).sample(frac=frac, random_state=seed)


def units(protocol):
    """(train-filter, test-repo) pairs for one protocol."""
    if protocol == "pooled":
        return [("all", None)]
    return [(protocol, r) for r in REPOS]


def make_split(protocol, repo, variant="both", frac=1.0, seed=42):
    if protocol == "within":
        tr, te = TRAIN[TRAIN.repo == repo], TEST[TEST.repo == repo]
    elif protocol == "lopo":
        tr, te = TRAIN[TRAIN.repo != repo], TEST[TEST.repo == repo]
    else:  # pooled
        tr, te = TRAIN, TEST
    return with_input(subsample(tr, frac, seed), variant), with_input(te, variant)


def inner_split(tr, seed, size=0.15):
    """Validation subset of the *training* data (early stopping only)."""
    return train_test_split(tr, test_size=size, stratify=tr.label, random_state=seed)


def run_key(cfg):
    return "|".join(str(cfg[k]) for k in ("model", "protocol", "repo", "input", "max_len", "frac", "seed"))


def done_keys(model):
    path = RUNS / f"{model}.jsonl"
    if not path.exists():
        return set()
    return {run_key(json.loads(line)) for line in path.read_text().splitlines() if line.strip()}


def save_run(cfg, te, pred, **extra):
    RUNS.mkdir(parents=True, exist_ok=True)
    row = dict(cfg, test_idx=[int(i) for i in te.index], pred="".join(CODE[p] for p in pred),
               finished=time.strftime("%Y-%m-%d %H:%M:%S"), **extra)
    with open(RUNS / f"{cfg['model']}.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


def is_main(c):
    return c["input"] == "both" and c["frac"] == 1.0 and c["max_len"] in (0, 256)


def plan(model, transformer):
    """All configurations of one model (pre-registered design).

    Main: 3 protocols x 5 seeds (title+body, all training data).
    Ablations (within-project protocol): input {title, body}, training size {25%, 50%}, and, for the
    transformers, truncation length (main length: 256 tokens).
    """
    default_len = {"roberta": 256, "setfit": 256}.get(model, 0)
    cfgs = []

    def add(protocol, repo, seed, inp="both", max_len=default_len, frac=1.0):
        cfgs.append(dict(model=model, protocol=protocol, repo=repo or "all", input=inp,
                         max_len=max_len, frac=frac, seed=seed))

    for seed in SEEDS:
        for protocol in ("within", "lopo", "pooled"):
            for _, repo in units(protocol):
                add(protocol, repo, seed)
    if model != "rule":
        abl_seeds = SEEDS[:3] if transformer else SEEDS        # transformers: 3 seeds (GPU time)
        lengths = {"roberta": (128, 512), "setfit": (128,)}    # SetFit at 512 does not fit in MPS memory
        for seed in abl_seeds:
            for r in REPOS:
                for inp in ("title", "body"):
                    add("within", r, seed, inp=inp)
                for frac in (0.25, 0.5):
                    add("within", r, seed, frac=frac)
                for ml in lengths.get(model, ()):
                    add("within", r, seed, max_len=ml)
    return cfgs
