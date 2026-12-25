# Experiment log

## 2026-11-29 — data acquisition, EDA, pilot (Weeks 3–4)

- Downloaded `issues_train.csv` / `issues_test.csv` from nlbse2024/issue-report-classification (data commit `4fc95d4`).
  SHA-256 train `18dc42a3…8939f5`, test `4f7d8619…b7af7e85`. Upstream LICENSE file is empty → research use only.
- Structure verified: 1,500 + 1,500 issues, 5 repos × 3 classes × 100 per split (balanced), 2016-03 … 2023-09, 2 empty test bodies.
- EDA (`results/eda_summary.json`): median 7 title / 143 body words; 31% of bodies > 200 words; top-1000 vocabulary Jaccard
  between projects 0.20–0.31; 3 test issues with exact text duplicate in train ("#F", ".", one TensorFlow CUDA error), 1 text with
  two labels. Decision: keep official split unchanged, plan a sensitivity analysis without these cases.
- Pilot (`src/baseline.py`, hyperparameters fixed a priori: LR C=10, SVM C=1, TF-IDF 1–2-grams, min_df=2, sublinear TF, 50k features):
  cross-project mean macro-F1 — Rule 45.3; LR within 75.4 / pooled 76.6 / LOPO 59.7; SVM 75.0 / 76.3 / 61.0.
  LR within − LOPO = 15.7 points, 95% paired-bootstrap CI [12.9, 18.5].
- No model or hyperparameter was selected from these numbers. Final runs will re-tune on the training split only.

### Open items
- 5-fold CV tuning for LR/SVM, fastText (fallback: SGD classifier), 5 seeds.
- SetFit (all-mpnet-base-v2) and RoBERTa-base on GPU; interim report in Week 7.

## 2026-12-25 — main experiments

Machine: Apple M4, 24 GB, MPS (versions in `results/environment.json`).

| Time | Settings | Result | Observation |
|---|---|---|---|
| morning | RoBERTa lr 5e-5, no warm-up, patience-2 early stopping (bitcoin within, seed 42) | test macro-F1 0.415 | stopped before learning; run discarded, not used for selection |
| morning | diagnosis on bitcoin train split (255 fit / 45 val) | val F1 0.841 at epoch 7 with lr 2e-5, 10 % warm-up | setting adopted (`logs/roberta_config_diagnosis.txt`) |
| morning | rule, LR, SVM, fastText: 5-fold CV, 5 seeds, 3 protocols + ablations | within / LOPO: LR 75.5 / 60.0, SVM 74.9 / 60.7, fastText 72.7 / 54.7 | large cross-project drop |
| morning | fastText lr 1.0 | NaN | grid lowered to {0.05, 0.1, 0.5} |
| morning | SetFit at 512 tokens (benchmark) | MPS out of memory | 512 not used for SetFit |
| 09:40–12:44 | RoBERTa main, seeds 42–44 | within 74.2, pooled 78.6, LOPO 68.5 | better than classical only across projects |
| 12:44 | deadline: transformer plan reduced | — | RoBERTa 3 seeds, SetFit 1 seed, RoBERTa 25 % ablation 1 seed (`src/run_reduced.py`); decided after seeing the results above |
| 12:45–13:49 | SetFit main, seed 42 | within 77.0, pooled 78.0, LOPO 66.2 | numerically best within project; not significantly above TF-IDF |
| 13:36–13:39 | RoBERTa, 25 % of training data, seed 42 | 45.8 (LR: 69.8) | far too few update steps with fixed epochs; H3 (second part) not supported |
