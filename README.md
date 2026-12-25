# NLBSE'24 issue report classification — cross-project evaluation

Term project for **VEM25501 Bilimsel Araştırma Teknikleri ve Yayın Etiği** (2026–2027 Güz), MHD ANAS DAAS.

**Question.** Do fine-tuned transformers (SetFit, RoBERTa) beat classical text models (TF-IDF + LR/SVM, fastText) at
classifying GitHub issues as *bug / feature / question* — within a project **and** on a project never seen in training
(leave-one-project-out, LOPO)?

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh          # rebuilds tables, tests, figures and documents from results/runs (minutes)
bash run_experiments.sh  # trains the full planned design (many hours; finished runs are skipped)
```

Python 3.12. PDF output needs pango (`brew install pango`) and the macOS system fonts (Times New Roman, Arial).

## What was run

| Model | Main runs (within, pooled, LOPO) | Ablations |
|---|---|---|
| rule, TF-IDF+LR, TF-IDF+SVM, fastText | 5 seeds | input field and training size, 5 seeds |
| RoBERTa-base | 3 seeds | training size 25 % only, 1 seed |
| SetFit (all-mpnet-base-v2, num_iterations=1) | 1 seed | none |

The full design has more transformer seeds and ablations (`src/common.py: plan`). It was reduced because of the
submission deadline (`src/run_reduced.py`); the paper states this.

## Layout

```
src/       data, EDA, training (classical.py, neural.py), statistics (analyze.py), figures
report/    builders of all documents
results/   runs/ (every run with its predictions), tables/, summary.json, logs/, experiment_log.md
figures/   PNG and PDF figures
docs/      literature notes
data/raw/  official CSVs, downloaded by src/download_data.py (not redistributed)
```

## Data and licence

NLBSE'24 Tool Competition on Issue Report Classification (Kallis et al., 2024),
<https://github.com/nlbse2024/issue-report-classification>, commit `4fc95d4`. The upstream LICENSE file is empty; the
issues are public GitHub content. Used for research only, cited, **not redistributed**.

## Rules followed

Official splits, fixed before preprocessing; vectorisers fitted on training data only; no resampling; classical
hyperparameters chosen by 5-fold CV inside the training data; transformer hyperparameters fixed (the RoBERTa setting was
chosen on one project's training/validation split, see `results/logs/roberta_config_diagnosis.txt`).
