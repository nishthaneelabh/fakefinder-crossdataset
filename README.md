# FakeFinder: do fake-account detectors work beyond their own dataset?

**An explainable cross-dataset study of fake Instagram account detection.**

Fake-account detectors are usually trained and tested on the same dataset, where they look excellent. FakeFinder asks what happens when a detector meets accounts from a different collection. It trains on one public Instagram dataset (InstaFake) and tests on another (the Kaggle Instagram fake/genuine dataset). It measures the drop, tests two cheap fixes, and uses SHAP to explain why the drop happens.

Course project: Artificial Intelligence and Machine Learning, Digital Assignment.
Team: Nishtha Neelabh (25BCE5549), Member 2, Member 3.

## Main result

Random Forest, mean of 5 random splits, F1 for the fake class:

| Setup | Trained on | Tested on | F1 | Fakes caught (recall) |
|---|---|---|---|---|
| Same dataset | InstaFake | InstaFake | 0.896 | 91% |
| **A** | InstaFake | Kaggle | **0.749** | **60%** |
| A + re-tuned threshold | InstaFake (threshold set on a small labelled Kaggle sample) | Kaggle | 0.873 | 85% |
| **B** | Kaggle only | Kaggle | 0.936 | 93% |
| **C** | InstaFake + Kaggle training split | Kaggle | 0.915 | 86% |

- **Accuracy collapses across datasets.** Trained on InstaFake, Random Forest misses about 40% of Kaggle's fakes. XGBoost behaves the same (F1 0.754). Logistic Regression transfers better (0.836).
- **The ranking survives; the threshold doesn't.** ROC-AUC stays around 0.96. Re-tuning only the decision threshold on a small labelled sample recovers most of the loss without retraining.
- **Why:** "fake" means different things in the two collections. InstaFake's fakes follow many accounts (median 1,447 following), while Kaggle's fakes follow few (median 76). SHAP shows the InstaFake model leans on the followers/following ratio (30% of importance), but the Kaggle model relies on followers, digits in the username and bio length.
- The reverse direction (Kaggle → InstaFake) also drops: Random Forest F1 0.787.
- **The differences are statistically significant** for Random Forest and XGBoost (paired t-tests over the 5 splits, Holm-corrected p < 0.01; `results/significance_tests.csv`, confidence intervals in `results/cross_dataset_ci.csv`). Logistic Regression's smaller drop is not (p = 0.059).

## How many labelled accounts does a new place need?

Random Forest, InstaFake → Kaggle, F1 on the Kaggle test split, mean of 10 splits (`results/label_budget.csv`, `results/figures/label_budget.png`):

| Labelled Kaggle accounts | 0 | 10 | 25 | 50 | 100 | 200 | all 487 |
|---|---|---|---|---|---|---|---|
| Re-tune threshold | 0.74 | 0.87 | 0.86 | 0.87 | 0.86 | 0.86 | 0.86 |
| Add to InstaFake training | 0.74 | 0.76 | 0.77 | 0.81 | 0.84 | 0.88 | 0.91 |
| Train on the new data only | 0.74 | 0.84 | 0.87 | 0.89 | 0.90 | 0.92 | 0.93 |

About 25 labelled accounts are enough to re-tune the threshold; from about 50–100, a model trained on the new data alone is best. The Kaggle → InstaFake direction (only 17% fakes) needs 25+ labels before re-tuning is stable.

## Can we fix it without labels? Not reliably

Random Forest F1 on the new dataset with three corrections that use no target labels (`results/label_free.csv`, `results/figures/label_free.png`):

| Correction | InstaFake → Kaggle | Kaggle → InstaFake |
|---|---|---|
| None (setup A) | 0.749 | 0.790 |
| Per-dataset scaling (own mean and s.d.) | 0.004 | 0.573 |
| Per-dataset percentile ranks | 0.664 | 0.592 |
| Prior-shift correction (Saerens et al., 2002) | 0.387 | 0.821 |

Scaling fails badly because Kaggle's fakes follow *fewer* accounts than the Kaggle average, which looks "real" to a model trained on InstaFake. The fakes differ in kind, not just in scale.

Full tables: `results/cross_dataset.csv`. Charts: `results/figures/cross_dataset_f1.png`, `dataset_shift.png`, `shap_by_dataset.png`.

## Supporting results (within InstaFake)

| Model | F1 (test) | ROC-AUC | CV F1 |
|---|---|---|---|
| Random Forest | 0.949 | 0.994 | 0.890 ± 0.034 |
| XGBoost | 0.923 | 0.995 | 0.897 ± 0.037 |
| Logistic Regression | 0.923 | 0.974 | 0.874 ± 0.043 |
| Decision Tree | 0.889 | 0.906 | 0.832 ± 0.032 |
| MLP | 0.847 | 0.969 | 0.843 ± 0.058 |

Ratio features raise F1 for 4 of 5 models, and SMOTE raises recall for 4 of 5 (`results/ablation.csv`). Tuning lifts XGBoost's cross-validated F1 to 0.905 (`results/tuning.json`). There are also SHAP case studies of single accounts (`results/figures/case_*.png`).

## Run it

**Google Colab:** open `notebooks/FakeFinder.ipynb` in Colab and choose Runtime > Run all.

**On your computer:**

```bash
git clone https://github.com/nishthaneelabh/fakefinder-crossdataset.git
cd fakefinder-crossdataset
pip install -r requirements.txt
python scripts/cross_dataset.py        # main experiment (downloads both datasets)
python scripts/extensions.py           # label budget, label-free fixes, statistics (~3 min)
python scripts/run_experiments.py      # model comparison, ablations, SHAP
python scripts/review3_extras.py       # tuning and SHAP case studies
streamlit run app/streamlit_app.py     # web app
```

## Project website

`docs/index.html` is the project website, with an account checker that runs in the browser. To publish it: **Settings → Pages → Deploy from a branch → `main` / `/docs` → Save**. It then appears at https://nishthaneelabh.github.io/fakefinder-crossdataset/.

## Project structure

```
src/fakefinder/
  data.py        loads InstaFake, the Kaggle dataset and (optionally) Indian data
  features.py    derived features; the feature set both datasets share
  models.py      five models, each in a SMOTE pipeline
  evaluate.py    scoring, cross-validation, cross-dataset experiment
scripts/
  cross_dataset.py       main experiment (A, A + threshold, B, C, reverse)
  extensions.py          label budget, label-free fixes, confidence intervals and tests
  run_experiments.py     model comparison, ablations, SHAP
  review3_extras.py      tuning, SHAP case studies
  export_browser_model.py  model used by the website
app/streamlit_app.py     web app
notebooks/FakeFinder.ipynb  Colab notebook
docs/                    website and review presentations
reports/                 paper draft
data/indian/             optional extension: collecting Indian accounts
```

## Data and ethics

- **InstaFake** (Akyon & Kalfaoglu, 2019) is downloaded from [its GitHub repository](https://github.com/fcakyon/instafake-dataset).
- **Kaggle Instagram fake spammer genuine accounts** (free4ever1) is downloaded from [a public GitHub mirror](https://github.com/athiyadeviyani/IGAudit).
- Neither dataset is copied into this repo. Both contain only profile counts, with no usernames.
- The model gives a probability with reasons, not a final judgement.
- **Optional extension:** `data/indian/` has a guide and spreadsheet for collecting Indian accounts by screenshot. The code runs the same experiment on that data if it is ever collected.
