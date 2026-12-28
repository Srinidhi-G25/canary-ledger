> **📦 Archived: this is my first version of this project.**
>
> I realized I couldn't explain every part of it, so I rebuilt it from scratch to understand each step: the data, honest testing, model choices, calibration and explanations.
>
> 👉 **See the rebuilt version: [canary-rebuild](https://github.com/Srinidhi-G25/canary-rebuild)** · **Live app: [canary-rebuild-sri.streamlit.app](https://canary-rebuild-sri.streamlit.app/)**

---
# Corporate Financial Distress Prediction 🐤

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://srinidhi-g25-canary-ledger-app-jfxknl.streamlit.app)

**🔗 Live demo:** https://srinidhi-g25-canary-ledger-app-jfxknl.streamlit.app
Predicting whether a company will go bankrupt 1–5 years out, using the
[Polish Companies Bankruptcy Data Set](https://archive.ics.uci.edu) (UCI,
Zięba, Tomczak & Tomczak, 2016) — ~64 financial ratios per company, per year,
across a heavily imbalanced label (a few percent of companies actually go
bankrupt).

## Why this project, and what makes it more than "another Kaggle notebook"

Most student finance projects either (a) predict stock prices, which is
close to a random walk and easy to get subtly wrong, or (b) run a Kaggle
credit-fraud/default dataset that every recruiter has already seen fifty
times. This project tries to avoid both traps:

1. **It starts from a classical finance baseline, not from ML.** The
   Altman Z'-score has been used by accountants and auditors since 1968 to
   flag financial distress from exactly this kind of ratio data. Before
   training any model, this project computes that baseline and asks: does
   ML actually beat 55 years of accounting theory, and by how much? That
   framing — respecting the domain before trying to beat it — is the
   difference between "I ran XGBoost on some data" and "I understand what
   problem I'm solving."
2. **It takes class imbalance and calibration seriously**, not just
   accuracy. A model that predicts "not bankrupt" for every company scores
   ~96% accuracy on this data and is completely useless. Every metric here
   is chosen because it's actually meaningful for this class balance.
3. **It has a genuine multi-year story.** The dataset lets you ask "how
   many years before bankruptcy can we detect trouble, and how does
   confidence degrade the further out we look?" — a much more interesting
   question than a single accuracy number.
4. **It's explainable, and the explanation is checked against theory.**
   SHAP tells you which features drove each model's predictions. This
   project explicitly compares those against the ratios the Altman formula
   already uses — did the model rediscover known finance theory, or find
   something the formula misses? Either answer is worth reporting.

## Project structure

```
bankruptcy-prediction/
├── README.md                  <- you are here
├── requirements.txt
├── main.py                    <- runs the full pipeline end to end
├── data/
│   └── README.md              <- how to get the dataset (I can't auto-download it, see below)
├── outputs/                    <- metrics tables + plots land here after running main.py
└── src/
    ├── data_loader.py          <- ARFF parsing + a synthetic-data dry-run mode
    ├── altman_zscore.py        <- classical baseline (Z'-score) — needs ATTR_MAP filled in
    ├── preprocessing.py        <- leakage-safe imbalance handling (SMOTE inside the pipeline)
    ├── train_models.py         <- Logistic Regression, XGBoost, MLP — three imbalance strategies
    ├── evaluate.py             <- PR-AUC, calibration, cost-aware threshold selection
    └── shap_analysis.py        <- SHAP explainability + top-feature ranking
```

## Setup

```bash
pip install -r requirements.txt
```

**Get the dataset** — see `data/README.md` for exact steps. Short version:
this sandboxed environment I built this in can't reach general websites
(only package registries), so I couldn't download the real UCI files for
you automatically. You'll need to grab them once yourself and drop the five
`.arff` files into `data/`. Until you do, `main.py` automatically falls back
to synthetic data of the same shape, purely so you can confirm the pipeline
itself runs — **never report numbers from the synthetic fallback**, it's a
plumbing check, not real evidence.

**Fill in the Z-score attribute mapping.** Open `src/altman_zscore.py` and
fill in `ATTR_MAP` using the dataset's official attribute documentation
(comes with the download). I deliberately left this blank rather than
guessing — see the comment at the top of that file for why.

## Running it

```bash
python main.py --year 5      # 5year.arff = 1-year-ahead forecast (start here, it's the easiest)
python main.py --year 1      # 1year.arff = 5-years-ahead forecast (hardest, most interesting)
```

Loop over `--year 1..5` and compare the resulting `comparison_yearN.csv`
files to build the "how far ahead can we see this coming" narrative —
that comparison across horizons is arguably the most interesting result
in the whole project, and it's basically free once the pipeline works once.

## What's already built vs. what you should extend yourself

**Built and tested (runs end to end on synthetic data, confirmed no bugs):**
- ARFF loading with missing-value handling
- Leakage-safe SMOTE pipeline (fit only inside training folds)
- Three models with three different imbalance strategies (reweighting vs.
  scale_pos_weight vs. oversampling) — comparing these approaches is itself
  a finding worth discussing
- PR-AUC / ROC-AUC / Brier score / calibration curves
- Cost-aware threshold selection (F2, not F1 — recall matters more here)
- SHAP explainability with automatic top-feature ranking

**Deliberately left for you:**
- `ATTR_MAP` in `altman_zscore.py` — verify against the real documentation
- The MLP model uses `sklearn.MLPClassifier` for zero-dependency reliability.
  If you want a "real" deep learning writeup (and I know you do — this is
  the natural extension point), swap it for a small PyTorch feedforward net
  with a weighted BCE or focal loss. Everything downstream (evaluation,
  SHAP) only needs `.fit()` / `.predict_proba()`, so nothing else changes.
- The optional stretch goal once the tabular pipeline is solid: pull in
  text from 10-K-style filings for a multimodal model. Don't start this
  until the tabular version above is fully working and written up — ship
  v1 first.

## The write-up angle that actually matters

Don't lead with "I got 0.88 PR-AUC." Lead with the comparison: what did the
Altman formula already know, what did your model add on top of it, and what
does that mean for how early a bank could realistically catch this. That's
the story that makes a placement panel remember your project instead of
filing it under "another bankruptcy classifier."
