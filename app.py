"""
app.py

Streamlit demo for "The Canary Ledger" — bankruptcy prediction with an
Altman Z'-Score baseline, three ML models (Logistic Regression, XGBoost,
Neural Net), and SHAP explainability.

This reuses the exact same src/ pipeline as main.py — nothing about the
modeling logic is duplicated or re-implemented here, only the interactive
presentation layer.

Run locally:
    streamlit run app.py

Deploy for free (Streamlit Community Cloud):
    1. Push this whole repo to GitHub (including the data/ folder if you
       want the deployed app to use real data — see data/README.md).
    2. Go to https://share.streamlit.io, sign in with GitHub.
    3. "New app" -> pick this repo -> set main file path to "app.py".
    4. Deploy. First load will take ~30-60s while models train; after that
       it's cached for the session.
"""

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.data_loader import load_bankruptcy_year, make_synthetic_data
from src.altman_zscore import compute_zscore_from_df, classify_zone, zscore_baseline_report, ATTR_MAP
from src.preprocessing import train_test_split_stratified
from src.train_models import get_all_models
from src.evaluate import evaluate_model, comparison_table, best_threshold_by_fbeta, confusion_at_threshold
from src.shap_analysis import compute_shap_values

st.set_page_config(page_title="The Canary Ledger", page_icon="\U0001F424", layout="wide")

DATA_DIR = "data"

YEAR_LABELS = {
    5: "Year 5 file \u2014 1 year ahead (easiest, done in Phase 2)",
    4: "Year 4 file \u2014 2 years ahead",
    3: "Year 3 file \u2014 3 years ahead",
    2: "Year 2 file \u2014 4 years ahead",
    1: "Year 1 file \u2014 5 years ahead (hardest)",
}


# ---------------------------------------------------------------------------
# Caching: load data once, train models once per year (not on every click)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading company data...")
def load_data(year: int):
    try:
        df = load_bankruptcy_year(year, DATA_DIR)
        is_real = True
    except FileNotFoundError:
        df = make_synthetic_data()
        is_real = False
    return df, is_real


@st.cache_resource(show_spinner="Training models (first load only, ~30-60s)...")
def train_everything(year: int):
    df, is_real = load_data(year)

    X_train, X_test, y_train, y_test = train_test_split_stratified(df)

    models = get_all_models(y_train)
    fitted = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline

    results = [evaluate_model(name, pipeline, X_test, y_test) for name, pipeline in fitted.items()]
    table = comparison_table(results)

    best = max(results, key=lambda r: r["pr_auc"])
    thresh, f2 = best_threshold_by_fbeta(y_test, best["y_prob"], beta=2.0)
    cm = confusion_at_threshold(y_test, best["y_prob"], thresh)

    # Altman baseline, computed on the raw (untransformed) test features.
    z_scores = compute_zscore_from_df(X_test, ATTR_MAP)
    baseline = zscore_baseline_report(z_scores, y_test)

    # SHAP on the XGBoost model, using the same transformed feature space
    # it was actually trained on (impute -> scale -> classifier).
    xgb_pipeline = fitted["xgboost"]
    xgb_model = xgb_pipeline.named_steps["classifier"]
    X_test_transformed = X_test.copy()
    for step_name, step in xgb_pipeline.steps[:-1]:
        X_test_transformed = pd.DataFrame(
            step.transform(X_test_transformed), columns=X_test.columns, index=X_test.index
        )
    explainer, shap_values = compute_shap_values(xgb_model, X_test_transformed)

    return {
        "df": df, "is_real": is_real,
        "X_test": X_test, "y_test": y_test,
        "fitted": fitted, "results": results, "table": table,
        "best_name": best["model"], "threshold": thresh, "f2": f2, "confusion": cm,
        "z_scores": z_scores, "baseline": baseline,
        "shap_values": shap_values,
    }


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("\U0001F424 The Canary Ledger")
st.sidebar.caption("Early-warning bankruptcy prediction & explainability")

year = st.sidebar.selectbox(
    "Forecast horizon file",
    options=[5, 4, 3, 2, 1],
    format_func=lambda y: YEAR_LABELS[y],
    index=0,
)

state = train_everything(year)

if not state["is_real"]:
    st.sidebar.warning(
        "Real UCI data not found in `data/` \u2014 showing results on "
        "SYNTHETIC data instead, just so the app runs. See "
        "`data/README.md` to add the real .arff files. Don't screenshot "
        "these numbers for your report."
    )

st.sidebar.metric("Companies in this file", f"{len(state['df']):,}")
st.sidebar.metric("% actually bankrupt", f"{state['df']['class'].mean() * 100:.1f}%")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["Model Comparison", "Explain a Company", "About"])

with tab1:
    st.header("Baseline Formula vs. Our Models")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Altman Z'-Score (1968) \u2014 Baseline")
        st.metric("ROC-AUC", f"{state['baseline']['roc_auc']:.3f}")
        st.metric("PR-AUC", f"{state['baseline']['pr_auc']:.3f}")
        st.caption(f"Zone counts: {state['baseline']['zone_counts']}")

    with col2:
        best_row = state["table"].iloc[0]
        st.subheader(f"Best ML Model \u2014 {best_row['model']}")
        st.metric("ROC-AUC", f"{best_row['roc_auc']:.3f}")
        st.metric("PR-AUC", f"{best_row['pr_auc']:.3f}")
        st.caption("Higher PR-AUC = better at catching real bankruptcies without too many false alarms.")

    st.subheader("Full comparison table")
    st.dataframe(state["table"], width="stretch")

    st.subheader(f"Confusion matrix at threshold = {state['threshold']:.3f} (F2 = {state['f2']:.3f})")
    cm = state["confusion"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("True Negatives", cm["true_negatives"])
    c2.metric("False Positives", cm["false_positives"])
    c3.metric("False Negatives", cm["false_negatives"])
    c4.metric("True Positives", cm["true_positives"])
    st.caption(f"Recall: {cm['recall'] * 100:.1f}%  \u2022  Precision: {cm['precision'] * 100:.1f}%")

with tab2:
    st.header("Explain a Single Company's Prediction")

    only_bankrupt = st.checkbox("Only show companies that actually went bankrupt", value=True)
    if only_bankrupt:
        idx_options = list(state["y_test"][state["y_test"] == 1].index)
    else:
        idx_options = list(state["X_test"].index)

    if not idx_options:
        st.info("No companies match this filter in the test set.")
    else:
        chosen_idx = st.selectbox("Pick a company from the test set", idx_options)

        row = state["X_test"].loc[[chosen_idx]]
        true_label = state["y_test"].loc[chosen_idx]

        xgb_pipeline = state["fitted"]["xgboost"]
        prob = xgb_pipeline.predict_proba(row)[0, 1]

        z = state["z_scores"].loc[chosen_idx]
        zone = classify_zone(z) if pd.notna(z) else "unknown"

        c1, c2, c3 = st.columns(3)
        c1.metric("Actual outcome", "Bankrupt" if true_label == 1 else "Safe")
        c2.metric("Altman Z'-Score", f"{z:.2f}" if pd.notna(z) else "n/a", zone)
        c3.metric("XGBoost bankruptcy probability", f"{prob * 100:.1f}%")

        st.subheader("Why did the model say that? (SHAP)")
        row_pos = state["X_test"].index.get_loc(chosen_idx)
        row_shap = state["shap_values"][row_pos]

        shap_df = pd.DataFrame({
            "feature": state["X_test"].columns,
            "shap_value": row_shap.values,
        })
        shap_df["abs"] = shap_df["shap_value"].abs()
        top10 = shap_df.sort_values("abs", ascending=False).head(10).sort_values("shap_value")

        fig, ax = plt.subplots(figsize=(7, 5))
        colors = ["#C0392B" if v > 0 else "#1E2761" for v in top10["shap_value"]]
        ax.barh(top10["feature"], top10["shap_value"], color=colors)
        ax.set_xlabel("SHAP value  (\u2192 pushes toward bankrupt   |   pushes toward safe \u2190)")
        ax.set_title("Top 10 features driving this prediction")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with tab3:
    st.header("About This Project")
    st.markdown(
        """
**The Canary Ledger** compares a classic 1968 accounting formula (the
Altman Z'-Score) against modern machine learning models (Logistic
Regression, XGBoost, and a Neural Network) for predicting corporate
bankruptcy \u2014 and uses SHAP to explain *why* the best model makes each
prediction.

Dataset: [Polish Companies Bankruptcy Data Set](https://archive.ics.uci.edu/dataset/365)
(UCI Machine Learning Repository, Zi\u0119ba, Tomczak & Tomczak, 2016).

Built by Srinidhi G, B.Tech AI & Data Science, as a Phase 2 data science
capstone project.
        """
    )
    st.caption(
        "If the sidebar shows a synthetic-data warning, the real dataset "
        "hasn't been added to `data/` yet in this deployment \u2014 see "
        "`data/README.md`."
    )
