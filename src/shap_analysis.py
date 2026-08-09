"""
shap_analysis.py

SHAP explainability for the tree-based model (XGBoost). TreeExplainer is
exact and fast for tree models — no need for the slower KernelExplainer here.

The output that actually matters for your capstone narrative isn't the
summary plot alone — it's the comparison: do your model's top SHAP features
line up with the ratios Altman's formula already uses (working capital,
retained earnings, EBIT, leverage, turnover)? If yes, that's a nice sanity
check that the model learned real financial signal. If your model leans on
something Altman's formula ignores, that's the more interesting finding —
say so explicitly, don't bury it.
"""

import shap
import numpy as np
import pandas as pd


def compute_shap_values(fitted_xgb_model, X_background):
    """
    fitted_xgb_model: the XGBClassifier itself (pipeline['classifier'] after
    fitting the full imblearn Pipeline), NOT the whole pipeline — TreeExplainer
    needs the raw booster.

    X_background: a DataFrame of (already-imputed/scaled, if your pipeline
    scales) feature values to explain — typically your test set, or a sample
    of it for speed.
    """
    explainer = shap.TreeExplainer(fitted_xgb_model)
    shap_values = explainer(X_background)
    return explainer, shap_values


def top_features_by_mean_abs_shap(shap_values, feature_names, top_n=10) -> pd.DataFrame:
    """Ranks features by mean |SHAP value| across all explained samples."""
    values = shap_values.values if hasattr(shap_values, "values") else shap_values
    mean_abs = np.abs(values).mean(axis=0)
    df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    return df.sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)


def plot_summary(shap_values, X_background, save_path=None, max_display=15):
    """Standard SHAP beeswarm summary plot."""
    import matplotlib.pyplot as plt
    plt.figure()  # guarantees a clean canvas, regardless of what ran before this
    shap.summary_plot(shap_values, X_background, max_display=max_display, show=False)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
