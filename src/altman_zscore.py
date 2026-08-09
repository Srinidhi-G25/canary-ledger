"""
altman_zscore.py

Classical baseline: the Altman Z-score (and Z'-score for private firms).
This is your "here's what finance already knew" comparison point — compute
this BEFORE any ML model, so you can honestly say whether your model beats
70 years of accounting theory, and by how much.

IMPORTANT — READ BEFORE USING
------------------------------
ATTR_MAP below is now filled in, verified against the UCI "Additional
Variable Information" table (X3, X6, X7, X8, X9). One thing to double-check
yourself: this assumes your .arff files name their columns "AttrN" (e.g.
"Attr3"), which is standard for this dataset's mirrors — but open one of
your actual .arff files and check the @ATTRIBUTE lines near the top to be
sure. If they're named "XN" instead, update the values in ATTR_MAP below.

Most Polish firms in this dataset are unlisted, so "Market Value of Equity"
(needed for the classic public-company Z-score) usually isn't available.
Use the Z'-score (altman_z_prime) instead, which substitutes Book Value of
Equity — that's the standard adaptation for private companies. X8 in this
dataset ("book value of equity / total liabilities") is exactly that.
"""

import numpy as np
import pandas as pd

# Verified against the UCI "Additional Variable Information" table
# (X3, X6, X7, X8, X9 -> Attr3, Attr6, Attr7, Attr8, Attr9).
# NOTE: this assumes your .arff files name columns "AttrN". Open one .arff
# file and check the @ATTRIBUTE lines near the top to confirm — if they're
# named "XN" instead, change the values below to match (e.g. "X3" not "Attr3").
ATTR_MAP = {
    "working_capital_ta": "Attr3",    # X3: working capital / total assets
    "retained_earnings_ta": "Attr6",  # X6: retained earnings / total assets
    "ebit_ta": "Attr7",               # X7: EBIT / total assets
    "book_value_equity_tl": "Attr8",  # X8: book value of equity / total liabilities
    "sales_ta": "Attr9",              # X9: sales / total assets
}


def altman_z(wc_ta, re_ta, ebit_ta, mve_tl, sales_ta):
    """Original Altman Z-score (public manufacturing firms)."""
    return 1.2 * wc_ta + 1.4 * re_ta + 3.3 * ebit_ta + 0.6 * mve_tl + 1.0 * sales_ta


def altman_z_prime(wc_ta, re_ta, ebit_ta, bve_tl, sales_ta):
    """
    Z'-score: adapted for private firms (uses book value of equity instead
    of market value). Use this one for the Polish dataset.
    """
    return 0.717 * wc_ta + 0.847 * re_ta + 3.107 * ebit_ta + 0.420 * bve_tl + 0.998 * sales_ta


def classify_zone(z: float, variant: str = "prime") -> str:
    """Standard Altman risk zones. variant: 'prime' (Z') or 'original' (Z)."""
    if variant == "prime":
        if z > 2.9:
            return "safe"
        elif z > 1.23:
            return "grey"
        else:
            return "distress"
    else:
        if z > 2.99:
            return "safe"
        elif z > 1.81:
            return "grey"
        else:
            return "distress"


def compute_zscore_from_df(df: pd.DataFrame, attr_map: dict = None,
                            variant: str = "prime") -> pd.Series:
    """
    Computes the Z'-score (or Z-score) for every row of df, using attr_map
    to look up which Attr column corresponds to which ratio.

    Raises a clear error if ATTR_MAP hasn't been filled in yet, instead of
    silently returning garbage.
    """
    attr_map = attr_map or ATTR_MAP
    missing = [k for k, v in attr_map.items() if v is None]
    if missing:
        raise ValueError(
            f"ATTR_MAP is missing values for: {missing}. Fill these in from "
            f"the dataset's official attribute documentation before computing "
            f"the Z-score baseline (see data/README.md)."
        )

    wc_ta = df[attr_map["working_capital_ta"]]
    re_ta = df[attr_map["retained_earnings_ta"]]
    ebit_ta = df[attr_map["ebit_ta"]]
    sales_ta = df[attr_map["sales_ta"]]

    if variant == "prime":
        bve_tl = df[attr_map["book_value_equity_tl"]]
        return altman_z_prime(wc_ta, re_ta, ebit_ta, bve_tl, sales_ta)
    else:
        mve_tl = df[attr_map["book_value_equity_tl"]]  # substitute if no market value
        return altman_z(wc_ta, re_ta, ebit_ta, mve_tl, sales_ta)


def zscore_baseline_report(z_scores: pd.Series, y_true: pd.Series, variant: str = "prime"):
    """
    Treats the Z-score as a ranking/risk signal and reports how well it
    alone separates bankrupt vs. non-bankrupt companies — your baseline
    number to beat. Uses AUC-style ranking (via sklearn) so it's directly
    comparable to your ML models' PR-AUC / ROC-AUC later.
    """
    from sklearn.metrics import roc_auc_score, average_precision_score

    valid = z_scores.notna() & y_true.notna()
    z, y = z_scores[valid], y_true[valid]

    # Lower Z = higher bankruptcy risk, so negate for a "higher = riskier" score.
    risk_score = -z

    return {
        "n_valid": int(valid.sum()),
        "roc_auc": roc_auc_score(y, risk_score),
        "pr_auc": average_precision_score(y, risk_score),
        "zone_counts": z.apply(lambda v: classify_zone(v, variant)).value_counts().to_dict(),
    }
