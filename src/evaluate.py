"""
evaluate.py

Evaluation for imbalanced, cost-sensitive classification. Accuracy is
almost meaningless here (predicting "not bankrupt" for everyone gets you
~96%+ accuracy on this data and is a useless model) — so it's deliberately
NOT the headline metric anywhere in this module.

Metrics used instead, and why:
- PR-AUC (average precision): the standard metric for rare-positive-class
  problems; ROC-AUC gets optimistic when negatives vastly outnumber
  positives, PR-AUC doesn't.
- Brier score + calibration curve: does "0.8 probability of bankruptcy"
  actually mean an ~80% chance in reality? A model can rank well (good
  PR-AUC) while being badly calibrated — worth showing both.
- Confusion matrix at a CHOSEN threshold, where the choice is justified by
  cost, not left at the default 0.5: a false negative here (missing an
  actual future bankruptcy) is far more costly to a lender than a false
  positive (extra scrutiny on a healthy company). Say this explicitly in
  your writeup — it's the difference between a metrics exercise and an
  analysis that understands the actual decision being made.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss,
    precision_recall_curve, confusion_matrix, fbeta_score,
)
from sklearn.calibration import calibration_curve


def evaluate_model(name, pipeline, X_test, y_test):
    """Returns a dict of scalar metrics for one fitted pipeline."""
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    return {
        "model": name,
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
        "brier_score": brier_score_loss(y_test, y_prob),
        "y_prob": y_prob,  # kept for downstream plotting/threshold selection
    }


def comparison_table(results: list) -> pd.DataFrame:
    """results: list of dicts from evaluate_model(). Drops y_prob for display."""
    rows = [{k: v for k, v in r.items() if k != "y_prob"} for r in results]
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)


def best_threshold_by_fbeta(y_test, y_prob, beta=2.0):
    """
    Sweeps thresholds and returns the one maximising F-beta.
    beta=2 weights recall twice as heavily as precision — a reasonable
    starting point for "missing a bankruptcy is worse than a false alarm,"
    but the right beta is a judgement call you should justify in your
    writeup, not just default to.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
    # precision_recall_curve returns one more point than thresholds; align them.
    f_scores = []
    for p, r in zip(precisions[:-1], recalls[:-1]):
        if p + r == 0:
            f_scores.append(0.0)
        else:
            f_scores.append((1 + beta**2) * p * r / (beta**2 * p + r))
    best_idx = int(np.argmax(f_scores))
    return thresholds[best_idx], f_scores[best_idx]


def plot_calibration(results: list, y_test, save_path=None):
    """Overlays calibration curves for every model in `results` on one plot."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    for r in results:
        frac_pos, mean_pred = calibration_curve(y_test, r["y_prob"], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=r["model"])
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of actual positives")
    ax.set_title("Calibration curves")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)  # prevents this figure from bleeding into the next plot drawn
    return fig


def plot_pr_curves(results: list, y_test, save_path=None):
    """Overlays precision-recall curves for every model."""
    fig, ax = plt.subplots(figsize=(6, 6))
    for r in results:
        precisions, recalls, _ = precision_recall_curve(y_test, r["y_prob"])
        ax.plot(recalls, precisions, label=f"{r['model']} (PR-AUC={r['pr_auc']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)  # prevents this figure from bleeding into the next plot drawn
    return fig


def confusion_at_threshold(y_test, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": threshold,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
    }
