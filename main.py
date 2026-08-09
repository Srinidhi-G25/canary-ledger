"""
main.py

Runs the full pipeline end to end:
  1. Load data (real if available in data/, else synthetic for a dry run)
  2. [Optional] Altman Z'-score baseline (only if you've filled in ATTR_MAP)
  3. Train Logistic Regression, XGBoost, MLP models
  4. Evaluate all three on PR-AUC, ROC-AUC, Brier score, calibration
  5. SHAP explainability on the XGBoost model
  6. Save all plots + a metrics table to outputs/

Run with:  python main.py --year 5
(year=5 is the 1-year-ahead horizon — the easiest and best one to start with.
 Once that works end to end, loop over years 1-5 to build the "how far ahead
 can we see trouble coming" story.)
"""

import argparse
import os
import pandas as pd
from sklearn import set_config

set_config(transform_output="pandas")  # keeps feature names through every pipeline step

from src.data_loader import load_bankruptcy_year, make_synthetic_data
from src.altman_zscore import compute_zscore_from_df, zscore_baseline_report
from src.preprocessing import train_test_split_stratified
from src.train_models import get_all_models
from src.evaluate import (
    evaluate_model, comparison_table, best_threshold_by_fbeta,
    plot_calibration, plot_pr_curves, confusion_at_threshold,
)
from src.shap_analysis import compute_shap_values, top_features_by_mean_abs_shap, plot_summary


def run(year: int, data_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    # ---- 1. Load data ----
    try:
        df = load_bankruptcy_year(year, data_dir)
        print(f"Loaded real data for year={year}: {df.shape}")
    except FileNotFoundError as e:
        print(f"[!] {e}")
        print("[!] Falling back to SYNTHETIC data so you can verify the pipeline runs. "
              "Results below are NOT real — download the dataset before drawing any conclusions.")
        df = make_synthetic_data()

    print(f"Class balance:\n{df['class'].value_counts(normalize=True)}\n")

    # ---- 1b. Classical baseline: Altman Z'-score ----
    try:
        z_scores = compute_zscore_from_df(df)
        baseline = zscore_baseline_report(z_scores, df["class"])
        print("=== Altman Z'-score baseline (no ML at all) ===")
        print(f"ROC-AUC: {baseline['roc_auc']:.4f}   PR-AUC: {baseline['pr_auc']:.4f}")
        print(f"Risk zone counts: {baseline['zone_counts']}")
        print("^ This is the number your ML models below need to beat. If they")
        print("  don't clear this by a meaningful margin, that's a real finding")
        print("  too — say so, don't hide it.\n")
    except ValueError as e:
        print(f"[!] Skipping Z-score baseline: {e}\n")

    # ---- 2. Split ----
    X_train, X_test, y_train, y_test = train_test_split_stratified(df)

    # ---- 3. Train models ----
    models = get_all_models(y_train)
    fitted = {}
    for name, pipeline in models.items():
        print(f"Training {name}...")
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline

    # ---- 4. Evaluate ----
    results = [evaluate_model(name, pipeline, X_test, y_test) for name, pipeline in fitted.items()]
    table = comparison_table(results)
    print("\n=== Model comparison (test set) ===")
    print(table.to_string(index=False))
    table.to_csv(os.path.join(output_dir, f"comparison_year{year}.csv"), index=False)

    plot_calibration(results, y_test, save_path=os.path.join(output_dir, f"calibration_year{year}.png"))
    plot_pr_curves(results, y_test, save_path=os.path.join(output_dir, f"pr_curves_year{year}.png"))

    # Threshold + confusion matrix for the best model by PR-AUC
    best = max(results, key=lambda r: r["pr_auc"])
    thresh, f2 = best_threshold_by_fbeta(y_test, best["y_prob"], beta=2.0)
    cm = confusion_at_threshold(y_test, best["y_prob"], thresh)
    print(f"\nBest model: {best['model']}  (chosen threshold={thresh:.3f}, F2={f2:.3f})")
    print(cm)

    # ---- 5. SHAP on XGBoost ----
    xgb_pipeline = fitted["xgboost"]
    xgb_model = xgb_pipeline.named_steps["classifier"]
    # Push X_test through the same imputer/scaler steps the model was trained on,
    # so SHAP explains the model on the feature space it actually sees.
    X_test_transformed = X_test
    for step_name, step in xgb_pipeline.steps[:-1]:
        X_test_transformed = step.transform(X_test_transformed)

    explainer, shap_values = compute_shap_values(xgb_model, X_test_transformed)
    top_feats = top_features_by_mean_abs_shap(shap_values, X_test.columns.tolist())
    print("\n=== Top 10 features by SHAP (XGBoost) ===")
    print(top_feats.to_string(index=False))
    top_feats.to_csv(os.path.join(output_dir, f"top_shap_features_year{year}.csv"), index=False)
    plot_summary(shap_values, X_test_transformed, save_path=os.path.join(output_dir, f"shap_summary_year{year}.png"))

    print(f"\nAll outputs saved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=5, help="Forecast horizon file to use (1-5)")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()

    run(args.year, args.data_dir, args.output_dir)
