"""
train_models.py

Three models, each handling class imbalance a different way on purpose —
comparing the approaches IS part of the analysis, not just the models:

1. Logistic Regression + class_weight='balanced'   -> interpretable baseline
2. XGBoost + scale_pos_weight                        -> strong tabular model
3. MLPClassifier + SMOTE (inside the pipeline)        -> the "neural net" angle

Note on the NN: this ships with sklearn's MLPClassifier so the whole pipeline
runs with zero heavy dependencies. If you have PyTorch/TensorFlow available
locally (e.g. in Colab) and want a "real" deep learning writeup, swap this
for a small feedforward net with a weighted BCE loss or focal loss — the
train/eval/SHAP code around it doesn't need to change, since everything
downstream just needs `.fit(X, y)` / `.predict_proba(X)`.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src.preprocessing import build_imbalance_pipeline


def get_logreg_pipeline(random_state=42):
    clf = LogisticRegression(
        class_weight="balanced", max_iter=2000, random_state=random_state
    )
    # No SMOTE here — class_weight already handles imbalance; comparing
    # "reweighting" vs "resampling" strategies is more informative than
    # stacking both on the same model.
    return build_imbalance_pipeline(clf, use_smote=False)


def get_xgboost_pipeline(y_train, random_state=42):
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)  # standard XGBoost imbalance handling

    clf = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=random_state,
        n_jobs=-1,
    )
    return build_imbalance_pipeline(clf, use_smote=False)


def get_mlp_pipeline(random_state=42):
    clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=1e-3,           # L2 regularisation — imbalanced tabular data overfits fast
        max_iter=500,
        early_stopping=True,
        random_state=random_state,
    )
    # MLPClassifier has no class_weight param, so resampling (SMOTE) is how
    # imbalance gets handled for this model.
    return build_imbalance_pipeline(clf, use_smote=True)


def get_all_models(y_train, random_state=42):
    """Returns a dict of {name: unfitted pipeline} for the three models."""
    return {
        "logistic_regression": get_logreg_pipeline(random_state),
        "xgboost": get_xgboost_pipeline(y_train, random_state),
        "mlp_neural_net": get_mlp_pipeline(random_state),
    }
