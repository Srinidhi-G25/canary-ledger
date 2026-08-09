"""
preprocessing.py

Splitting, imputation, scaling, and imbalance handling.

The one rule that matters most here: SMOTE (or any resampling) must be
applied INSIDE each cross-validation fold, fit only on that fold's training
data — never before the train/test split, and never on data that also
touches the validation fold. Do it before the split and you leak synthetic
neighbours of test-set points into training, which quietly inflates your
scores. imblearn.pipeline.Pipeline (not sklearn's) handles this correctly
because it re-fits the sampler fresh inside every fold.
"""

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE


def train_test_split_stratified(df, target_col="class", test_size=0.2, random_state=42):
    """Stratified split so the (rare) positive class keeps its ratio in both sets."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def build_imbalance_pipeline(classifier, use_smote: bool = True,
                              smote_k_neighbors: int = 5, random_state: int = 42):
    """
    Builds an imblearn Pipeline: impute -> scale -> [SMOTE] -> classifier.

    Pass this whole pipeline into cross_val_score / GridSearchCV directly —
    do NOT resample X_train yourself beforehand and then cross-validate on
    the resampled array. That's the leakage mistake this pipeline exists to
    prevent.

    If use_smote=False, no resampling step is added (useful for models like
    XGBoost/LogisticRegression where you'd rather use class_weight /
    scale_pos_weight instead of oversampling — worth comparing both).
    """
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(k_neighbors=smote_k_neighbors, random_state=random_state)))
    steps.append(("classifier", classifier))
    return ImbPipeline(steps)
