"""
data_loader.py

Loads the Polish Companies Bankruptcy dataset (UCI id=365) from local .arff
files. Also ships a synthetic-data generator so the rest of the pipeline can
be developed and sanity-checked before you've downloaded the real data.

Usage:
    from src.data_loader import load_bankruptcy_year, make_synthetic_data
    df = load_bankruptcy_year(year=1, data_dir="data")
"""

import os
import numpy as np
import pandas as pd

N_FEATURES = 64


def load_bankruptcy_year(year: int, data_dir: str = "data") -> pd.DataFrame:
    """
    Load one year's .arff file (1..5) into a clean pandas DataFrame.

    Returns a DataFrame with columns Attr1..Attr64 (floats) and 'class'
    (int, 0/1). Rows with '?' (missing) are converted to NaN — you decide
    how to handle them in preprocessing (impute vs. drop).
    """
    if year not in range(1, 6):
        raise ValueError("year must be 1..5")

    path = os.path.join(data_dir, f"{year}year.arff")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Couldn't find {path}. See data/README.md for how to download "
            f"the dataset and where to place the .arff files."
        )

    import arff  # liac-arff

    with open(path, "r") as f:
        dataset = arff.load(f)

    columns = [a[0] for a in dataset["attributes"]]
    df = pd.DataFrame(dataset["data"], columns=columns)

    # liac-arff reads numeric attrs as floats already, but missing values
    # sometimes come through as the string '?' depending on encoding.
    df = df.replace("?", np.nan)

    # Standardise the target column name/type.
    target_col = columns[-1]  # 'class' is always last in this dataset
    if target_col != "class":
        df = df.rename(columns={target_col: "class"})
    df["class"] = df["class"].astype(str).str.strip().astype(float).astype(int)

    feature_cols = [c for c in df.columns if c != "class"]
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    return df


def load_all_years(data_dir: str = "data") -> dict:
    """Load all 5 years into a dict {year: DataFrame}. Skips missing files."""
    out = {}
    for y in range(1, 6):
        try:
            out[y] = load_bankruptcy_year(y, data_dir)
        except FileNotFoundError:
            continue
    return out


def make_synthetic_data(n_samples: int = 8000, pos_rate: float = 0.04,
                         random_state: int = 42) -> pd.DataFrame:
    """
    Generates a synthetic dataset with the SAME SHAPE as the real one
    (64 numeric features + binary class, heavily imbalanced) so you can
    build/debug the rest of the pipeline before the real data is in place.

    DO NOT report results from this in your capstone — it's a plumbing
    check, not real financial data. Swap in load_bankruptcy_year() for
    anything you actually present.
    """
    rng = np.random.RandomState(random_state)
    n_pos = int(n_samples * pos_rate)
    n_neg = n_samples - n_pos

    # Give positives (bankrupt) slightly different feature distributions
    # so models have *something* learnable, mimicking real class separation.
    X_neg = rng.normal(loc=0.0, scale=1.0, size=(n_neg, N_FEATURES))
    X_pos = rng.normal(loc=-0.4, scale=1.3, size=(n_pos, N_FEATURES))

    X = np.vstack([X_neg, X_pos])
    y = np.array([0] * n_neg + [1] * n_pos)

    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]

    cols = [f"Attr{i+1}" for i in range(N_FEATURES)]
    df = pd.DataFrame(X, columns=cols)
    df["class"] = y

    # Sprinkle in a few missing values, like the real dataset has.
    mask = rng.rand(*X.shape) < 0.01
    df.loc[:, cols] = df.loc[:, cols].mask(mask)

    return df
