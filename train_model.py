"""
train_model.py
==============
Reproduces the EXACT training pipeline from the original project:

    aniket-844/Titanic-Decision-Tree-Classification  ->  Titanic_Decision_Tree.ipynb

Original pipeline (inspected cell-by-cell, reproduced line-for-line in behaviour):

    1. Load the Seaborn Titanic dataset.
    2. Keep only: survived, pclass, sex, age, fare
    3. Complete-case analysis: dropna() on those 5 columns  (891 -> 714 rows)
    4. Encode sex: male = 0, female = 1
    5. Cast survived / pclass / sex to int
    6. X = [pclass, sex, age, fare]   (THIS ORDER),  y = survived
    7. train_test_split(test_size=0.2, random_state=42, stratify=y)  -> 571 / 143
    8. DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
    9. Evaluate on the held-out test set.

This script trains that model and writes:
    model.joblib          -> dict with the estimator + feature order + real metrics
    data/titanic.csv      -> the raw source data (so the app can show real insights)
    model/metrics.json    -> evaluation metrics produced by this run

Run:
    python train_model.py

Notes:
    * No SMOTE / scaling / imputation is used - the original project used none.
    * The random seed makes the split, and therefore the metrics, reproducible.
      They should match the notebook exactly (test accuracy 0.7972).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------- #
# Constants taken verbatim from the original notebook
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "titanic.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

SELECTED_COLUMNS = ["survived", "pclass", "sex", "age", "fare"]
FEATURE_COLUMNS = ["pclass", "sex", "age", "fare"]   # order matters!
TARGET_COLUMN = "survived"
SEX_ENCODING = {"male": 0, "female": 1}

TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_DEPTH = 4


def load_data() -> pd.DataFrame:
    """Load the raw Titanic data shipped in data/titanic.csv."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. "
            "Download it with: sns.load_dataset('titanic').to_csv('data/titanic.csv', index=False)"
        )
    return pd.read_csv(DATA_PATH)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the original project's data cleaning exactly."""
    selected = df.loc[:, SELECTED_COLUMNS].copy()

    clean_df = selected.dropna(subset=SELECTED_COLUMNS).copy()

    clean_df["sex"] = clean_df["sex"].map(SEX_ENCODING)
    if clean_df["sex"].isna().any():
        raise ValueError("Unexpected sex category encountered during encoding.")

    clean_df["survived"] = clean_df["survived"].astype(int)
    clean_df["pclass"] = clean_df["pclass"].astype(int)
    clean_df["sex"] = clean_df["sex"].astype(int)

    assert clean_df.isna().sum().sum() == 0, "Missing values remain after cleaning."
    assert clean_df["sex"].isin([0, 1]).all(), "sex must be encoded as 0/1."
    return clean_df


def train() -> dict:
    raw = load_data()
    clean_df = clean(raw)

    X = clean_df.loc[:, FEATURE_COLUMNS].copy()
    y = clean_df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Majority-class baseline (same as the notebook)
    majority_class = int(y_train.value_counts().idxmax())
    baseline_pred = np.full(shape=len(y_test), fill_value=majority_class, dtype=int)
    baseline_accuracy = float(accuracy_score(y_test, baseline_pred))

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "algorithm": "DecisionTreeClassifier",
        "hyperparameters": {"max_depth": MAX_DEPTH, "random_state": RANDOM_STATE},
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_observations": int(len(raw)),
        "cleaned_observations": int(len(clean_df)),
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "training_accuracy": float(accuracy_score(y_train, model.predict(X_train))),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "baseline_accuracy": baseline_accuracy,
        "mse": float(mean_squared_error(y_test, y_pred)),
        "precision_survived": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall_survived": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1_survived": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "feature_importances": {
            name: float(value) for name, value in zip(FEATURE_COLUMNS, model.feature_importances_)
        },
        "class_balance_cleaned": {
            "did_not_survive_0": int((clean_df[TARGET_COLUMN] == 0).sum()),
            "survived_1": int((clean_df[TARGET_COLUMN] == 1).sum()),
        },
        "classification_report": classification_report(
            y_test, y_pred, labels=[0, 1], target_names=["did_not_survive", "survived"],
            output_dict=True, zero_division=0,
        ),
    }

    # Persist a single bundle so the app never has to guess feature order or metadata.
    bundle = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "sex_encoding": SEX_ENCODING,
        "metrics": metrics,
        "sklearn_version": __import__("sklearn").__version__,
    }
    joblib.dump(bundle, MODEL_PATH)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return bundle


if __name__ == "__main__":
    bundle = train()
    m = bundle["metrics"]
    print("=" * 66)
    print("TRAINING COMPLETE - reproduced original pipeline")
    print("=" * 66)
    print(f"Raw rows ......................... {m['raw_observations']}")
    print(f"Cleaned rows (complete case) ..... {m['cleaned_observations']}")
    print(f"Train / Test ..................... {m['training_samples']} / {m['testing_samples']}")
    print(f"Features (order) ................. {bundle['feature_columns']}")
    print(f"Training accuracy ................ {m['training_accuracy']:.4f}")
    print(f"Test accuracy .................... {m['test_accuracy']:.4f}")
    print(f"Majority-class baseline .......... {m['baseline_accuracy']:.4f}")
    print(f"Precision / Recall / F1 (surv.) .. "
          f"{m['precision_survived']:.4f} / {m['recall_survived']:.4f} / {m['f1_survived']:.4f}")
    print(f"Feature importances .............. "
          + ", ".join(f"{k}={v:.4f}" for k, v in m["feature_importances"].items()))
    print(f"\nSaved model bundle -> {MODEL_PATH}")
    print(f"Saved metrics      -> {METRICS_PATH}")

    # Sanity check against the numbers published in the original notebook.
    expected = {"training_accuracy": 0.8476, "test_accuracy": 0.7972, "baseline_accuracy": 0.5944}
    print("\nVerification against the original notebook:")
    all_ok = True
    for key, value in expected.items():
        ok = abs(m[key] - value) < 5e-4
        all_ok &= ok
        print(f"  {key:<20} reproduced={m[key]:.4f} notebook={value:.4f}  {'OK' if ok else 'MISMATCH'}")
    print("\nRESULT:", "Exact reproduction of the original pipeline." if all_ok
          else "WARNING: values differ from the notebook - investigate before deploying.")
