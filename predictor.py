"""
predictor.py
============
Core model loading, input validation, inference, and decision-path explanation
for the Titanic Survival Predictor Streamlit application.

Strictly preserves the exact feature names, order, encoding, and data types
expected by the trained DecisionTreeClassifier(max_depth=4, random_state=42):
    Feature order : ["pclass", "sex", "age", "fare"]
    pclass        : int in {1, 2, 3}
    sex           : int {"male": 0, "female": 1}
    age           : float
    fare          : float
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

EXPECTED_FEATURES = ["pclass", "sex", "age", "fare"]
SEX_ENCODING = {"male": 0, "female": 1}
AGE_MIN, AGE_MAX = 0.0, 100.0
FARE_MIN, FARE_MAX = 0.0, 600.0


class ModelLoadError(Exception):
    """Raised when the model artifact is missing, unreadable, or malformed."""


class InputValidationError(Exception):
    """Raised when passenger inputs fail validation."""


class PredictionError(Exception):
    """Raised when model inference fails unexpectedly."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured output returned from predict_survival()."""

    prediction: int
    label: str
    survival_probability: float | None
    non_survival_probability: float | None
    supports_probabilities: bool
    feature_frame: pd.DataFrame
    decision_steps: list[str]
    leaf_counts: tuple[int, int] | None  # (not_survived_count, survived_count)


def default_model_path() -> Path:
    """Return the path to model.joblib relative to this module."""
    return Path(__file__).resolve().parent / "model.joblib"


def load_model_bundle(model_path: str | Path | None = None) -> dict[str, Any]:
    """
    Load and validate the saved Joblib model bundle.

    Only loads the local verified model artifact created by train_model.py.
    """
    resolved = Path(model_path) if model_path is not None else default_model_path()
    if not resolved.exists():
        raise ModelLoadError(
            f"Model file not found at '{resolved.name}'. "
            "Please run 'python train_model.py' to generate model.joblib."
        )
    if not resolved.is_file():
        raise ModelLoadError(f"Expected a file at '{resolved}', but found a directory.")

    try:
        bundle = joblib.load(resolved)
    except Exception as exc:
        raise ModelLoadError(
            f"Unable to load the trained model from '{resolved.name}': {exc}"
        ) from exc

    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ModelLoadError(
            "Invalid model bundle format. Expected a dictionary containing 'model'."
        )

    feature_columns = bundle.get("feature_columns")
    if feature_columns != EXPECTED_FEATURES:
        raise ModelLoadError(
            f"Model feature order mismatch: expected {EXPECTED_FEATURES}, "
            f"found {feature_columns}."
        )

    model = bundle["model"]
    if not hasattr(model, "predict"):
        raise ModelLoadError("Loaded object does not implement a predict() method.")

    return bundle


def validate_and_encode_inputs(
    pclass: Any,
    sex: Any,
    age: Any,
    fare: Any,
) -> pd.DataFrame:
    """
    Validate raw user inputs and convert them into a 1-row DataFrame matching
    the exact feature order and dtypes used during model training.
    """
    # Validate passenger class
    if isinstance(pclass, bool) or pclass not in (1, 2, 3):
        raise InputValidationError(
            "Passenger Class must be 1 (1st Class), 2 (2nd Class), or 3 (3rd Class)."
        )
    pclass_int = int(pclass)

    # Validate and encode sex
    if isinstance(sex, str):
        sex_key = sex.strip().lower()
        if sex_key not in SEX_ENCODING:
            raise InputValidationError("Sex must be either 'Male' or 'Female'.")
        sex_int = SEX_ENCODING[sex_key]
    elif not isinstance(sex, bool) and sex in (0, 1):
        sex_int = int(sex)
    else:
        raise InputValidationError("Sex must be either 'Male' or 'Female'.")

    # Validate age
    if isinstance(age, bool) or age is None:
        raise InputValidationError("Age must be a valid number.")
    try:
        age_float = float(age)
    except (TypeError, ValueError) as exc:
        raise InputValidationError("Age must be a valid numeric value.") from exc
    if not math.isfinite(age_float) or age_float < AGE_MIN or age_float > AGE_MAX:
        raise InputValidationError(
            f"Age must be between {AGE_MIN:.0f} and {AGE_MAX:.0f} years."
        )

    # Validate fare
    if isinstance(fare, bool) or fare is None:
        raise InputValidationError("Fare must be a valid number.")
    try:
        fare_float = float(fare)
    except (TypeError, ValueError) as exc:
        raise InputValidationError("Fare must be a valid numeric value.") from exc
    if not math.isfinite(fare_float) or fare_float < FARE_MIN or fare_float > FARE_MAX:
        raise InputValidationError(
            f"Ticket Fare must be between £{FARE_MIN:.0f} and £{FARE_MAX:.0f}."
        )

    # Construct single-row DataFrame in the exact training column order
    frame = pd.DataFrame(
        [
            {
                "pclass": pclass_int,
                "sex": sex_int,
                "age": age_float,
                "fare": fare_float,
            }
        ],
        columns=EXPECTED_FEATURES,
    )
    frame["pclass"] = frame["pclass"].astype(int)
    frame["sex"] = frame["sex"].astype(int)
    frame["age"] = frame["age"].astype(float)
    frame["fare"] = frame["fare"].astype(float)
    return frame


def _format_rule(feature_name: str, threshold: float, went_left: bool) -> str:
    """Format a single Decision Tree split condition into human-readable text."""
    comparator = "≤" if went_left else ">"
    if feature_name == "sex":
        return "Sex is Male (encoded = 0 ≤ 0.5)" if went_left else "Sex is Female (encoded = 1 > 0.5)"
    if feature_name == "pclass":
        return f"Passenger Class {comparator} {threshold:.2f}"
    if feature_name == "age":
        return f"Age {comparator} {threshold:.1f} years"
    if feature_name == "fare":
        return f"Ticket Fare {comparator} £{threshold:.2f}"
    return f"{feature_name} {comparator} {threshold:.2f}"


def extract_decision_path(
    model: Any,
    feature_frame: pd.DataFrame,
    feature_names: list[str] | None = None,
) -> tuple[list[str], tuple[int, int] | None]:
    """
    Extract the exact sequence of split conditions evaluated by a scikit-learn
    DecisionTreeClassifier for the provided 1-row DataFrame.
    """
    names = feature_names or EXPECTED_FEATURES
    if not (hasattr(model, "decision_path") and hasattr(model, "tree_")):
        return [], None

    tree = model.tree_
    node_indicator = model.decision_path(feature_frame)
    node_indices = node_indicator.indices
    leaf_id = int(model.apply(feature_frame)[0])

    steps: list[str] = []
    for pos, node_id in enumerate(node_indices):
        if int(node_id) == leaf_id:
            break
        feature_idx = int(tree.feature[node_id])
        threshold = float(tree.threshold[node_id])
        next_node = int(node_indices[pos + 1])
        went_left = next_node == int(tree.children_left[node_id])
        steps.append(_format_rule(names[feature_idx], threshold, went_left))

    leaf_values = tree.value[leaf_id][0]
    if len(leaf_values) >= 2:
        # Handle both raw counts and normalized proportions cleanly
        n_samples = int(tree.n_node_samples[leaf_id])
        total_val = float(np.sum(leaf_values))
        if abs(total_val - 1.0) < 1e-6 and n_samples > 1:
            not_surv = int(round(float(leaf_values[0]) * n_samples))
            surv = int(round(float(leaf_values[1]) * n_samples))
        else:
            not_surv = int(round(float(leaf_values[0])))
            surv = int(round(float(leaf_values[1])))
        return steps, (not_surv, surv)

    return steps, None


def predict_survival(
    bundle: dict[str, Any],
    pclass: Any,
    sex: Any,
    age: Any,
    fare: Any,
) -> PredictionResult:
    """Validate inputs, run model.predict() and model.predict_proba(), and return structured results."""
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise PredictionError("Model bundle is not loaded or is invalid.")

    feature_names = bundle.get("feature_columns", EXPECTED_FEATURES)
    if feature_names != EXPECTED_FEATURES:
        raise PredictionError("Model feature columns do not match expected schema.")

    feature_frame = validate_and_encode_inputs(pclass=pclass, sex=sex, age=age, fare=fare)
    model = bundle["model"]

    try:
        raw_pred = model.predict(feature_frame)
        pred_class = int(raw_pred[0])
    except Exception as exc:
        raise PredictionError(f"Prediction failed during model inference: {exc}") from exc

    if pred_class not in (0, 1):
        raise PredictionError(f"Unexpected predicted class label: {pred_class}")

    supports_proba = hasattr(model, "predict_proba")
    surv_prob: float | None = None
    non_surv_prob: float | None = None

    if supports_proba:
        try:
            probs = model.predict_proba(feature_frame)[0]
            classes = list(getattr(model, "classes_", [0, 1]))
            idx_0 = classes.index(0) if 0 in classes else 0
            idx_1 = classes.index(1) if 1 in classes else 1
            non_surv_prob = float(np.clip(probs[idx_0], 0.0, 1.0))
            surv_prob = float(np.clip(probs[idx_1], 0.0, 1.0))
        except Exception as exc:
            raise PredictionError(
                f"Probability estimation failed during predict_proba(): {exc}"
            ) from exc

    steps, leaf_counts = extract_decision_path(model, feature_frame, feature_names)
    label = "SURVIVED" if pred_class == 1 else "NOT SURVIVED"

    return PredictionResult(
        prediction=pred_class,
        label=label,
        survival_probability=surv_prob,
        non_survival_probability=non_surv_prob,
        supports_probabilities=supports_proba,
        feature_frame=feature_frame,
        decision_steps=steps,
        leaf_counts=leaf_counts,
    )
