"""
tests/test_app.py
=================
Automated unit and Streamlit AppTest suite for Titanic Survival Predictor.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from predictor import (  # noqa: E402
    EXPECTED_FEATURES,
    InputValidationError,
    ModelLoadError,
    PredictionError,
    load_model_bundle,
    predict_survival,
    validate_and_encode_inputs,
)


# --------------------------------------------------------------------------- #
# Model loading & schema tests
# --------------------------------------------------------------------------- #
def test_load_model_bundle_success() -> None:
    bundle = load_model_bundle(PROJECT_ROOT / "model.joblib")
    assert bundle["feature_columns"] == EXPECTED_FEATURES
    assert bundle["target_column"] == "survived"
    assert bundle["sex_encoding"] == {"male": 0, "female": 1}
    assert abs(bundle["metrics"]["test_accuracy"] - 0.7972027972) < 1e-6
    assert abs(bundle["metrics"]["training_accuracy"] - 0.8476357268) < 1e-6


def test_load_model_bundle_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="not found"):
        load_model_bundle(tmp_path / "missing.joblib")


def test_load_model_bundle_malformed_file(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_model.joblib"
    joblib.dump({"unexpected": 123}, bad_file)
    with pytest.raises(ModelLoadError, match="Invalid model bundle"):
        load_model_bundle(bad_file)


def test_load_model_bundle_feature_mismatch(tmp_path: Path) -> None:
    good = load_model_bundle(PROJECT_ROOT / "model.joblib")
    bad = dict(good)
    bad["feature_columns"] = ["sex", "pclass", "age", "fare"]
    bad_file = tmp_path / "wrong_order.joblib"
    joblib.dump(bad, bad_file)
    with pytest.raises(ModelLoadError, match="feature order mismatch"):
        load_model_bundle(bad_file)


# --------------------------------------------------------------------------- #
# Input validation & encoding tests
# --------------------------------------------------------------------------- #
def test_validate_and_encode_inputs_exact_order_and_dtypes() -> None:
    df = validate_and_encode_inputs(pclass=1, sex="Female", age=29.0, fare=100.5)
    assert list(df.columns) == ["pclass", "sex", "age", "fare"]
    assert df.iloc[0]["pclass"] == 1
    assert df.iloc[0]["sex"] == 1
    assert df.iloc[0]["age"] == 29.0
    assert df.iloc[0]["fare"] == 100.5
    assert np.issubdtype(df["pclass"].dtype, np.integer)
    assert np.issubdtype(df["sex"].dtype, np.integer)
    assert np.issubdtype(df["age"].dtype, np.floating)
    assert np.issubdtype(df["fare"].dtype, np.floating)


@pytest.mark.parametrize("bad_pclass", [0, 4, "1", True, None])
def test_invalid_pclass_raises(bad_pclass) -> None:
    with pytest.raises(InputValidationError):
        validate_and_encode_inputs(pclass=bad_pclass, sex="Male", age=25, fare=15)


@pytest.mark.parametrize("bad_sex", ["other", "", 2, True, None])
def test_invalid_sex_raises(bad_sex) -> None:
    with pytest.raises(InputValidationError):
        validate_and_encode_inputs(pclass=2, sex=bad_sex, age=25, fare=15)


@pytest.mark.parametrize("bad_age", [-1.0, 105.0, float("nan"), float("inf"), "abc", None, True])
def test_invalid_age_raises(bad_age) -> None:
    with pytest.raises(InputValidationError):
        validate_and_encode_inputs(pclass=2, sex="Male", age=bad_age, fare=15)


@pytest.mark.parametrize("bad_fare", [-0.5, 650.0, float("nan"), float("inf"), "abc", None, False])
def test_invalid_fare_raises(bad_fare) -> None:
    with pytest.raises(InputValidationError):
        validate_and_encode_inputs(pclass=2, sex="Female", age=25, fare=bad_fare)


# --------------------------------------------------------------------------- #
# Prediction & probability tests
# --------------------------------------------------------------------------- #
def test_predict_survival_female_first_class() -> None:
    bundle = load_model_bundle(PROJECT_ROOT / "model.joblib")
    res = predict_survival(bundle, pclass=1, sex="Female", age=28.0, fare=80.0)
    assert res.prediction == 1
    assert res.label == "SURVIVED"
    assert res.supports_probabilities is True
    assert res.survival_probability is not None
    assert res.non_survival_probability is not None
    assert math.isclose(res.survival_probability + res.non_survival_probability, 1.0, rel_tol=1e-6)
    assert res.survival_probability > 0.5
    assert len(res.decision_steps) >= 1
    assert res.leaf_counts is not None


def test_predict_survival_male_third_class() -> None:
    bundle = load_model_bundle(PROJECT_ROOT / "model.joblib")
    res = predict_survival(bundle, pclass=3, sex="Male", age=28.0, fare=8.0)
    assert res.prediction == 0
    assert res.label == "NOT SURVIVED"
    assert res.supports_probabilities is True
    assert res.non_survival_probability is not None
    assert res.non_survival_probability > 0.5
    assert len(res.decision_steps) >= 1


def test_predict_without_predict_proba_graceful() -> None:
    class HardClassifier:
        def predict(self, X):
            return np.array([1])

    fake_bundle = {
        "model": HardClassifier(),
        "feature_columns": EXPECTED_FEATURES,
    }
    res = predict_survival(fake_bundle, pclass=1, sex="Female", age=28.0, fare=50.0)
    assert res.prediction == 1
    assert res.supports_probabilities is False
    assert res.survival_probability is None
    assert res.non_survival_probability is None


def test_predict_with_invalid_bundle_raises() -> None:
    with pytest.raises(PredictionError):
        predict_survival({}, pclass=1, sex="Male", age=20, fare=10)


# --------------------------------------------------------------------------- #
# End-to-end Streamlit AppTest suite
# --------------------------------------------------------------------------- #
def test_streamlit_app_predict_and_reset() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Set 3rd class Male age 30 fare 10 -> expect NOT SURVIVED
    at.selectbox(key="widget_pclass").set_value(3)
    at.radio(key="widget_sex").set_value("Male")
    at.slider(key="widget_age").set_value(30.0)
    at.slider(key="widget_fare").set_value(10.0)

    predict_btn = next(b for b in at.button if b.label == "Predict Survival")
    predict_btn.click().run()
    assert not at.exception
    metric_values = [m.value for m in at.metric]
    assert "NOT SURVIVED" in metric_values

    # Click Reset Inputs -> defaults restored and prediction cleared
    reset_btn = next(b for b in at.button if b.label == "Reset Inputs")
    reset_btn.click().run()
    assert not at.exception
    assert at.selectbox(key="widget_pclass").value == 2
    assert at.radio(key="widget_sex").value == "Female"
    assert at.slider(key="widget_age").value == 28.0
    assert at.slider(key="widget_fare").value == 32.0
    assert len(at.metric) == 0


def test_streamlit_app_all_sidebar_views() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Customize a value before switching views to verify state persistence across views
    at.selectbox(key="widget_pclass").set_value(1).run()

    for view_name in ["Dataset Insights", "Model Information", "About Project", "Predict Survival"]:
        at.sidebar.radio[0].set_value(view_name).run()
        assert not at.exception, f"Exception on view: {view_name}"

    assert at.selectbox(key="widget_pclass").value == 1
