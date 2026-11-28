"""
app.py
======
TITANIC SURVIVAL PREDICTOR — An Interactive Machine Learning Application

Converts the Titanic Decision Tree Classification project into an interactive
Streamlit web application using the exact trained DecisionTreeClassifier
(max_depth=4) and preprocessing pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from predictor import (
    AGE_MAX,
    AGE_MIN,
    FARE_MAX,
    FARE_MIN,
    InputValidationError,
    ModelLoadError,
    PredictionError,
    PredictionResult,
    load_model_bundle,
    predict_survival,
)

# --------------------------------------------------------------------------- #
# Page configuration (must be first Streamlit call)
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="TITANIC SURVIVAL PREDICTOR",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.joblib"
DATA_PATH = APP_DIR / "data" / "titanic.csv"

DEFAULT_INPUTS: dict[str, Any] = {
    "saved_pclass": 2,
    "saved_sex": "Female",
    "saved_age": 28.0,
    "saved_fare": 32.0,
}

WIDGET_KEYS = {
    "saved_pclass": "widget_pclass",
    "saved_sex": "widget_sex",
    "saved_age": "widget_age",
    "saved_fare": "widget_fare",
}

PCLASS_LABELS = {
    1: "1st Class — Upper",
    2: "2nd Class — Middle",
    3: "3rd Class — Lower",
}


# --------------------------------------------------------------------------- #
# Custom Dark Navy & Blue SaaS Styling
# --------------------------------------------------------------------------- #
def inject_custom_css() -> None:
    """Apply clean dark navy & blue accent SaaS styling with responsive spacing."""
    st.markdown(
        """
        <style>
        /* App canvas & typography */
        .stApp {
            background: radial-gradient(circle at 12% 8%, #0F2147 0%, #071022 48%, #050B18 100%);
            color: #F1F5F9;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #09152E 0%, #060E1F 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.14);
        }
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }

        /* Hero banner */
        .hero-box {
            background: linear-gradient(135deg, rgba(15, 27, 53, 0.94) 0%, rgba(19, 39, 80, 0.92) 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 16px;
            padding: 1.5rem 1.85rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 14px 36px rgba(2, 8, 23, 0.55);
        }
        .hero-kicker {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 999px;
            padding: 0.22rem 0.72rem;
            margin-bottom: 0.65rem;
        }
        .hero-title {
            font-size: clamp(1.6rem, 3vw, 2.35rem);
            font-weight: 800;
            letter-spacing: 0.04em;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.15;
        }
        .hero-subtitle {
            font-size: 1.02rem;
            font-weight: 500;
            color: #93C5FD;
            margin: 0.35rem 0 0 0;
        }

        /* SaaS Cards */
        .saas-card {
            background: rgba(15, 27, 53, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(2, 8, 23, 0.35);
        }
        .section-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #E2E8F0;
            margin: 0 0 0.45rem 0;
        }
        .muted-text {
            color: #94A3B8;
            font-size: 0.92rem;
            line-height: 1.55;
        }

        /* Prediction outcome cards */
        .result-banner-survived {
            background: linear-gradient(135deg, rgba(6, 78, 59, 0.55) 0%, rgba(15, 27, 53, 0.92) 100%);
            border: 1px solid rgba(52, 211, 153, 0.45);
            border-left: 5px solid #10B981;
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 28px rgba(6, 78, 59, 0.25);
        }
        .result-banner-not-survived {
            background: linear-gradient(135deg, rgba(127, 29, 29, 0.48) 0%, rgba(15, 27, 53, 0.92) 100%);
            border: 1px solid rgba(248, 113, 113, 0.45);
            border-left: 5px solid #EF4444;
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 28px rgba(127, 29, 29, 0.25);
        }
        .result-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #CBD5E1;
            margin-bottom: 0.2rem;
        }
        .result-value {
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: 0.03em;
            color: #FFFFFF;
            margin: 0;
        }

        /* Metric tiles */
        [data-testid="stMetric"] {
            background: rgba(15, 27, 53, 0.85);
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
        [data-testid="stMetricLabel"] {
            color: #94A3B8;
            font-size: 0.82rem;
        }
        [data-testid="stMetricValue"] {
            color: #F8FAFC;
            font-weight: 700;
        }

        /* Step list */
        .path-step {
            background: rgba(30, 41, 59, 0.65);
            border-left: 3px solid #38BDF8;
            border-radius: 0 8px 8px 0;
            padding: 0.45rem 0.75rem;
            margin-bottom: 0.4rem;
            font-size: 0.88rem;
            color: #E2E8F0;
        }

        /* Disclaimer box */
        .disclaimer-box {
            background: rgba(30, 58, 138, 0.24);
            border: 1px solid rgba(96, 165, 250, 0.35);
            border-radius: 12px;
            padding: 1rem 1.2rem;
            color: #DBEAFE;
            font-size: 0.9rem;
            line-height: 1.55;
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 1rem;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }
            .hero-box {
                padding: 1.15rem 1.15rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Cached resource & data loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading trained Decision Tree model...")
def get_cached_model_bundle(model_path_str: str) -> dict[str, Any]:
    """Load the serialized Joblib model once across reruns."""
    return load_model_bundle(model_path_str)


@st.cache_data(show_spinner=False)
def load_titanic_dataset(data_path_str: str) -> pd.DataFrame | None:
    """Load the real Titanic CSV if present; return None gracefully if absent."""
    path = Path(data_path_str)
    if not path.exists() or not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
        required = {"survived", "pclass", "sex", "age", "fare"}
        if not required.issubset(df.columns):
            return None
        return df
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Session state helpers
# --------------------------------------------------------------------------- #
def init_session_state() -> None:
    """Ensure widget keys and prediction state exist with sensible defaults."""
    for key, val in DEFAULT_INPUTS.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if "prediction_output" not in st.session_state:
        st.session_state["prediction_output"] = None
    if "prediction_inputs" not in st.session_state:
        st.session_state["prediction_inputs"] = None


def reset_inputs_callback() -> None:
    """Reset all passenger inputs to defaults and clear previous prediction."""
    for saved_key, val in DEFAULT_INPUTS.items():
        st.session_state[saved_key] = val
        widget_key = WIDGET_KEYS[saved_key]
        st.session_state[widget_key] = val
    st.session_state["prediction_output"] = None
    st.session_state["prediction_inputs"] = None


def sync_predict_widgets_from_saved() -> None:
    """Restore widget keys from persistent state when returning to Predict Survival."""
    for saved_key, widget_key in WIDGET_KEYS.items():
        if widget_key not in st.session_state:
            st.session_state[widget_key] = st.session_state[saved_key]


# --------------------------------------------------------------------------- #
# Plotly figure helpers
# --------------------------------------------------------------------------- #
def _apply_dark_plotly_theme(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(15, 27, 53, 0.0)",
        plot_bgcolor="rgba(15, 27, 53, 0.35)",
        font=dict(color="#E2E8F0", size=12),
        margin=dict(l=20, r=20, t=46, b=24),
        height=height,
    )
    return fig


def make_probability_chart(surv_prob: float, non_surv_prob: float) -> go.Figure:
    """Interactive horizontal probability comparison chart."""
    fig = go.Figure(
        data=[
            go.Bar(
                y=["Survival Outcome"],
                x=[round(surv_prob * 100, 2)],
                name="Survived",
                orientation="h",
                marker_color="#10B981",
                text=f"Survived: {surv_prob * 100:.1f}%",
                textposition="inside",
                hovertemplate="Survived: %{x:.2f}%<extra></extra>",
            ),
            go.Bar(
                y=["Survival Outcome"],
                x=[round(non_surv_prob * 100, 2)],
                name="Not Survived",
                orientation="h",
                marker_color="#EF4444",
                text=f"Not Survived: {non_surv_prob * 100:.1f}%",
                textposition="inside",
                hovertemplate="Not Survived: %{x:.2f}%<extra></extra>",
            ),
        ]
    )
    fig.update_layout(
        barmode="stack",
        title="Model Class Probability Split",
        xaxis=dict(title="Probability (%)", range=[0, 100], showgrid=False),
        yaxis=dict(showticklabels=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_dark_plotly_theme(fig, height=195)


# --------------------------------------------------------------------------- #
# Shared Header & Sidebar
# --------------------------------------------------------------------------- #
def render_header() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <span class="hero-kicker">Machine Learning Classification Dashboard</span>
            <h1 class="hero-title">TITANIC SURVIVAL PREDICTOR</h1>
            <p class="hero-subtitle">An Interactive Machine Learning Application</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(bundle: dict[str, Any] | None, model_error: str | None) -> str:
    with st.sidebar:
        st.markdown("## 🧭 Navigation")
        section = st.radio(
            "Select View",
            options=[
                "Predict Survival",
                "Dataset Insights",
                "Model Information",
                "About Project",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("### ⚙️ Model Status")
        if bundle is not None:
            metrics = bundle.get("metrics", {})
            test_acc = metrics.get("test_accuracy")
            acc_str = f"{test_acc * 100:.2f}%" if isinstance(test_acc, (int, float)) else "N/A"
            st.success("Model loaded and ready")
            st.caption(
                f"**Algorithm:** Decision Tree (`max_depth=4`)\n\n"
                f"**Features:** `pclass`, `sex`, `age`, `fare`\n\n"
                f"**Test Accuracy:** {acc_str}"
            )
        else:
            st.error("Model unavailable")
            if model_error:
                st.caption(model_error)

        st.markdown("---")
        st.info(
            "Educational ML demonstration built from the Titanic Decision Tree "
            "Classification project. No personal data is collected or stored."
        )
    return section


# --------------------------------------------------------------------------- #
# View 1: Predict Survival
# --------------------------------------------------------------------------- #
def render_predict_view(bundle: dict[str, Any] | None, model_error: str | None) -> None:
    st.markdown(
        """
        <div class="saas-card">
            <div class="section-title">Project Overview</div>
            <p class="muted-text" style="margin-bottom:0;">
                Enter a passenger's class, sex, age, and ticket fare below to estimate historical
                Titanic survival likelihood using the trained <strong>Decision Tree Classifier</strong>
                (<code>max_depth=4</code>). Only the exact four features learned by the original model
                are exposed, preserving training feature order and encoding.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if bundle is None:
        st.error(
            f"Prediction is currently unavailable because the model could not be loaded. {model_error or ''}"
        )
        return

    sync_predict_widgets_from_saved()

    col_input, col_result = st.columns([1.0, 1.15], gap="large")

    with col_input:
        st.markdown("### 🧾 Passenger Details")
        with st.container(border=True):
            pclass = st.selectbox(
                "Passenger Class (pclass)",
                options=[1, 2, 3],
                format_func=lambda x: PCLASS_LABELS[x],
                key="widget_pclass",
                help="Ticket cabin class: 1 = Upper, 2 = Middle, 3 = Lower.",
            )

            sex = st.radio(
                "Sex",
                options=["Male", "Female"],
                horizontal=True,
                key="widget_sex",
                help="Encoded strictly as Male = 0 and Female = 1 to match training.",
            )

            age = st.slider(
                "Age (Years)",
                min_value=0.5,
                max_value=80.0,
                step=0.5,
                key="widget_age",
                help=f"Passenger age in years (validated within {AGE_MIN:.0f}–{AGE_MAX:.0f}).",
            )

            fare = st.slider(
                "Ticket Fare (£)",
                min_value=0.0,
                max_value=515.0,
                step=0.5,
                key="widget_fare",
                help=f"Passenger fare paid in British pounds (validated within £{FARE_MIN:.0f}–£{FARE_MAX:.0f}).",
            )

            st.session_state["saved_pclass"] = pclass
            st.session_state["saved_sex"] = sex
            st.session_state["saved_age"] = age
            st.session_state["saved_fare"] = fare

            btn_predict_col, btn_reset_col = st.columns(2)
            with btn_predict_col:
                predict_clicked = st.button(
                    "Predict Survival",
                    type="primary",
                    width="stretch",
                )
            with btn_reset_col:
                st.button(
                    "Reset Inputs",
                    type="secondary",
                    on_click=reset_inputs_callback,
                    width="stretch",
                )

        st.caption(
            "Feature vector order passed to the model: `['pclass', 'sex', 'age', 'fare']`"
        )

    if predict_clicked:
        try:
            result = predict_survival(
                bundle=bundle,
                pclass=pclass,
                sex=sex,
                age=age,
                fare=fare,
            )
            st.session_state["prediction_output"] = result
            st.session_state["prediction_inputs"] = {
                "pclass": pclass,
                "sex": sex,
                "age": age,
                "fare": fare,
            }
        except InputValidationError as exc:
            st.session_state["prediction_output"] = None
            with col_result:
                st.error(f"Invalid passenger input: {exc}")
        except PredictionError as exc:
            st.session_state["prediction_output"] = None
            with col_result:
                st.error(f"Prediction failed: {exc}")
        except Exception as exc:
            st.session_state["prediction_output"] = None
            with col_result:
                st.error(f"Unexpected error during prediction: {exc}")

    with col_result:
        st.markdown("### 📊 Prediction Results")
        result: PredictionResult | None = st.session_state.get("prediction_output")
        snap = st.session_state.get("prediction_inputs")

        if result is None:
            st.markdown(
                """
                <div class="saas-card" style="min-height: 310px; display:flex; flex-direction:column; justify-content:center;">
                    <div class="section-title" style="color:#38BDF8;">Ready for Inference</div>
                    <p class="muted-text">
                        Adjust the passenger attributes on the left and click
                        <strong>Predict Survival</strong> to run the trained Decision Tree model
                        and inspect class probabilities and decision rules.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            banner_class = (
                "result-banner-survived"
                if result.prediction == 1
                else "result-banner-not-survived"
            )
            badge_icon = "✅" if result.prediction == 1 else "❌"
            st.markdown(
                f"""
                <div class="{banner_class}">
                    <div class="result-label">Predicted Outcome</div>
                    <p class="result-value">{badge_icon} {result.label}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Classification", result.label)
            with m2:
                surv_pct = (
                    f"{result.survival_probability * 100:.1f}%"
                    if result.survival_probability is not None
                    else "N/A"
                )
                st.metric("Survival Probability", surv_pct)
            with m3:
                non_surv_pct = (
                    f"{result.non_survival_probability * 100:.1f}%"
                    if result.non_survival_probability is not None
                    else "N/A"
                )
                st.metric("Non-Survival Probability", non_surv_pct)

            if (
                result.supports_probabilities
                and result.survival_probability is not None
                and result.non_survival_probability is not None
            ):
                st.markdown("**Survival Probability Indicator**")
                st.progress(
                    float(result.survival_probability),
                    text=f"Estimated Survival Likelihood: {result.survival_probability * 100:.1f}%",
                )
                fig_prob = make_probability_chart(
                    result.survival_probability, result.non_survival_probability
                )
                st.plotly_chart(fig_prob, width="stretch", config={"displayModeBar": False})
            else:
                st.info(
                    "This model configuration does not expose class probability estimates (`predict_proba`)."
                )

            with st.container(border=True):
                st.markdown("**Why the model predicted this outcome**")
                if snap:
                    st.caption(
                        f"Evaluated profile: {PCLASS_LABELS[snap['pclass']]} · "
                        f"{snap['sex']} · Age {snap['age']:.1f} yrs · Fare £{snap['fare']:.2f}"
                    )
                if result.decision_steps:
                    for idx, step in enumerate(result.decision_steps, start=1):
                        st.markdown(
                            f'<div class="path-step"><strong>Rule {idx}:</strong> {step}</div>',
                            unsafe_allow_html=True,
                        )
                if result.leaf_counts is not None:
                    not_surv_cnt, surv_cnt = result.leaf_counts
                    total_leaf = not_surv_cnt + surv_cnt
                    st.caption(
                        f"In the training set (571 passengers), {total_leaf} passengers reached this "
                        f"terminal leaf: {surv_cnt} survived and {not_surv_cnt} did not survive."
                    )


# --------------------------------------------------------------------------- #
# View 2: Dataset Insights
# --------------------------------------------------------------------------- #
def render_insights_view() -> None:
    st.markdown("### 📈 Titanic Dataset Insights")
    df = load_titanic_dataset(str(DATA_PATH))
    if df is None:
        st.warning(
            "Dataset file `data/titanic.csv` is not available, so dataset visualizations are hidden "
            "rather than displaying fabricated statistics."
        )
        return

    clean_df = df[["survived", "pclass", "sex", "age", "fare"]].dropna().copy()
    clean_df["Outcome"] = clean_df["survived"].map({0: "Not Survived", 1: "Survived"})
    clean_df["SexLabel"] = clean_df["sex"].str.title()
    clean_df["ClassLabel"] = clean_df["pclass"].map(
        {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Raw Dataset Rows", f"{len(df):,}")
    k2.metric("Cleaned Complete Cases", f"{len(clean_df):,}")
    k3.metric("Cleaned Survival Rate", f"{clean_df['survived'].mean() * 100:.1f}%")
    k4.metric("Median Passenger Age", f"{clean_df['age'].median():.1f} yrs")

    st.caption(
        "Visualizations below are computed directly from the 714 complete-case rows in "
        "`data/titanic.csv` used to train and evaluate the Decision Tree model (177 rows with "
        "missing age were dropped, matching the original notebook)."
    )

    row1_left, row1_right = st.columns(2, gap="large")

    with row1_left:
        surv_counts = (
            clean_df["Outcome"]
            .value_counts()
            .reindex(["Survived", "Not Survived"], fill_value=0)
            .reset_index()
        )
        surv_counts.columns = ["Outcome", "Passengers"]
        fig_dist = px.pie(
            surv_counts,
            names="Outcome",
            values="Passengers",
            hole=0.52,
            title="Overall Survival Distribution (n = 714)",
            color="Outcome",
            color_discrete_map={"Survived": "#10B981", "Not Survived": "#EF4444"},
        )
        fig_dist.update_traces(textinfo="label+percent+value")
        st.plotly_chart(
            _apply_dark_plotly_theme(fig_dist, height=340),
            width="stretch",
            config={"displayModeBar": False},
        )

    with row1_right:
        gender_df = (
            clean_df.groupby(["SexLabel", "Outcome"], as_index=False)
            .size()
            .rename(columns={"size": "Passengers"})
        )
        fig_gender = px.bar(
            gender_df,
            x="SexLabel",
            y="Passengers",
            color="Outcome",
            barmode="group",
            title="Survival by Gender",
            labels={"SexLabel": "Sex", "Passengers": "Number of Passengers"},
            color_discrete_map={"Survived": "#10B981", "Not Survived": "#EF4444"},
            text_auto=True,
        )
        st.plotly_chart(
            _apply_dark_plotly_theme(fig_gender, height=340),
            width="stretch",
            config={"displayModeBar": False},
        )

    row2_left, row2_right = st.columns(2, gap="large")

    with row2_left:
        class_df = (
            clean_df.groupby(["ClassLabel", "Outcome"], as_index=False)
            .size()
            .rename(columns={"size": "Passengers"})
        )
        fig_class = px.bar(
            class_df,
            x="ClassLabel",
            y="Passengers",
            color="Outcome",
            barmode="group",
            category_orders={"ClassLabel": ["1st Class", "2nd Class", "3rd Class"]},
            title="Survival by Passenger Class",
            labels={"ClassLabel": "Passenger Class", "Passengers": "Number of Passengers"},
            color_discrete_map={"Survived": "#10B981", "Not Survived": "#EF4444"},
            text_auto=True,
        )
        st.plotly_chart(
            _apply_dark_plotly_theme(fig_class, height=340),
            width="stretch",
            config={"displayModeBar": False},
        )

    with row2_right:
        fig_age = px.histogram(
            clean_df,
            x="age",
            color="Outcome",
            nbins=24,
            barmode="overlay",
            opacity=0.72,
            title="Age Distribution by Survival Outcome",
            labels={"age": "Age (Years)", "count": "Passengers"},
            color_discrete_map={"Survived": "#38BDF8", "Not Survived": "#F87171"},
        )
        fig_age.update_layout(yaxis_title="Number of Passengers")
        st.plotly_chart(
            _apply_dark_plotly_theme(fig_age, height=340),
            width="stretch",
            config={"displayModeBar": False},
        )


# --------------------------------------------------------------------------- #
# View 3: Model Information
# --------------------------------------------------------------------------- #
def render_model_info_view(bundle: dict[str, Any] | None, model_error: str | None) -> None:
    st.markdown("### 🧠 Model Information & Evaluation")
    if bundle is None:
        st.error(f"Model metadata is unavailable: {model_error or 'Model file not loaded.'}")
        return

    metrics = bundle.get("metrics", {})
    hp = metrics.get("hyperparameters", {})
    cm = metrics.get("confusion_matrix", {})
    importances = metrics.get("feature_importances", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test Accuracy", f"{metrics.get('test_accuracy', 0.0) * 100:.2f}%")
    c2.metric("Training Accuracy", f"{metrics.get('training_accuracy', 0.0) * 100:.2f}%")
    c3.metric("Baseline (Majority)", f"{metrics.get('baseline_accuracy', 0.0) * 100:.2f}%")
    c4.metric("F1 Score (Survived)", f"{metrics.get('f1_survived', 0.0) * 100:.2f}%")

    left_col, right_col = st.columns([1.05, 0.95], gap="large")

    with left_col:
        st.markdown("#### Model Specification")
        spec_rows = [
            {"Property": "Algorithm", "Value": f"Scikit-Learn {metrics.get('algorithm', 'DecisionTreeClassifier')}"},
            {"Property": "Hyperparameters", "Value": f"max_depth={hp.get('max_depth', 4)}, random_state={hp.get('random_state', 42)}"},
            {"Property": "Dataset", "Value": "Seaborn Titanic dataset (891 raw rows -> 714 complete cases)"},
            {"Property": "Train / Test Split", "Value": f"{metrics.get('training_samples', 571)} train / {metrics.get('testing_samples', 143)} test (80/20 stratified)"},
            {"Property": "Target Variable", "Value": "survived (0 = Did Not Survive, 1 = Survived)"},
            {"Property": "Precision / Recall", "Value": f"{metrics.get('precision_survived', 0):.4f} / {metrics.get('recall_survived', 0):.4f}"},
            {"Property": "Mean Squared Error", "Value": f"{metrics.get('mse', 0):.4f}"},
        ]
        st.dataframe(pd.DataFrame(spec_rows), hide_index=True, width="stretch")

        st.markdown("#### Actual Model Input Features (Exact Order)")
        feature_rows = [
            {"Order": 1, "Feature": "pclass", "Type": "int", "Values / Encoding": "1 = 1st Class, 2 = 2nd Class, 3 = 3rd Class"},
            {"Order": 2, "Feature": "sex", "Type": "int", "Values / Encoding": "0 = Male, 1 = Female"},
            {"Order": 3, "Feature": "age", "Type": "float", "Values / Encoding": "Passenger age in years (0.42–80.0 in dataset)"},
            {"Order": 4, "Feature": "fare", "Type": "float", "Values / Encoding": "Ticket fare in £ (0.00–512.33 in dataset)"},
        ]
        st.dataframe(pd.DataFrame(feature_rows), hide_index=True, width="stretch")

    with right_col:
        if importances:
            imp_df = pd.DataFrame(
                [
                    {"Feature": k, "Importance": float(v)}
                    for k, v in importances.items()
                ]
            ).sort_values("Importance", ascending=True)
            fig_imp = px.bar(
                imp_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Gini Feature Importances",
                text=imp_df["Importance"].map(lambda v: f"{v * 100:.1f}%"),
                color="Importance",
                color_continuous_scale="Blues",
            )
            fig_imp.update_layout(coloraxis_showscale=False, xaxis_range=[0, 0.65])
            st.plotly_chart(
                _apply_dark_plotly_theme(fig_imp, height=270),
                width="stretch",
                config={"displayModeBar": False},
            )

        if cm:
            z = [[cm.get("tn", 0), cm.get("fp", 0)], [cm.get("fn", 0), cm.get("tp", 0)]]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=z,
                    x=["Predicted: Not Survived (0)", "Predicted: Survived (1)"],
                    y=["Actual: Not Survived (0)", "Actual: Survived (1)"],
                    text=[[f"TN: {z[0][0]}", f"FP: {z[0][1]}"], [f"FN: {z[1][0]}", f"TP: {z[1][1]}"]],
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False,
                )
            )
            fig_cm.update_layout(title="Test Set Confusion Matrix (n = 143)")
            st.plotly_chart(
                _apply_dark_plotly_theme(fig_cm, height=270),
                width="stretch",
                config={"displayModeBar": False},
            )

    st.markdown("#### Model Limitations & Educational Disclaimer")
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Educational Demonstration Only:</strong> This application is an educational
            machine learning demonstration built for portfolio and learning purposes. It is
            <strong>not</strong> a real-world prediction, safety, or decision-making tool.<br><br>
            <strong>Key Limitations:</strong>
            <ul style="margin-top:0.35rem; margin-bottom:0;">
                <li>Trained on a small historical 1912 dataset (714 complete-case rows after dropping 177 rows with missing age).</li>
                <li>Uses a shallow Decision Tree (<code>max_depth=4</code>) on only four features (<code>pclass</code>, <code>sex</code>, <code>age</code>, <code>fare</code>), omitting family size, cabin, and embarkation port.</li>
                <li>Test accuracy is 79.72% (143 held-out passengers), meaning roughly 1 in 5 test cases are misclassified.</li>
                <li>Probabilities reflect training-leaf empirical frequencies rather than calibrated real-world risk.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# View 4: About Project
# --------------------------------------------------------------------------- #
def render_about_view() -> None:
    st.markdown("### ℹ️ About This Project")
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown(
            """
            <div class="saas-card">
                <div class="section-title">From Jupyter Notebook to Interactive Web App</div>
                <p class="muted-text">
                    This application converts the <strong>Titanic Decision Tree Classification</strong>
                    notebook into a deployable Streamlit machine learning dashboard for the
                    <strong>InternCircle</strong> internship portfolio.
                </p>
                <p class="muted-text" style="margin-bottom:0;">
                    The model pipeline reproduces the exact original preprocessing and training steps:
                    selecting <code>survived</code>, <code>pclass</code>, <code>sex</code>, <code>age</code>,
                    and <code>fare</code>; applying complete-case filtering (714 rows); mapping
                    <code>male=0, female=1</code>; performing a stratified 80/20 split
                    (<code>random_state=42</code>); and fitting <code>DecisionTreeClassifier(max_depth=4)</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b:
        st.markdown(
            """
            <div class="saas-card">
                <div class="section-title">Author & Source Links</div>
                <p class="muted-text">
                    <strong>Author:</strong> Aniket Manchekar<br>
                    <strong>GitHub Profile:</strong>
                    <a href="https://github.com/aniket-844" target="_blank" style="color:#38BDF8;">
                        https://github.com/aniket-844
                    </a><br>
                    <strong>Original Classification Repo:</strong>
                    <a href="https://github.com/aniket-844/Titanic-Decision-Tree-Classification" target="_blank" style="color:#38BDF8;">
                        Titanic-Decision-Tree-Classification
                    </a>
                </p>
                <div class="section-title" style="margin-top:0.85rem;">Privacy & Security</div>
                <p class="muted-text" style="margin-bottom:0;">
                    All predictions run locally on synthetic passenger inputs inside the session.
                    No personal data is collected, logged, or stored, and all inputs are strictly
                    validated before inference.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------- #
# Application Entry Point
# --------------------------------------------------------------------------- #
def main() -> None:
    inject_custom_css()
    init_session_state()

    bundle: dict[str, Any] | None = None
    model_error: str | None = None
    try:
        bundle = get_cached_model_bundle(str(MODEL_PATH))
    except ModelLoadError as exc:
        model_error = str(exc)
    except Exception as exc:
        model_error = f"Unexpected error while loading model: {exc}"

    render_header()
    active_section = render_sidebar(bundle=bundle, model_error=model_error)

    if active_section == "Predict Survival":
        render_predict_view(bundle=bundle, model_error=model_error)
    elif active_section == "Dataset Insights":
        render_insights_view()
    elif active_section == "Model Information":
        render_model_info_view(bundle=bundle, model_error=model_error)
    else:
        render_about_view()


if __name__ == "__main__":
    main()
