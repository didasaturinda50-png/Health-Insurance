import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Insurance approval predictor", page_icon=":material/health_and_safety:", layout="wide")
st.title("Health insurance approval predictor")
st.caption("Train a classification model and predict approval probability from user input.")


@st.cache_data(ttl="1h")
def generate_data(n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 66, size=n_samples)
    bmi = rng.normal(27, 4.5, size=n_samples).clip(16, 45)
    annual_income_lpa = rng.normal(8, 4.2, size=n_samples).clip(1.5, 35)
    dependents = rng.integers(0, 6, size=n_samples)
    chronic_disease = rng.binomial(1, 0.22, size=n_samples)
    smoker = rng.binomial(1, 0.28, size=n_samples)
    employment_years = rng.integers(0, 41, size=n_samples)
    previous_claims = rng.poisson(1.1, size=n_samples).clip(0, 7)
    policy_tenure_years = rng.integers(0, 21, size=n_samples)

    risk_score = (
        1.15 * smoker
        + 1.05 * chronic_disease
        + 0.08 * np.maximum(age - 50, 0)
        + 0.10 * np.maximum(bmi - 31, 0)
        + 0.22 * previous_claims
        + 0.12 * dependents
        - 0.20 * annual_income_lpa
        - 0.06 * employment_years
        - 0.04 * policy_tenure_years
        + rng.normal(0, 0.6, size=n_samples)
    )

    approval_prob = 1 / (1 + np.exp(risk_score))
    approved = (rng.random(n_samples) < approval_prob).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "bmi": bmi.round(1),
            "annual_income_lpa": annual_income_lpa.round(2),
            "dependents": dependents,
            "chronic_disease": chronic_disease,
            "smoker": smoker,
            "employment_years": employment_years,
            "previous_claims": previous_claims,
            "policy_tenure_years": policy_tenure_years,
            "approved": approved,
        }
    )


@st.cache_resource
def train_model(data: pd.DataFrame):
    feature_cols = [col for col in data.columns if col != "approved"]
    X = data[feature_cols]
    y = data["approved"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), feature_cols)], remainder="drop"
    )

    baseline_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=1200, class_weight="balanced", random_state=42),
            ),
        ]
    )
    baseline_model.fit(X_train, y_train)

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1200, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    baseline_prob = baseline_model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_prob) ** 0.5
    baseline_rmse = mean_squared_error(y_test, baseline_prob) ** 0.5
    class_wise = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    return model, feature_cols, accuracy, class_wise, y_prob.mean(), rmse, baseline_rmse


data = generate_data()
model, feature_cols, accuracy, class_wise, avg_approval_probability, rmse, baseline_rmse = train_model(data)
rmse_reduction = baseline_rmse - rmse

with st.container(horizontal=True):
    st.metric("Accuracy score", f"{accuracy:.2%}", border=True)
    st.metric("RMSE", f"{rmse:.4f}", delta=f"-{rmse_reduction:.4f}", border=True)
    st.metric("Class 0 recall", f"{class_wise['0']['recall']:.2%}", border=True)
    st.metric("Class 1 recall", f"{class_wise['1']['recall']:.2%}", border=True)

st.caption(f"Baseline RMSE: {baseline_rmse:.4f} | Improved RMSE: {rmse:.4f}")

left, right = st.columns([1, 1])

with left:
    st.subheader("Enter applicant details")
    with st.form("prediction_form", border=True):
        age = st.slider("Age", min_value=18, max_value=70, value=35)
        bmi = st.slider("BMI", min_value=15.0, max_value=45.0, value=26.5, step=0.1)
        annual_income_lpa = st.slider("Annual income (LPA)", min_value=1.0, max_value=40.0, value=8.0, step=0.1)
        dependents = st.slider("Dependents", min_value=0, max_value=7, value=1)
        chronic_disease = st.selectbox("Chronic disease", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        smoker = st.selectbox("Smoker", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        employment_years = st.slider("Employment years", min_value=0, max_value=45, value=8)
        previous_claims = st.slider("Previous claims", min_value=0, max_value=10, value=1)
        policy_tenure_years = st.slider("Policy tenure (years)", min_value=0, max_value=25, value=3)

        submitted = st.form_submit_button("Predict approval", icon=":material/analytics:")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "age": age,
                    "bmi": bmi,
                    "annual_income_lpa": annual_income_lpa,
                    "dependents": dependents,
                    "chronic_disease": chronic_disease,
                    "smoker": smoker,
                    "employment_years": employment_years,
                    "previous_claims": previous_claims,
                    "policy_tenure_years": policy_tenure_years,
                }
            ]
        )

        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0, 1])

        if prediction == 1:
            st.success(f"Prediction: Approved. Confidence: {probability:.2%}")
        else:
            st.error(f"Prediction: Not approved. Approval chance: {probability:.2%}")

with right:
    st.subheader("Training data preview")
    st.dataframe(data.head(20), height=420)

st.info(
    "This demo uses synthetic data for learning purposes. Replace synthetic data with your real dataset for production use.",
    icon=":material/info:",
)
