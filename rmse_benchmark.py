import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV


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


def rmse(y_true, y_prob):
    return mean_squared_error(y_true, y_prob) ** 0.5


df = generate_data()
X = df.drop(columns=["approved"])
y = df["approved"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

feature_cols = list(X.columns)
preprocessor = ColumnTransformer([("num", StandardScaler(), feature_cols)], remainder="drop")

models = {
    "logistic_balanced": LogisticRegression(max_iter=1200, class_weight="balanced", random_state=42),
    "logistic_unbalanced": LogisticRegression(max_iter=1200, random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=4, random_state=42),
    "hist_gb": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=300, random_state=42),
}

for name, clf in models.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    print(name, f"rmse={rmse(y_test, prob):.4f}")

# Calibrated random forest often improves probability RMSE
rf_base = RandomForestClassifier(n_estimators=400, min_samples_leaf=4, random_state=42)
cal = CalibratedClassifierCV(rf_base, method="sigmoid", cv=5)
pipe_cal = Pipeline([("preprocessor", preprocessor), ("classifier", cal)])
pipe_cal.fit(X_train, y_train)
prob_cal = pipe_cal.predict_proba(X_test)[:, 1]
print("rf_calibrated", f"rmse={rmse(y_test, prob_cal):.4f}")
