import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
n_samples = 3000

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

df = pd.DataFrame(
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
        "approved": approved,
    }
)

X = df.drop(columns=["approved"])
y = df["approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

baseline_pipe = Pipeline(
    steps=[
        (
            "prep",
            ColumnTransformer(
                transformers=[("num", StandardScaler(), X.columns)],
                remainder="drop",
            ),
        ),
        ("clf", LogisticRegression(max_iter=1200, class_weight="balanced", random_state=42)),
    ]
)
baseline_pipe.fit(X_train, y_train)

pipe = Pipeline(
    steps=[
        (
            "prep",
            ColumnTransformer(
                transformers=[("num", StandardScaler(), X.columns)],
                remainder="drop",
            ),
        ),
        ("clf", LogisticRegression(max_iter=1200, random_state=42)),
    ]
)
pipe.fit(X_train, y_train)

pred = pipe.predict(X_test)
report = classification_report(y_test, pred, output_dict=True, zero_division=0)
baseline_prob = baseline_pipe.predict_proba(X_test)[:, 1]
improved_prob = pipe.predict_proba(X_test)[:, 1]
baseline_rmse = mean_squared_error(y_test, baseline_prob) ** 0.5
improved_rmse = mean_squared_error(y_test, improved_prob) ** 0.5

print(f"accuracy={accuracy_score(y_test, pred):.4f}")
print(f"class0_recall={report['0']['recall']:.4f}")
print(f"class1_recall={report['1']['recall']:.4f}")
print(f"baseline_rmse={baseline_rmse:.4f}")
print(f"improved_rmse={improved_rmse:.4f}")
print(f"rmse_reduction={baseline_rmse - improved_rmse:.4f}")
