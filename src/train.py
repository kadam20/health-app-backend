# src/train.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
import joblib
import mlflow
import mlflow.sklearn
import os

# Ensure MLflow saves to a local, writable folder
mlflow.set_tracking_uri("file:./mlruns")

# Set experiment name (creates it if missing)
mlflow.set_experiment("diabetes_mlops_experiment")

# Load data
df = pd.read_csv("data/data.csv")

# Transforming target variable to binary
df["target_diabetes"] = (df["Medical Condition"].str.lower() == "diabetes").astype(int)

# Dropping unnecessary columns
df = df.drop(columns=["random_notes", "noise_col", "Medical Condition"], errors="ignore")

# Separate numerical and categorical features
num_features = [
    "Age",
    "Glucose",
    "Blood Pressure",
    "BMI",
    "Oxygen Saturation",
    "LengthOfStay",
    "Cholesterol",
    "Triglycerides",
    "HbA1c",
    "Sleep Hours",
    "Diet Score",
    "Stress Level",
]
cat_features = ["Gender", "Smoking", "Alcohol", "Physical Activity", "Family History"]

# Fill missing categorical values
df[cat_features] = df[cat_features].fillna("missing")

# Splitting data into features and target
X = df[num_features + cat_features]
y = df["target_diabetes"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=1
)

# Numeric preprocessing pipeline
num_pipeline = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

# Categorical preprocessing pipeline
cat_pipeline = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

# Combined preprocessor
preprocessor = ColumnTransformer(
    [
        ("num", num_pipeline, num_features),
        ("cat", cat_pipeline, cat_features),
    ]
)

# Define models
models = {
    "logreg": LogisticRegression(max_iter=1000),
    "rf": RandomForestClassifier(n_estimators=200, random_state=42),
    "nb": GaussianNB(),
    "dt": DecisionTreeClassifier(),
    "xgb": XGBClassifier(use_label_encoder=False, eval_metric="logloss"),
}

# Ensure model output folder exists
os.makedirs("models", exist_ok=True)

# Train, evaluate, and log models
for name, model in models.items():
    with mlflow.start_run(run_name=name):
        # Build pipeline
        pipe = Pipeline(
            [
                ("pre", preprocessor),
                ("clf", model),
            ]
        )

        # Train model
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]

        # Evaluate
        auc = roc_auc_score(y_test, probs)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)

        # Log metrics
        mlflow.log_metric("auc", auc)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)

        # Log model to MLflow
        mlflow.sklearn.log_model(pipe, name="model")

        print(f"{name}: AUC={auc:.3f}, ACC={acc:.3f}")

        # Save the model locally
        joblib.dump(pipe, f"models/{name}_pipeline.joblib")
