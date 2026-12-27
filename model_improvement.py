"""
Task 3: Model Improvement
Place student_performance_dataset.csv in this folder, then run:
    python model_improvement.py

The target column defaults to "Result". Change TARGET_COLUMN below if needed.
The script automatically uses available numeric/categorical columns, performs
safe feature engineering when matching columns exist, tunes Random Forest with
5-fold stratified cross-validation, and compares baseline vs tuned models.
"""

from pathlib import Path
import json
import warnings
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report
)

warnings.filterwarnings("ignore")

DATA_FILE = "student_performance_dataset.csv"
TARGET_COLUMN = "Result"
TEST_SIZE = 0.20
RANDOM_STATE = 42


def add_engineered_features(data):
    """Create extra features only when their source columns are present."""
    data = data.copy()
    if {"Study_Hours", "Attendance_Percentage"}.issubset(data.columns):
        data["Study_Attendance"] = (
            pd.to_numeric(data["Study_Hours"], errors="coerce")
            * pd.to_numeric(data["Attendance_Percentage"], errors="coerce") / 100
        )
    if {"Previous_Score", "Study_Hours"}.issubset(data.columns):
        data["PreviousScore_per_StudyHour"] = (
            pd.to_numeric(data["Previous_Score"], errors="coerce")
            / pd.to_numeric(data["Study_Hours"], errors="coerce").replace(0, pd.NA)
        )
    return data


def make_preprocessor(X):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []
    if numeric_features:
        transformers.append(("num", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("cat", categorical_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers), numeric_features, categorical_features


def evaluate(model, X_test, y_test, model_name):
    predictions = model.predict(X_test)
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
        "F1_Score": f1_score(y_test, predictions, average="weighted", zero_division=0)
    }, predictions


def main():
    folder = Path(__file__).resolve().parent
    data_path = folder / DATA_FILE

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            f"Copy your CSV file into this folder and name it {DATA_FILE}."
        )

    df = pd.read_csv(data_path)
    print("Dataset shape:", df.shape)
    print("\nFirst five rows:\n", df.head())

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found. "
            f"Available columns: {df.columns.tolist()}. "
            "Edit TARGET_COLUMN at the top of this file."
        )

    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    df = add_engineered_features(df)

    # Remove identifier-like/name columns and the target from input features.
    drop_columns = [TARGET_COLUMN]
    for col in ["Name", "Student_ID", "ID", "Final_Score"]:
        if col in df.columns:
            drop_columns.append(col)

    X = df.drop(columns=drop_columns, errors="ignore")
    y = df[TARGET_COLUMN]

    if X.shape[1] == 0:
        raise ValueError("No input features remain. Check the dataset columns.")

    # Stratification needs at least two samples in every target class.
    stratify_values = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=stratify_values
    )

    preprocessor, numeric_cols, categorical_cols = make_preprocessor(X_train)
    print("\nNumeric features:", numeric_cols)
    print("Categorical features:", categorical_cols)

    results = []

    # Baseline Logistic Regression
    logistic = Pipeline([
        ("preprocess", preprocessor),
        ("model", LogisticRegression(max_iter=2000))
    ])
    logistic.fit(X_train, y_train)
    row, _ = evaluate(logistic, X_test, y_test, "Logistic Regression (baseline)")
    results.append(row)

    # Baseline Random Forest
    rf_baseline = Pipeline([
        ("preprocess", preprocessor),
        ("model", RandomForestClassifier(random_state=RANDOM_STATE))
    ])
    rf_baseline.fit(X_train, y_train)
    row, _ = evaluate(rf_baseline, X_test, y_test, "Random Forest (baseline)")
    results.append(row)

    # Tuned Random Forest with 5-fold cross-validation (or fewer folds for small data).
    min_class_count = int(y_train.value_counts().min())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        raise ValueError("Not enough training examples per class for cross-validation.")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    tuned_pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", RandomForestClassifier(random_state=RANDOM_STATE))
    ])
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2]
    }

    search = GridSearchCV(
        tuned_pipeline,
        param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        refit=True
    )
    search.fit(X_train, y_train)

    row, tuned_predictions = evaluate(
        search.best_estimator_, X_test, y_test, "Random Forest (improved)"
    )
    results.append(row)

    results_df = pd.DataFrame(results)
    results_df.to_csv(folder / "model_comparison_results.csv", index=False)

    with open(folder / "best_hyperparameters.json", "w", encoding="utf-8") as file:
        json.dump(search.best_params_, file, indent=4)

    with open(folder / "classification_report.txt", "w", encoding="utf-8") as file:
        file.write(classification_report(y_test, tuned_predictions, zero_division=0))

    print("\nBest parameters:", search.best_params_)
    print(f"Best cross-validation accuracy ({n_splits}-fold): {search.best_score_:.4f}")
    print("\nModel comparison:\n", results_df.to_string(index=False))
    print("\nImproved model classification report:\n")
    print(classification_report(y_test, tuned_predictions, zero_division=0))
    print("\nSaved: model_comparison_results.csv, best_hyperparameters.json, classification_report.txt")


if __name__ == "__main__":
    main()
