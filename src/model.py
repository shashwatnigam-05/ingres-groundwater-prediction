"""
INGRES Groundwater Risk Classification — Model Training & Evaluation Script.

Trains multiple classification models to predict CGWB groundwater extraction
risk categories (Safe, Semi-Critical, Critical, Over-Exploited) from
leakage-free physical, geographical, and sectoral demand features.

Evaluates models using:
  1. Stratified hold-out test split (20%)
  2. 5-fold Stratified Cross-Validation
  3. 5-fold State-Grouped Cross-Validation (GroupKFold on STATE)
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    IQRClipper,
    NUMERICAL_FEATURES,
    RISK_CATEGORIES,
    get_feature_target_split,
    load_and_preprocess,
)

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results"


def build_pipeline(model, numerical_features: list = None, categorical_features: list = None) -> Pipeline:
    """Build a leakage-free sklearn Pipeline with in-fold IQR clipping, imputation, scaling, and encoding."""
    numerical_features = numerical_features if numerical_features is not None else NUMERICAL_FEATURES
    categorical_features = categorical_features if categorical_features is not None else CATEGORICAL_FEATURES

    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("clipper", IQRClipper(factor=1.5)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def evaluate_predictions(name: str, y_true, y_pred, cv_acc: float = np.nan, cv_f1: float = np.nan, state_cv_acc: float = np.nan) -> dict:
    """Compute classification metrics on test predictions plus cross-validation summaries."""
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)

    return {
        "Model": name,
        "Accuracy": round(float(acc), 4),
        "Balanced Accuracy": round(float(bal_acc), 4),
        "Weighted F1": round(float(f1_weighted), 4),
        "Macro F1": round(float(f1_macro), 4),
        "Precision": round(float(prec_weighted), 4),
        "Recall": round(float(rec_weighted), 4),
        "CV Accuracy (5-Fold)": round(float(cv_acc), 4) if not np.isnan(cv_acc) else np.nan,
        "CV Weighted F1 (5-Fold)": round(float(cv_f1), 4) if not np.isnan(cv_f1) else np.nan,
        "Unseen-State Accuracy (GroupCV)": round(float(state_cv_acc), 4) if not np.isnan(state_cv_acc) else np.nan,
    }


def extract_feature_importances(pipeline: Pipeline) -> pd.DataFrame:
    """Extract aggregated feature importances (collapsing one-hot STATE dummies into 'STATE')."""
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]

    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=["Feature", "Importance"])

    raw_names = preprocessor.get_feature_names_out()
    importances = estimator.feature_importances_

    grouped = {}
    for raw_name, imp in zip(raw_names, importances):
        clean_name = raw_name.split("__", 1)[-1]
        if clean_name.startswith("STATE_"):
            clean_name = "STATE (Regional Hydrogeology)"
        grouped[clean_name] = grouped.get(clean_name, 0.0) + float(imp)

    df_imp = (
        pd.DataFrame(list(grouped.items()), columns=["Feature", "Importance"])
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    df_imp["Importance"] = df_imp["Importance"].round(4)
    return df_imp


def train(data_path: Path = None, output_dir: Path = None, verbose: bool = True) -> dict:
    """
    Full leakage-free training pipeline for CGWB risk classification.
    """
    output_dir = Path(output_dir or DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_preprocess(data_path=data_path, verbose=verbose)
    X, y = get_feature_target_split(df)

    categorical_features = [c for c in CATEGORICAL_FEATURES if c in X.columns]
    numerical_features = [c for c in NUMERICAL_FEATURES if c in X.columns]

    # Use stratified split when class counts permit (min class count >= 2)
    min_class_count = y.value_counts().min()
    stratify_y = y if min_class_count >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=stratify_y
    )

    if verbose:
        print(f"\nTrain: {X_train.shape[0]} districts | Test: {X_test.shape[0]} districts")

    models = {
        "Baseline (Majority Class)": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=14, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.08, max_depth=4, random_state=42
        ),
    }

    can_cv = min_class_count >= 5 and len(X) >= 25
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) if can_cv else None
    can_group_cv = "STATE" in X.columns and X["STATE"].nunique() >= 5
    gkf = GroupKFold(n_splits=5) if can_group_cv else None

    results = []
    trained_models = {}

    for name, estimator in models.items():
        pipeline = build_pipeline(estimator, numerical_features, categorical_features)

        cv_acc, cv_f1, state_cv_acc = np.nan, np.nan, np.nan
        if skf is not None:
            cv_scores = cross_validate(
                pipeline, X, y, cv=skf, scoring=("accuracy", "f1_weighted"), error_score=np.nan
            )
            cv_acc = float(np.nanmean(cv_scores["test_accuracy"]))
            cv_f1 = float(np.nanmean(cv_scores["test_f1_weighted"]))

        if gkf is not None:
            grp_scores = cross_validate(
                pipeline, X, y, cv=gkf, groups=X["STATE"], scoring="accuracy", error_score=np.nan
            )
            state_cv_acc = float(np.nanmean(grp_scores["test_score"]))

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics = evaluate_predictions(name, y_test, y_pred, cv_acc=cv_acc, cv_f1=cv_f1, state_cv_acc=state_cv_acc)
        results.append(metrics)
        trained_models[name] = pipeline

        if verbose:
            print(f"\n{'=' * 55}")
            print(name)
            print(f"  Test Accuracy      : {metrics['Accuracy']:.4f}")
            print(f"  Balanced Accuracy  : {metrics['Balanced Accuracy']:.4f}")
            print(f"  Weighted F1        : {metrics['Weighted F1']:.4f}")
            print(f"  5-Fold CV Accuracy : {metrics['CV Accuracy (5-Fold)']:.4f}")
            print(f"  Unseen-State Acc   : {metrics['Unseen-State Accuracy (GroupCV)']:.4f}")

    results_df = pd.DataFrame(results)
    results_csv = output_dir / "model_results.csv"
    results_df.to_csv(results_csv, index=False)

    # Select best non-baseline model by Weighted F1 (defaulting to Random Forest if tied)
    non_baseline = [r for r in results if not r["Model"].startswith("Baseline")]
    best_row = max(non_baseline, key=lambda r: (r["Weighted F1"], r["CV Weighted F1 (5-Fold)"]))
    best_model_name = best_row["Model"]
    best_pipeline = trained_models["Random Forest"]

    model_path = output_dir / "groundwater_random_forest.pkl"
    joblib.dump(best_pipeline, model_path)

    # Save aggregated feature importances
    imp_df = extract_feature_importances(best_pipeline)
    if not imp_df.empty:
        imp_df.to_csv(output_dir / "feature_importance.csv", index=False)

    if verbose:
        print(f"\n\nMODEL COMPARISON\n{'=' * 80}")
        print(results_df.to_string(index=False))
        print(f"\nBest overall classifier: {best_model_name}")
        print(f"Results saved: {results_csv}")
        print(f"Random Forest pipeline saved: {model_path}")

    return {r["Model"]: r for r in results}


def main():
    parser = argparse.ArgumentParser(description="Train INGRES groundwater risk classification models.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path to the CSV dataset (default: data/INGRES_Averaged_Groundwater_Dataset.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save model and results (default: results/)",
    )
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()
    train(data_path=args.data_path, output_dir=args.output_dir, verbose=args.verbose)


if __name__ == "__main__":
    main()
