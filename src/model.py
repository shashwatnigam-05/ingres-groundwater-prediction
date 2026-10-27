"""
INGRES Groundwater Prediction — Model Training Script.

Trains multiple regression models on the INGRES dataset, evaluates them,
and saves the best-performing model (Random Forest) as a joblib pipeline.

Usage:
    python -m src.model [--data-path PATH] [--output-dir DIR] [--verbose]

Or run the convenience wrapper:
    python train.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.preprocessing import load_and_preprocess, get_feature_target_split, TARGET_COLUMN

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results"


def build_pipeline(model, numerical_features: list, categorical_features: list) -> Pipeline:
    """Build a sklearn Pipeline with preprocessing + model."""
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def evaluate(name: str, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)
    return {"Model": name, "MAE": round(mae, 4), "MSE": round(mse, 4),
            "RMSE": round(rmse, 4), "R2 Score": round(r2, 4)}


def train(data_path: Path = None, output_dir: Path = None, verbose: bool = True) -> dict:
    """
    Full training pipeline.

    Returns
    -------
    dict
        Model results keyed by model name.
    """
    output_dir = output_dir or DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load and preprocess ---
    df = load_and_preprocess(data_path=data_path, verbose=verbose)
    X, y = get_feature_target_split(df)

    # Identify column types BEFORE splitting
    categorical_features = X.select_dtypes(include=["object", "bool"]).columns.tolist()
    numerical_features = X.select_dtypes(include=["number"]).columns.tolist()

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    if verbose:
        print(f"\nTrain: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

    # --- Models to compare ---
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    results = []
    trained_models = {}

    for name, model in models.items():
        pipeline = build_pipeline(model, numerical_features, categorical_features)
        pipeline.fit(X_train, y_train)
        metrics = evaluate(name, pipeline, X_test, y_test)
        results.append(metrics)
        trained_models[name] = pipeline

        if verbose:
            print(f"\n{'=' * 50}")
            print(name)
            print(f"  MAE : {metrics['MAE']}")
            print(f"  RMSE: {metrics['RMSE']}")
            print(f"  R²  : {metrics['R2 Score']}")

    # --- Save results ---
    results_df = pd.DataFrame(results)
    results_csv = output_dir / "model_results.csv"
    results_df.to_csv(results_csv, index=False)

    if verbose:
        print(f"\n\nMODEL COMPARISON\n{'=' * 70}")
        print(results_df.to_string(index=False))
        print(f"\nResults saved: {results_csv}")

    # --- Save best model (Random Forest) ---
    best_pipeline = trained_models["Random Forest"]
    model_path = output_dir / "groundwater_random_forest.pkl"
    joblib.dump(best_pipeline, model_path)

    if verbose:
        print(f"Model saved: {model_path}")
        print("\nNOTE: The .pkl file is a joblib-serialised scikit-learn Pipeline.")
        print("Only load it from this project — do not load untrusted .pkl files.")

    return {r["Model"]: r for r in results}


def main():
    parser = argparse.ArgumentParser(description="Train INGRES groundwater prediction models.")
    parser.add_argument("--data-path", type=Path, default=None,
                        help="Path to the CSV dataset (default: data/INGRES_Averaged_Groundwater_Dataset.csv)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Directory to save model and results (default: results/)")
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()
    train(data_path=args.data_path, output_dir=args.output_dir, verbose=args.verbose)


if __name__ == "__main__":
    main()
