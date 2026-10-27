"""
INGRES Groundwater Prediction — Data Preprocessing Module.

Loads the INGRES dataset, validates it, cleans missing values,
caps outliers (IQR method on features only), and encodes categorical columns.

This module exports `load_and_preprocess()` — it does NOT run any code
at import time. All side effects are behind that function call.
"""
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Default dataset path: <project_root>/data/INGRES_Averaged_Groundwater_Dataset.csv
# Override by setting the INGRES_DATA_PATH environment variable.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "INGRES_Averaged_Groundwater_Dataset.csv"

TARGET_COLUMN = "Net_GW_Availability_Future_Use_ham"
COLUMNS_TO_REMOVE = ["Major_Quality_Parameters", "Other_Quality_Parameters"]


def load_and_preprocess(data_path: Path = None, verbose: bool = False) -> pd.DataFrame:
    """
    Load and preprocess the INGRES groundwater dataset.

    Parameters
    ----------
    data_path : Path, optional
        Path to the CSV file. Defaults to DEFAULT_DATA_PATH.
    verbose : bool
        If True, print progress information.

    Returns
    -------
    pd.DataFrame
        Preprocessed dataframe ready for feature/target splitting.
    """
    import os
    resolved_path = Path(
        os.environ.get("INGRES_DATA_PATH", str(data_path or DEFAULT_DATA_PATH))
    )

    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {resolved_path}\n"
            f"Set the INGRES_DATA_PATH environment variable, or place the CSV at:\n"
            f"  {DEFAULT_DATA_PATH}"
        )

    df = pd.read_csv(resolved_path)

    if verbose:
        print(f"Dataset loaded: {resolved_path}")
        print(f"Shape: {df.shape}")

    # --- Remove low-coverage columns ---
    existing_to_remove = [c for c in COLUMNS_TO_REMOVE if c in df.columns]
    df = df.drop(columns=existing_to_remove)

    # --- Identify column types ---
    categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()
    numerical_columns = df.select_dtypes(include=["number"]).columns.tolist()

    # --- Fill missing values ---
    for col in numerical_columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    for col in categorical_columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    # --- IQR outlier capping on features only (not the target) ---
    feature_columns = [c for c in numerical_columns if c != TARGET_COLUMN]
    for col in feature_columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=lower, upper=upper)

    # --- One-hot encode categorical columns ---
    if categorical_columns:
        df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)

    if verbose:
        print(f"Preprocessed shape: {df.shape}")
        print(f"Missing values remaining: {df.isnull().sum().sum()}")

    return df


def get_feature_target_split(df: pd.DataFrame):
    """
    Split the preprocessed dataframe into features X and target y.

    Parameters
    ----------
    df : pd.DataFrame
        Output from load_and_preprocess().

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X, y) where X contains all columns except the target
        and y is the target column.
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found in dataframe. "
            "Check that preprocessing ran on the correct dataset."
        )
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y
