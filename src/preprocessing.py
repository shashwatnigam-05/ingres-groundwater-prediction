"""
INGRES Groundwater Risk Classification — Data Preprocessing Module.

Loads the INGRES dataset, derives the official CGWB groundwater extraction
risk category (Safe, Semi-Critical, Critical, Over-Exploited), removes
algebraically leaky columns and non-predictive identifiers, and provides
an sklearn-compatible IQRClipper transformer so all statistical fitting
occurs strictly inside cross-validation / training folds.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "INGRES_Averaged_Groundwater_Dataset.csv"

STAGE_COLUMN = "Stage_of_Ground_Water_Extraction_pct"
NET_AVAILABILITY_COLUMN = "Net_GW_Availability_Future_Use_ham"
TARGET_COLUMN = "Risk_Category"

RISK_CATEGORIES = ["Safe", "Semi-Critical", "Critical", "Over-Exploited"]

# Columns excluded from features:
# - Major/Other_Quality_Parameters: >99% missing in the dataset
# - ASSESSMENT_UNIT: constant ("District Summary" in all 742 rows)
# - DISTRICT: 740 unique values across 742 rows (acts as row identifier)
# - Recharge, Environmental Flows, Extractable Resource, Total Extraction,
#   Stage of Extraction, Net GW Availability: algebraically coupled with the
#   CGWB assessment identity and stage definition (target leakage).
COLUMNS_TO_REMOVE = [
    "Major_Quality_Parameters",
    "Other_Quality_Parameters",
]

IDENTIFIER_COLUMNS = [
    "DISTRICT",
    "ASSESSMENT_UNIT",
]

LEAKY_COLUMNS = [
    "Annual_Ground_Water_Recharge_ham",
    "Environmental_Flows_ham",
    "Annual_Extractable_Ground_Water_Resource_ham",
    "Total_Ground_Water_Extraction_ham",
    STAGE_COLUMN,
    NET_AVAILABILITY_COLUMN,
]

NUMERICAL_FEATURES = [
    "Rainfall_mm",
    "Recharge_Worthy_Area_Command_ha",
    "Recharge_Worthy_Area_Total_ha",
    "Hilly_Area_ha",
    "Total_Geographical_Area_ha",
    "Extraction_Domestic_ham",
    "Extraction_Industrial_ham",
    "Extraction_Irrigation_ham",
    "Allocation_Domestic_2025_ham",
]

CATEGORICAL_FEATURES = [
    "STATE",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def stage_to_risk_category(stage_pct: pd.Series) -> pd.Series:
    """
    Map CGWB Stage of Groundwater Extraction (%) to official risk categories:
      - Safe:           <= 70%
      - Semi-Critical:  (70%, 90%]
      - Critical:       (90%, 100%]
      - Over-Exploited: > 100%
    """
    bins = [-np.inf, 70.0, 90.0, 100.0, np.inf]
    return pd.cut(
        stage_pct,
        bins=bins,
        labels=RISK_CATEGORIES,
        right=True,
    ).astype(str)


class IQRClipper(BaseEstimator, TransformerMixin):
    """
    Scikit-learn transformer that clips numerical features to
    [Q1 - factor * IQR, Q3 + factor * IQR] learned strictly from training data.
    """

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.q1_ = np.nanpercentile(arr, 25, axis=0)
        self.q3_ = np.nanpercentile(arr, 75, axis=0)
        iqr = self.q3_ - self.q1_
        self.lower_ = self.q1_ - self.factor * iqr
        self.upper_ = self.q3_ + self.factor * iqr
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(len(self.lower_))], dtype=object)
        return np.asarray(input_features, dtype=object)


def resolve_data_path(data_path: Path = None) -> Path:
    """Resolve dataset path from argument, INGRES_DATA_PATH env var, or default."""
    if data_path is not None:
        resolved = Path(data_path)
    else:
        resolved = Path(os.environ.get("INGRES_DATA_PATH", str(DEFAULT_DATA_PATH)))

    if not resolved.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {resolved}\n"
            f"Set the INGRES_DATA_PATH environment variable, or place the CSV at:\n"
            f"  {DEFAULT_DATA_PATH}"
        )
    return resolved


def load_raw_dataset(data_path: Path = None) -> pd.DataFrame:
    """Load the raw INGRES CSV and attach the derived CGWB Risk_Category column."""
    resolved = resolve_data_path(data_path)
    df = pd.read_csv(resolved)
    if STAGE_COLUMN not in df.columns:
        raise ValueError(f"Required column '{STAGE_COLUMN}' missing from dataset.")
    df[TARGET_COLUMN] = stage_to_risk_category(df[STAGE_COLUMN].fillna(df[STAGE_COLUMN].median()))
    return df


def load_and_preprocess(data_path: Path = None, verbose: bool = False) -> pd.DataFrame:
    """
    Load the INGRES dataset, derive the CGWB risk category target, and keep only
    leakage-free predictors plus the target column.

    Note: Statistical imputation, IQR clipping, scaling, and one-hot encoding
    are intentionally performed inside the scikit-learn Pipeline during model
    fitting so that no test-set statistics leak into training.
    """
    resolved_path = resolve_data_path(data_path)
    df = pd.read_csv(resolved_path)

    if verbose:
        print(f"Dataset loaded: {resolved_path}")
        print(f"Raw shape: {df.shape}")

    if STAGE_COLUMN not in df.columns:
        raise ValueError(f"Column '{STAGE_COLUMN}' is required to derive '{TARGET_COLUMN}'.")

    # Derive target before dropping leaky columns
    stage_clean = df[STAGE_COLUMN].fillna(df[STAGE_COLUMN].median())
    df[TARGET_COLUMN] = stage_to_risk_category(stage_clean)

    # Drop sparse quality columns, identifiers, and algebraically leaky columns
    cols_to_drop = [
        c for c in (COLUMNS_TO_REMOVE + IDENTIFIER_COLUMNS + LEAKY_COLUMNS)
        if c in df.columns
    ]
    df = df.drop(columns=cols_to_drop)

    # Clean missing values on kept columns (fallback for standalone callers)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in df.select_dtypes(include=["object", "string"]).columns if c != TARGET_COLUMN]

    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    if verbose:
        print(f"Leakage-free shape: {df.shape}")
        print(f"Target distribution:\n{df[TARGET_COLUMN].value_counts().to_string()}")

    return df


def get_feature_target_split(df: pd.DataFrame):
    """
    Split the dataframe into leakage-free features X and target y (Risk_Category).
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found in dataframe. "
            "Check that load_and_preprocess() ran on the dataset."
        )
    available_features = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[available_features].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y
