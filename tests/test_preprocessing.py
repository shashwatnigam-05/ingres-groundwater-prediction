"""
Tests for the INGRES groundwater prediction preprocessing module.

These tests use the actual dataset file if available, and a synthetic
in-memory dataset as a fallback — so they run in CI without the CSV.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from io import StringIO

from src.preprocessing import (
    load_and_preprocess,
    get_feature_target_split,
    TARGET_COLUMN,
    COLUMNS_TO_REMOVE,
    PROJECT_ROOT,
)

# ---------------------------------------------------------------------------
# Synthetic dataset for unit tests (no CSV required)
# ---------------------------------------------------------------------------
SYNTHETIC_CSV = """STATE,DISTRICT,ASSESSMENT_UNIT,Rainfall_mm,Recharge_Worthy_Area_Command_ha,Recharge_Worthy_Area_Total_ha,Hilly_Area_ha,Total_Geographical_Area_ha,Annual_Ground_Water_Recharge_ham,Environmental_Flows_ham,Annual_Extractable_Ground_Water_Resource_ham,Extraction_Domestic_ham,Extraction_Industrial_ham,Extraction_Irrigation_ham,Total_Ground_Water_Extraction_ham,Stage_of_Ground_Water_Extraction_pct,Allocation_Domestic_2025_ham,Net_GW_Availability_Future_Use_ham,Major_Quality_Parameters,Other_Quality_Parameters
StateA,DistrictA,Unit1,1200.0,0.0,50000.0,100000.0,200000.0,5000.0,500.0,4500.0,200.0,50.0,100.0,350.0,7.8,250.0,3900.0,,
StateA,DistrictB,Unit2,1500.0,0.0,60000.0,120000.0,250000.0,6000.0,600.0,5400.0,300.0,60.0,150.0,510.0,9.4,320.0,4570.0,,
StateB,DistrictC,Unit3,800.0,1000.0,40000.0,80000.0,180000.0,4000.0,400.0,3600.0,150.0,30.0,80.0,260.0,7.2,200.0,3120.0,,
StateB,DistrictD,Unit4,2000.0,500.0,70000.0,150000.0,300000.0,8000.0,800.0,7200.0,400.0,100.0,200.0,700.0,9.7,450.0,6100.0,,
StateA,DistrictA,Summary,1300.0,500.0,55000.0,110000.0,210000.0,5500.0,550.0,4950.0,250.0,55.0,120.0,425.0,8.6,275.0,4200.0,,
"""


@pytest.fixture
def synthetic_csv(tmp_path):
    """Write a synthetic CSV and return its Path."""
    csv_file = tmp_path / "test_dataset.csv"
    csv_file.write_text(SYNTHETIC_CSV)
    return csv_file


def test_load_and_preprocess_returns_dataframe(synthetic_csv):
    df = load_and_preprocess(data_path=synthetic_csv, verbose=False)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 5


def test_columns_to_remove_are_dropped(synthetic_csv):
    df = load_and_preprocess(data_path=synthetic_csv, verbose=False)
    for col in COLUMNS_TO_REMOVE:
        assert col not in df.columns, f"Column {col} should have been removed."


def test_target_column_present(synthetic_csv):
    df = load_and_preprocess(data_path=synthetic_csv, verbose=False)
    assert TARGET_COLUMN in df.columns


def test_no_missing_values_after_preprocessing(synthetic_csv):
    df = load_and_preprocess(data_path=synthetic_csv, verbose=False)
    assert df.isnull().sum().sum() == 0, "No missing values should remain after preprocessing."


def test_no_raw_categorical_columns_after_encoding(synthetic_csv):
    df = load_and_preprocess(data_path=synthetic_csv, verbose=False)
    raw_cats = df.select_dtypes(include=["object"]).columns.tolist()
    assert raw_cats == [], f"Expected no object columns after encoding, got: {raw_cats}"


def test_feature_target_split_correct_shapes(synthetic_csv):
    df = load_and_preprocess(data_path=synthetic_csv, verbose=False)
    X, y = get_feature_target_split(df)
    assert TARGET_COLUMN not in X.columns
    assert len(X) == len(y)
    assert y.name == TARGET_COLUMN


def test_feature_target_split_target_values(synthetic_csv):
    df = load_and_preprocess(data_path=synthetic_csv, verbose=False)
    _, y = get_feature_target_split(df)
    assert (y > 0).all(), "All target values should be positive."


def test_missing_data_file_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_and_preprocess(data_path=Path("/nonexistent/path/dataset.csv"), verbose=False)


def test_outlier_capping_does_not_cap_target(synthetic_csv):
    """The target column should not be clipped."""
    df_raw = pd.read_csv(synthetic_csv)
    df = load_and_preprocess(data_path=synthetic_csv, verbose=False)
    # After encoding, target values should match original
    original_target = df_raw[TARGET_COLUMN].values
    processed_target = df[TARGET_COLUMN].values
    np.testing.assert_array_almost_equal(
        sorted(original_target), sorted(processed_target),
        err_msg="Target column values should not be altered by outlier capping."
    )


def test_real_dataset_if_available():
    """Integration test: runs on the actual dataset if present."""
    real_path = PROJECT_ROOT / "data" / "INGRES_Averaged_Groundwater_Dataset.csv"
    if not real_path.exists():
        pytest.skip("Real dataset not available — skipping integration test.")

    df = load_and_preprocess(data_path=real_path, verbose=False)
    assert df.shape[0] == 742, f"Expected 742 rows, got {df.shape[0]}"
    assert TARGET_COLUMN in df.columns
    assert df.isnull().sum().sum() == 0

    X, y = get_feature_target_split(df)
    assert X.shape[1] > 0
    assert len(y) == 742
