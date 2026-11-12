"""
Tests for the INGRES groundwater risk classification preprocessing and pipeline modules.

Verifies:
  1. Target derivation (Risk_Category from Stage_of_Ground_Water_Extraction_pct)
  2. Removal of algebraically leaky columns and row identifiers
  3. In-fold IQRClipper behavior (no test-set leakage into training bounds)
  4. Real dataset integrity if present
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    COLUMNS_TO_REMOVE,
    FEATURE_COLUMNS,
    IDENTIFIER_COLUMNS,
    IQRClipper,
    LEAKY_COLUMNS,
    PROJECT_ROOT,
    RISK_CATEGORIES,
    TARGET_COLUMN,
    get_feature_target_split,
    load_and_preprocess,
    stage_to_risk_category,
)

SYNTHETIC_CSV = """STATE,DISTRICT,ASSESSMENT_UNIT,Rainfall_mm,Recharge_Worthy_Area_Command_ha,Recharge_Worthy_Area_Total_ha,Hilly_Area_ha,Total_Geographical_Area_ha,Annual_Ground_Water_Recharge_ham,Environmental_Flows_ham,Annual_Extractable_Ground_Water_Resource_ham,Extraction_Domestic_ham,Extraction_Industrial_ham,Extraction_Irrigation_ham,Total_Ground_Water_Extraction_ham,Stage_of_Ground_Water_Extraction_pct,Allocation_Domestic_2025_ham,Net_GW_Availability_Future_Use_ham,Major_Quality_Parameters,Other_Quality_Parameters
StateA,DistrictA,District Summary,1200.0,0.0,50000.0,100000.0,200000.0,5000.0,500.0,4500.0,200.0,50.0,100.0,350.0,45.0,250.0,3900.0,,
StateA,DistrictB,District Summary,900.0,0.0,60000.0,120000.0,250000.0,6000.0,600.0,5400.0,300.0,60.0,3500.0,3860.0,78.5,320.0,1520.0,,
StateB,DistrictC,District Summary,650.0,1000.0,40000.0,80000.0,180000.0,4000.0,400.0,3600.0,150.0,30.0,3200.0,3380.0,94.2,200.0,170.0,,
StateB,DistrictD,District Summary,450.0,500.0,70000.0,150000.0,300000.0,8000.0,800.0,7200.0,400.0,100.0,8200.0,8700.0,125.0,450.0,0.0,,
StateA,DistrictE,District Summary,1300.0,500.0,55000.0,110000.0,210000.0,5500.0,550.0,4950.0,250.0,55.0,120.0,425.0,8.6,275.0,4200.0,,
"""


@pytest.fixture
def synthetic_csv(tmp_path):
    csv_file = tmp_path / "test_dataset.csv"
    csv_file.write_text(SYNTHETIC_CSV)
    return csv_file


def test_stage_to_risk_category_boundaries():
    stages = pd.Series([0.0, 70.0, 70.1, 90.0, 90.1, 100.0, 100.1, 240.0])
    cats = stage_to_risk_category(stages).tolist()
    assert cats == [
        "Safe",
        "Safe",
        "Semi-Critical",
        "Semi-Critical",
        "Critical",
        "Critical",
        "Over-Exploited",
        "Over-Exploited",
    ]


def test_load_and_preprocess_returns_dataframe(synthetic_csv):
    df = load_and_preprocess(data_path=synthetic_csv, verbose=False)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 5
    assert TARGET_COLUMN in df.columns


def test_leaky_and_identifier_columns_are_dropped(synthetic_csv):
    df = load_and_preprocess(data_path=synthetic_csv, verbose=False)
    for col in COLUMNS_TO_REMOVE + IDENTIFIER_COLUMNS + LEAKY_COLUMNS:
        assert col not in df.columns, f"Leaky or identifier column '{col}' must be removed."


def test_feature_target_split_exact_columns(synthetic_csv):
    df = load_and_preprocess(data_path=synthetic_csv, verbose=False)
    X, y = get_feature_target_split(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert TARGET_COLUMN not in X.columns
    assert set(y.unique()).issubset(set(RISK_CATEGORIES))


def test_no_missing_values_after_preprocessing(synthetic_csv):
    df = load_and_preprocess(data_path=synthetic_csv, verbose=False)
    assert df.isnull().sum().sum() == 0


def test_iqr_clipper_fits_only_on_training_data():
    X_train = np.array([[10.0], [12.0], [14.0], [16.0], [18.0]])
    X_test = np.array([[-500.0], [15.0], [1000.0]])
    clipper = IQRClipper(factor=1.5).fit(X_train)
    transformed = clipper.transform(X_test)
    assert transformed[0, 0] == clipper.lower_[0]
    assert transformed[1, 0] == 15.0
    assert transformed[2, 0] == clipper.upper_[0]


def test_missing_data_file_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_and_preprocess(data_path=Path("/nonexistent/path/dataset.csv"), verbose=False)


def test_real_dataset_if_available():
    real_path = PROJECT_ROOT / "data" / "INGRES_Averaged_Groundwater_Dataset.csv"
    if not real_path.exists():
        pytest.skip("Real dataset not available — skipping integration test.")

    df = load_and_preprocess(data_path=real_path, verbose=False)
    assert df.shape[0] == 742
    X, y = get_feature_target_split(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(y) == 742
    assert set(y.unique()) == set(RISK_CATEGORIES)


def test_india_map_colors_and_no_data_handling(synthetic_csv):
    from src.india_map import (
        RISK_COLORS,
        attach_district_coordinates,
        build_india_risk_map,
        load_india_geojson,
    )
    from src.preprocessing import load_raw_dataset

    assert RISK_COLORS["Safe"] == "#2563EB"          # Blue
    assert RISK_COLORS["Semi-Critical"] == "#EAB308" # Yellow
    assert RISK_COLORS["Critical"] == "#F97316"      # Orange
    assert RISK_COLORS["Over-Exploited"] == "#DC2626" # Red
    assert RISK_COLORS["No Data"] == "#E5E7EB"       # Grey

    geojson = load_india_geojson()
    df_real = load_raw_dataset()
    df_coords = attach_district_coordinates(df_real, geojson)

    # Verify Lucknow in UP resolves to its true geographic coordinates (~26.86° N, 80.85° E)
    lucknow = df_coords[(df_coords["STATE"] == "Uttar Pradesh") & (df_coords["DISTRICT"] == "Lucknow")].iloc[0]
    assert lucknow["GEO_ID"] == "Uttar Pradesh::Lucknow"
    assert 26.5 <= lucknow["LAT"] <= 27.2
    assert 80.5 <= lucknow["LON"] <= 81.2

    # Verify map renders unrecorded districts as "No Dataset Info (Grey/White)"
    df_sub = load_raw_dataset(data_path=synthetic_csv)
    fig = build_india_risk_map(df_sub, geojson, selected_district="DistrictD")
    trace_names = [t.name for t in fig.data]
    assert "No Dataset Info (Grey/White)" in trace_names


def test_chatbot_district_profile_and_what_if():
    import joblib
    from src.chatbot import answer_groundwater_query
    from src.india_map import attach_district_coordinates, load_india_geojson
    from src.preprocessing import PROJECT_ROOT, load_raw_dataset

    model_path = PROJECT_ROOT / "results" / "groundwater_random_forest.pkl"
    if not model_path.exists():
        pytest.skip("Trained model not present.")

    model = joblib.load(model_path)
    df = attach_district_coordinates(load_raw_dataset(), load_india_geojson())

    # 1. Single district query
    r1 = answer_groundwater_query("How is groundwater in Lucknow?", df, model)
    assert r1.focus_district == "Lucknow"
    assert r1.focus_state == "Uttar Pradesh"
    assert "Semi-Critical" in r1.text
    assert r1.table is not None

    # 2. What-If simulation query
    r2 = answer_groundwater_query("What if irrigation in Lucknow decreases by 30%?", df, model)
    assert r2.focus_district == "Lucknow"
    assert "Live ML Policy Simulation" in r2.text
    assert r2.table is not None

    # 3. Multi-district comparison
    r3 = answer_groundwater_query("Compare Lucknow and Jaipur", df, model)
    assert "Lucknow" in r3.text and "Jaipur" in r3.text
    assert r3.table is not None
