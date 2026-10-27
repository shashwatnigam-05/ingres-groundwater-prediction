"""
INGRES Groundwater Prediction — CLI Prediction Script.

Loads the trained Random Forest model and predicts net groundwater availability
based on user input from the command line.

Usage:
    python -m src.predict
    # or
    python predict.py

The model file must exist at results/groundwater_random_forest.pkl.
If it does not exist, run: python train.py

SECURITY NOTE:
    The .pkl model file is a joblib-serialised scikit-learn Pipeline.
    Only load model files from this project. Pickle files from untrusted
    sources can execute arbitrary code on load.
"""
import sys
from pathlib import Path
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
MODEL_PATH = PROJECT_ROOT / "results" / "groundwater_random_forest.pkl"


def load_model():
    if not MODEL_PATH.exists():
        print(f"ERROR: Model file not found at {MODEL_PATH}")
        print("Train the model first by running:  python train.py")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def get_float(prompt: str) -> float:
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("  Please enter a valid number.")


def get_string(prompt: str) -> str:
    while True:
        value = input(prompt).strip()
        if value:
            return value
        print("  This field cannot be empty.")


def main():
    print("=" * 60)
    print("GROUNDWATER AVAILABILITY PREDICTION SYSTEM")
    print("=" * 60)
    print("\nLoading model...")
    model = load_model()
    print("Model loaded successfully.\n")

    print("Enter groundwater parameters. All area values are in hectares (ha).")
    print("All groundwater volume values are in ham (hectare-metres).\n")

    rainfall             = get_float("Rainfall (mm): ")
    recharge_command     = get_float("Recharge Worthy Area Command (ha): ")
    recharge_total       = get_float("Recharge Worthy Area Total (ha): ")
    hilly_area           = get_float("Hilly Area (ha): ")
    geo_area             = get_float("Total Geographical Area (ha): ")
    gw_recharge          = get_float("Annual Groundwater Recharge (ham): ")
    env_flows            = get_float("Environmental Flows (ham): ")
    extractable          = get_float("Annual Extractable Groundwater Resource (ham): ")
    domestic_extract     = get_float("Domestic Extraction (ham): ")
    industrial_extract   = get_float("Industrial Extraction (ham): ")
    irrigation_extract   = get_float("Irrigation Extraction (ham): ")
    total_extract        = get_float("Total Groundwater Extraction (ham): ")
    stage_extraction     = get_float("Stage of Groundwater Extraction (%): ")
    domestic_alloc_2025  = get_float("Domestic Allocation 2025 (ham): ")

    print()
    state           = get_string("State: ")
    district        = get_string("District: ")
    assessment_unit = get_string("Assessment Unit: ")

    input_data = pd.DataFrame({
        "Rainfall_mm":                                [rainfall],
        "Recharge_Worthy_Area_Command_ha":             [recharge_command],
        "Recharge_Worthy_Area_Total_ha":               [recharge_total],
        "Hilly_Area_ha":                               [hilly_area],
        "Total_Geographical_Area_ha":                  [geo_area],
        "Annual_Ground_Water_Recharge_ham":             [gw_recharge],
        "Environmental_Flows_ham":                     [env_flows],
        "Annual_Extractable_Ground_Water_Resource_ham": [extractable],
        "Extraction_Domestic_ham":                     [domestic_extract],
        "Extraction_Industrial_ham":                   [industrial_extract],
        "Extraction_Irrigation_ham":                   [irrigation_extract],
        "Total_Ground_Water_Extraction_ham":            [total_extract],
        "Stage_of_Ground_Water_Extraction_pct":        [stage_extraction],
        "Allocation_Domestic_2025_ham":                [domestic_alloc_2025],
        "STATE":           [state],
        "DISTRICT":        [district],
        "ASSESSMENT_UNIT": [assessment_unit],
    })

    prediction = model.predict(input_data)[0]

    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)
    print(f"Predicted Net Groundwater Availability: {prediction:,.2f} ham")
    print(f"Equivalent water volume:                {prediction * 10_000:,.0f} m³")
    print("=" * 60)


if __name__ == "__main__":
    main()
