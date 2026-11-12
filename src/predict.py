"""
INGRES Groundwater Risk Classification — CLI Prediction Script.

Loads the trained Random Forest pipeline and predicts the CGWB groundwater
extraction risk category (Safe, Semi-Critical, Critical, Over-Exploited)
along with class probabilities from leakage-free inputs.

Usage:
    python -m src.predict
    # or
    python predict.py
"""
import sys
from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
MODEL_PATH = PROJECT_ROOT / "results" / "groundwater_random_forest.pkl"


def load_model():
    if not MODEL_PATH.exists():
        print(f"ERROR: Model file not found at {MODEL_PATH}")
        print("Train the model first by running:  python train.py")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def get_non_negative_float(prompt: str, allow_zero: bool = True) -> float:
    while True:
        try:
            val = float(input(prompt))
            if val < 0 or (not allow_zero and val <= 0):
                bound = "greater than 0" if not allow_zero else "0 or greater"
                print(f"  Value must be {bound}.")
                continue
            return val
        except ValueError:
            print("  Please enter a valid number.")


def get_string(prompt: str) -> str:
    while True:
        value = input(prompt).strip()
        if value:
            return value
        print("  This field cannot be empty.")


def main():
    print("=" * 64)
    print("CGWB GROUNDWATER EXTRACTION RISK CLASSIFICATION SYSTEM")
    print("=" * 64)
    print("\nLoading leakage-free classification pipeline...")
    model = load_model()
    print("Model loaded successfully.\n")

    print("Enter physical, geographical, and sectoral demand parameters.")
    print("Area values are in hectares (ha); extraction volumes are in ham.\n")

    state = get_string("State / UT: ")
    rainfall = get_non_negative_float("Annual Rainfall (mm): ")
    recharge_command = get_non_negative_float("Recharge Worthy Area — Command (ha): ")
    recharge_total = get_non_negative_float("Recharge Worthy Area — Total (ha): ", allow_zero=False)
    hilly_area = get_non_negative_float("Hilly Area (ha): ")
    geo_area = get_non_negative_float("Total Geographical Area (ha): ", allow_zero=False)
    domestic_extract = get_non_negative_float("Domestic Extraction (ham): ")
    industrial_extract = get_non_negative_float("Industrial Extraction (ham): ")
    irrigation_extract = get_non_negative_float("Irrigation Extraction (ham): ")
    domestic_alloc_2025 = get_non_negative_float("Projected Domestic Allocation 2025 (ham): ")

    input_data = pd.DataFrame({
        "STATE": [state],
        "Rainfall_mm": [rainfall],
        "Recharge_Worthy_Area_Command_ha": [recharge_command],
        "Recharge_Worthy_Area_Total_ha": [recharge_total],
        "Hilly_Area_ha": [hilly_area],
        "Total_Geographical_Area_ha": [geo_area],
        "Extraction_Domestic_ham": [domestic_extract],
        "Extraction_Industrial_ham": [industrial_extract],
        "Extraction_Irrigation_ham": [irrigation_extract],
        "Allocation_Domestic_2025_ham": [domestic_alloc_2025],
    })

    predicted_category = model.predict(input_data)[0]

    print("\n" + "=" * 64)
    print("PREDICTION RESULT")
    print("=" * 64)
    print(f"Predicted CGWB Risk Category : {predicted_category}")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_data)[0]
        classes = model.classes_
        print("\nClass Probabilities:")
        for cls_name, prob in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True):
            print(f"  {cls_name:<16}: {prob * 100:5.1f}%")
    print("=" * 64)


if __name__ == "__main__":
    main()
