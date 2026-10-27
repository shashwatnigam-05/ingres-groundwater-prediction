# INGRES Groundwater Availability Prediction

A machine learning system for predicting **Net Groundwater Availability for Future Use** using the INGRES (India Groundwater Resource Estimation System) assessment dataset published by the Central Ground Water Board (CGWB), Government of India.

The system trains multiple regression models, selects the best performer (Random Forest, R² = 0.9533), and provides both a command-line prediction interface and a [Streamlit](https://streamlit.io) web application.

## Features

- End-to-end ML pipeline: preprocessing → model comparison → training → prediction
- Four models evaluated: Linear Regression, Decision Tree, Random Forest, Gradient Boosting
- Robust preprocessing: missing-value imputation, IQR outlier capping (features only), one-hot encoding
- Path-independent design — no hardcoded local paths; dataset location is configurable
- Streamlit web app with state/district/unit selection and automatic parameter retrieval
- Command-line prediction script
- Pytest test suite for the preprocessing module

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| Data processing | pandas · NumPy |
| Machine learning | scikit-learn |
| Visualisation | Matplotlib · Seaborn |
| Web interface | Streamlit |
| Model serialisation | joblib |

## Dataset

**Name:** INGRES Averaged Groundwater Dataset  
**Source:** Central Ground Water Board (CGWB), Ministry of Jal Shakti, Government of India  
**Publisher:** [data.gov.in](https://data.gov.in) — India's Open Government Data Platform  
**License:** National Data Sharing and Accessibility Policy (NDSAP) — open for use, sharing, and redistribution with attribution  
**Records:** 742 rows (state/district/assessment-unit summaries across India)  
**Original columns:** 20 · **Columns used for modelling:** 17  
**Target variable:** `Net_GW_Availability_Future_Use_ham`

> **Attribution:** Dataset sourced from the Central Ground Water Board (CGWB), Government of India, via data.gov.in under the National Data Sharing and Accessibility Policy (NDSAP).

### Obtaining the Dataset

The CSV is not redistributed with this repository. Download it from data.gov.in and place it at:

```
data/INGRES_Averaged_Groundwater_Dataset.csv
```

Or set the `INGRES_DATA_PATH` environment variable to point to your copy.

## Project Structure

```
ingres-groundwater-prediction/
├── app.py                  # Streamlit web application
├── train.py                # Convenience training entrypoint
├── predict.py              # Convenience prediction entrypoint
├── requirements.txt
├── data/
│   └── INGRES_Averaged_Groundwater_Dataset.csv   # (download separately)
├── results/
│   ├── model_results.csv           # Model comparison metrics
│   ├── groundwater_random_forest.pkl  # Saved model (regenerate with train.py)
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   └── model_comparison.png
├── src/
│   ├── preprocessing.py    # Data loading and preprocessing module
│   ├── model.py            # Model training and evaluation
│   ├── predict.py          # CLI prediction logic
│   └── visualization.py   # Plot generation
├── screenshots/
└── tests/
    └── test_preprocessing.py   # Pytest tests (synthetic + real data)
```

## Setup

### Prerequisites
- Python 3.11+
- The INGRES dataset CSV in `data/`

### Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd ingres-groundwater-prediction

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place the dataset
# Download from data.gov.in and save as:
# data/INGRES_Averaged_Groundwater_Dataset.csv
```

## Usage

### Train the models

```bash
python train.py
# Optional: specify paths
python train.py --data-path /path/to/dataset.csv --output-dir results/
```

Trains all four models, prints a comparison table, and saves:
- `results/model_results.csv` — metrics for all models
- `results/groundwater_random_forest.pkl` — the trained Random Forest pipeline

### Run the Streamlit web app

```bash
python -m streamlit run app.py
```

Opens at [http://localhost:8501](http://localhost:8501). Select a state, district, and assessment unit — the app retrieves the matching parameters and displays a prediction.

### Command-line prediction

```bash
python predict.py
```

Prompts for all input parameters interactively and displays the predicted net groundwater availability.

### Environment Variables

| Variable | Description |
|----------|-------------|
| `INGRES_DATA_PATH` | Override default CSV location (`data/INGRES_Averaged_Groundwater_Dataset.csv`) |

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

The preprocessing tests use a synthetic in-memory dataset and run without the real CSV. An integration test (`test_real_dataset_if_available`) automatically skips if the CSV is not present.

## Model Results

Results on a held-out 20% test split (random_state=42):

| Model | MAE (ham) | RMSE (ham) | R² |
|-------|-----------|------------|----|
| Linear Regression | 7,393.1 | 11,657.3 | 0.8348 |
| Decision Tree | 4,966.6 | 9,150.9 | 0.8982 |
| **Random Forest** | **2,925.9** | **6,197.2** | **0.9533** |
| Gradient Boosting | 3,349.9 | 6,210.6 | 0.9531 |

> Metrics are from the saved `results/model_results.csv`. To independently reproduce them, delete the `.pkl` file and run `python train.py`.

### Top Predictors (Random Forest Feature Importance)

1. Annual Groundwater Recharge
2. Stage of Groundwater Extraction
3. Annual Extractable Groundwater Resource
4. Total Groundwater Extraction

## Security Note — Pickle Files

The saved model (`results/groundwater_random_forest.pkl`) is a joblib-serialised scikit-learn Pipeline. **Only load `.pkl` files you generated yourself.** Untrusted pickle files can execute arbitrary code on load. To regenerate the model from scratch:

```bash
rm results/groundwater_random_forest.pkl
python train.py
```

## Future Scope

- Integration with real-time groundwater monitoring sensors
- Time-series groundwater trend modelling
- GIS-based geographic visualisation of predictions
- Automated groundwater risk classification
- Cloud deployment with periodic model retraining

## Acknowledgements

- **Dataset:** Central Ground Water Board (CGWB), Ministry of Jal Shakti, Government of India — published via [data.gov.in](https://data.gov.in) under NDSAP
- **Libraries:** scikit-learn, pandas, NumPy, Streamlit, Matplotlib, Seaborn, joblib
