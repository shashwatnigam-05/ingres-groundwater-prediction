# INGRES Groundwater Extraction Risk Classifier

A leakage-free machine learning system that classifies **742 Indian districts** into official Central Ground Water Board (**CGWB**) extraction sustainability tiers using the **INGRES** (India Groundwater Resource Estimation System) dataset:

- **Safe** ($\le 70\%$ stage of extraction) — 548 districts
- **Semi-Critical** ($70\% - 90\%$) — 72 districts
- **Critical** ($90\% - 100\%$) — 23 districts
- **Over-Exploited** ($> 100\%$) — 99 districts

---

## Why We Audited & Refactored the Original Problem (Target Leakage Case Study)

In the raw CGWB INGRES summary dataset, `Net_GW_Availability_Future_Use_ham` is determined by an accounting identity:

$$\text{Net Availability} = \max\left(0,\; \text{Annual Extractable Resource} - \text{Industrial} - \text{Irrigation} - \text{Domestic Allocation}_{2025}\right)$$

This identity holds within $1\%$ across **452 of 742 districts (61%)**. Training a regression model on all 17 columns produced an inflated **$R^2 = 0.953$** because tree ensembles simply approximated the subtraction. When those accounting columns were removed, regression $R^2$ dropped to **0.693** on random splits and **0.163** on unseen states (`GroupKFold` by `STATE`).

| Formulation | Predictors Passed to Model | 5-Fold Random CV | 5-Fold Unseen-State `GroupKFold` |
|---|---|---|---|
| **Original Regression (Leaky)** | All 17 columns (including Extractable Resource & Stage) | $R^2 = 0.946$ | $R^2 = 0.914$ |
| **Honest Regression (Physical + Demand)** | Rainfall, Land Areas, Sectoral Extraction, State | $R^2 = 0.673$ | $R^2 = 0.163$ |
| **Honest Regression (Physical Only)** | Rainfall, Land Areas, State | $R^2 = 0.693$ | $R^2 = 0.155$ |

### The Leakage-Free Classification Architecture
To build a genuinely useful policy tool without target leakage:
1. **Target (`Risk_Category`):** Official CGWB 4-tier classification derived from `Stage_of_Ground_Water_Extraction_pct`.
2. **Kept Predictors (10 features):**
   - *Physical & Geographical:* `STATE`, `Rainfall_mm`, `Recharge_Worthy_Area_Command_ha`, `Recharge_Worthy_Area_Total_ha`, `Hilly_Area_ha`, `Total_Geographical_Area_ha`
   - *Sectoral Demand:* `Extraction_Domestic_ham`, `Extraction_Industrial_ham`, `Extraction_Irrigation_ham`, `Allocation_Domestic_2025_ham`
3. **Excluded Columns:**
   - *Algebraically Leaky:* `Annual_Ground_Water_Recharge_ham`, `Environmental_Flows_ham`, `Annual_Extractable_Ground_Water_Resource_ham`, `Total_Ground_Water_Extraction_ham`, `Stage_of_Ground_Water_Extraction_pct`, `Net_GW_Availability_Future_Use_ham`
   - *Identifiers / Constant / Empty:* `DISTRICT` (740 unique names in 742 rows), `ASSESSMENT_UNIT` (constant `"District Summary"`), `Major_Quality_Parameters`, `Other_Quality_Parameters`
4. **In-Fold Preprocessing (`IQRClipper` + `ColumnTransformer`):** Missing-value imputation, $1.5 \times \text{IQR}$ outlier clipping, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` are all fit strictly inside each training fold.

---

## Key System Capabilities

1. **Leakage-Free Multi-Class ML Pipeline (`src/model.py`, `src/preprocessing.py`):**
   - Benchmarks **Random Forest** (`85.23%` test accuracy, `0.840` weighted F1, `81.80%` 5-fold CV accuracy), **Extra Trees**, **Gradient Boosting**, and **Logistic Regression** with fold-safe `IQRClipper` outlier clipping and `GroupKFold` unseen-state spatial evaluation (`76.30%`).
2. **Interactive 726-District India Political & Boundary Map (`src/india_map.py`):**
   - Renders official district polygon boundaries over OpenStreetMap / Carto political tiles where only active/selected dataset regions are colored (`Safe` = Blue, `Semi-Critical` = Yellow, `Critical` = Orange, `Over-Exploited` = Red, `No Data` = Grey). Clicking any region opens an interactive modal pop-up (`@st.dialog`).
3. **Per-District Explainable AI (XAI) & Counterfactual "Path-to-Safe" Optimizer (`src/explainability.py`):**
   - Computes local marginal feature attributions (in percentage points vs. the national Safe-district benchmark) explaining *why* a district is classified into its risk tier.
   - Automatically searches over 3 actionable policy pathways (Precision Irrigation Reform, Multi-Sector Draft Cap, and Managed Aquifer Recharge +25% Expansion) to find the minimum intervention needed to transition stressed districts to `Safe`, with 1-click downloadable Executive Policy Briefs (`.md`).
4. **Dynamic Dataset Engine & Live Satellite Rainfall Sync (`src/dynamic_data.py`):**
   - **Live Open-Meteo Satellite Precipitation API Sync:** Queries actual annual and monsoon (Jun–Sep) precipitation (`mm`) at each district's exact coordinates (`LAT`, `LON`), scales aquifer recharge, and re-evaluates the Random Forest classifier in real time.
   - **Custom CGWB / INGRES CSV & Excel Uploader:** Automatically harmonizes raw column headers from `ingres.iith.ac.in` or `data.gov.in`, runs batch ML classification, attaches GeoJSON coordinates, and updates the entire portal dynamically.
5. **Grounded AI Groundwater & Policy Assistant (`src/chatbot.py`):**
   - Hybrid deterministic retrieval + live Random Forest `predict_proba` simulation + LLM synthesis with automatic map focus synchronization.

---

## Project Structure

```text
ingres-groundwater-prediction/
├── .github/workflows/
│   └── ci.yml                     # Automated GitHub Actions Pytest CI workflow
├── .streamlit/
│   └── config.toml                # Warm editorial stone & forest-green theme
├── assets/
│   └── favicon.svg                # Custom SVG droplet favicon
├── data/
│   ├── INGRES_Averaged_Groundwater_Dataset.csv
│   └── india_districts.geojson    # 726-district India GIS polygon boundaries
├── results/
│   ├── model_results.csv          # Hold-out, 5-Fold Stratified CV & Unseen-State GroupCV metrics
│   ├── feature_importance.csv     # Aggregated Random Forest feature importances
│   ├── model_comparison.png       # Classifier performance chart
│   ├── actual_vs_predicted.png    # Held-out test confusion matrix
│   └── feature_importance.png     # Top physical & demand drivers plot
├── src/
│   ├── preprocessing.py           # Target derivation, leakage removal & IQRClipper transformer
│   ├── model.py                   # Pipeline builder, multi-model CV & training entrypoint
│   ├── predict.py                 # Interactive CLI risk classifier with probability output
│   ├── india_map.py               # Plotly MapLibre district boundary map & coordinate resolver
│   ├── dynamic_data.py            # Open-Meteo satellite rainfall sync & CSV/Excel schema harmonizer
│   ├── explainability.py          # Local Explainable AI (XAI) & counterfactual Path-to-Safe optimizer
│   ├── chatbot.py                 # Grounded NL-to-ML policy assistant & What-If simulator
│   └── visualization.py           # Generates compressed editorial charts in results/
├── tests/
│   └── test_preprocessing.py      # Pytest suite verifying preprocessing, map, XAI, dynamic sync & chatbot
├── app.py                         # Multi-page Streamlit web portal
├── train.py                       # CLI wrapper for src.model
└── predict.py                     # CLI wrapper for src.predict
```

---

## Quickstart

### 1. Create a virtual environment & install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
```

### 2. Train models & regenerate evaluation plots
```bash
python train.py
python -m src.visualization
```

### 3. Run the test suite
```bash
pytest tests/ -v
```

### 4. Launch the Streamlit application
```bash
streamlit run app.py
```

---

## Data Attribution
- **Source:** Central Ground Water Board ([CGWB](https://cgwb.gov.in)), Ministry of Jal Shakti, Government of India — [INGRES Portal](https://ingres.iith.ac.in) via [data.gov.in](https://www.data.gov.in) under the National Data Sharing and Accessibility Policy (NDSAP).
