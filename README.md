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

## Project Structure

```text
ingres-groundwater-prediction/
├── .streamlit/
│   └── config.toml                # Warm editorial stone & forest-green theme
├── assets/
│   └── favicon.svg                # Custom SVG droplet favicon
├── data/
│   └── INGRES_Averaged_Groundwater_Dataset.csv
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
│   └── visualization.py           # Generates compressed editorial charts in results/
├── tests/
│   └── test_preprocessing.py      # Pytest suite verifying zero leakage & in-fold clipping
├── app.py                         # Responsive Streamlit web app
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
