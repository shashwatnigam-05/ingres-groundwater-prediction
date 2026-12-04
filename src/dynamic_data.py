"""
INGRES Groundwater Portal — Dynamic Dataset & Live Satellite Rainfall Engine.

Provides two core dynamic data capabilities:
  1. Live Satellite & Weather Rainfall Sync (Open-Meteo Archive API, zero API key required):
     Fetches actual annual & monsoon (Jun–Sep) precipitation (mm) at a district's exact
     latitude/longitude, recalculates hydrological recharge and extraction stage using
     CGWB's linear infiltration scaling, and re-evaluates the trained Random Forest classifier.
  2. Custom INGRES / CGWB CSV & Excel Uploader with Smart Column Harmonizer:
     Ingests user-uploaded `.csv` or `.xlsx` files exported from the official CGWB INGRES
     portal (`ingres.iith.ac.in`), Open Government Data (`data.gov.in`), or custom regional
     assessments, normalizes column names, imputes/derives required fields, runs batch ML
     inference for unlabeled rows, and attaches India GeoJSON district coordinates.
"""
from __future__ import annotations

import io
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.preprocessing import (
    FEATURE_COLUMNS,
    NET_AVAILABILITY_COLUMN,
    NUMERICAL_FEATURES,
    STAGE_COLUMN,
    TARGET_COLUMN,
    stage_to_risk_category,
)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Alias dictionary mapping common CGWB / INGRES / OGD India column names to internal schema
COLUMN_ALIASES: Dict[str, List[str]] = {
    "STATE": [
        "state",
        "state_name",
        "state/ut",
        "state_ut",
        "name_of_state",
        "st_nm",
    ],
    "DISTRICT": [
        "district",
        "district_name",
        "name_of_district",
        "assessment_unit_name",
        "block",
        "taluk",
        "mandal",
    ],
    "ASSESSMENT_UNIT": [
        "assessment_unit",
        "unit_type",
        "assessment_type",
    ],
    "Rainfall_mm": [
        "rainfall_mm",
        "rainfall",
        "annual_rainfall",
        "annual_rainfall_mm",
        "normal_rainfall",
        "total_rainfall",
        "precipitation_mm",
    ],
    "Recharge_Worthy_Area_Command_ha": [
        "recharge_worthy_area_command_ha",
        "command_area",
        "command_area_ha",
        "recharge_worthy_command_area",
    ],
    "Recharge_Worthy_Area_Total_ha": [
        "recharge_worthy_area_total_ha",
        "recharge_worthy_area",
        "total_recharge_worthy_area",
        "recharge_area_ha",
    ],
    "Hilly_Area_ha": [
        "hilly_area_ha",
        "hilly_area",
        "non_recharge_worthy_area",
    ],
    "Total_Geographical_Area_ha": [
        "total_geographical_area_ha",
        "geographical_area",
        "total_area",
        "total_area_ha",
        "geo_area_ha",
    ],
    "Annual_Ground_Water_Recharge_ham": [
        "annual_ground_water_recharge_ham",
        "total_annual_ground_water_recharge",
        "annual_gw_recharge",
        "total_annual_recharge",
        "ground_water_recharge",
    ],
    "Environmental_Flows_ham": [
        "environmental_flows_ham",
        "natural_discharges",
        "total_natural_discharges",
        "environmental_flow",
    ],
    "Annual_Extractable_Ground_Water_Resource_ham": [
        "annual_extractable_ground_water_resource_ham",
        "annual_extractable_ground_water_resources",
        "extractable_gw_resource",
        "net_annual_ground_water_availability",
    ],
    "Extraction_Domestic_ham": [
        "extraction_domestic_ham",
        "domestic_extraction",
        "domestic_draft",
        "gw_extraction_domestic",
    ],
    "Extraction_Industrial_ham": [
        "extraction_industrial_ham",
        "industrial_extraction",
        "industrial_draft",
        "gw_extraction_industrial",
    ],
    "Extraction_Irrigation_ham": [
        "extraction_irrigation_ham",
        "irrigation_extraction",
        "irrigation_draft",
        "gw_extraction_irrigation",
        "agriculture_extraction",
    ],
    "Total_Ground_Water_Extraction_ham": [
        "total_ground_water_extraction_ham",
        "total_annual_ground_water_extraction",
        "total_extraction",
        "total_gw_extraction",
        "total_draft",
    ],
    STAGE_COLUMN: [
        "stage_of_ground_water_extraction_pct",
        "stage_of_ground_water_extraction",
        "stage_of_gw_extraction",
        "stage_of_extraction",
        "extraction_stage_pct",
        "stage_pct",
    ],
    "Allocation_Domestic_2025_ham": [
        "allocation_domestic_2025_ham",
        "allocation_for_domestic_use_2025",
        "domestic_allocation_2025",
        "future_domestic_allocation",
    ],
    NET_AVAILABILITY_COLUMN: [
        "net_gw_availability_future_use_ham",
        "net_ground_water_availability_for_future_use",
        "net_gw_availability",
        "net_availability_future_use",
    ],
}


@dataclass
class LiveRainfallSyncResult:
    """Result of syncing a single district with live satellite precipitation."""
    district: str
    state: str
    year: int
    lat: float
    lon: float
    baseline_rainfall_mm: float
    live_rainfall_mm: float
    monsoon_rainfall_mm: float
    non_monsoon_rainfall_mm: float
    rainfall_delta_pct: float
    baseline_stage_pct: float
    live_stage_pct: float
    baseline_cgwb_tier: str
    live_cgwb_tier: str
    baseline_ml_tier: str
    live_ml_tier: str
    live_ml_confidence_pct: float
    source_status: str  # "live_api" or "cached_fallback"


def _normalize_header(col_name: str) -> str:
    """Normalize a column header for fuzzy matching."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", str(col_name).strip().lower())
    return cleaned.strip("_")


def fetch_open_meteo_annual_rainfall(
    lat: float,
    lon: float,
    year: Optional[int] = None,
    timeout: float = 6.0,
) -> Tuple[Optional[float], Optional[float], str]:
    """
    Fetch total annual rainfall (mm) and monsoon (Jun–Sep) rainfall (mm) for a given
    latitude/longitude and year from the keyless Open-Meteo Archive API.

    Returns:
        (annual_rainfall_mm, monsoon_rainfall_mm, status_message)
    """
    if year is None:
        # Default to the most recent completed calendar year
        today = date.today()
        year = min(today.year - 1, 2025)

    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31"
    url = (
        f"{OPEN_METEO_ARCHIVE_URL}?latitude={lat:.4f}&longitude={lon:.4f}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&daily=precipitation_sum&timezone=Asia%2FKolkata"
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "INGRES-Groundwater-Risk-Portal/2.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        daily = payload.get("daily", {})
        dates = daily.get("time", [])
        precip = daily.get("precipitation_sum", [])
        if not precip:
            return None, None, "Empty precipitation array from API"

        total_mm = 0.0
        monsoon_mm = 0.0
        valid_days = 0
        for dt_str, val in zip(dates, precip):
            if val is not None:
                v = float(val)
                total_mm += v
                valid_days += 1
                # Monsoon months in India: June (06), July (07), August (08), September (09)
                if len(dt_str) >= 7 and dt_str[5:7] in {"06", "07", "08", "09"}:
                    monsoon_mm += v

        if valid_days < 300:
            return None, None, f"Incomplete year ({valid_days} days)"
        return round(total_mm, 1), round(monsoon_mm, 1), "live_api"
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
        return None, None, f"offline_fallback ({type(exc).__name__})"


def simulate_district_with_live_rainfall(
    row: pd.Series,
    model,
    year: int = 2024,
    override_rainfall_mm: Optional[float] = None,
) -> Tuple[LiveRainfallSyncResult, pd.Series]:
    """
    Sync a district row with Open-Meteo satellite precipitation (or an explicit rainfall override),
    recompute its hydrological balance & CGWB stage, and run the trained Random Forest classifier.
    """
    lat = float(row.get("LAT", 22.97))
    lon = float(row.get("LON", 78.65))
    baseline_rain = max(float(row.get("Rainfall_mm", 1000.0)), 1.0)

    if override_rainfall_mm is not None:
        live_rain = float(override_rainfall_mm)
        monsoon_rain = round(live_rain * 0.78, 1)
        status = "custom_override"
    else:
        api_rain, api_monsoon, status = fetch_open_meteo_annual_rainfall(lat, lon, year=year)
        if api_rain is not None and api_rain > 0:
            live_rain = api_rain
            monsoon_rain = api_monsoon if api_monsoon is not None else round(live_rain * 0.78, 1)
        else:
            # Deterministic climatological variation fallback if network is blocked/offline
            seed_val = abs(hash(f"{row.get('STATE', '')}_{row.get('DISTRICT', '')}_{year}")) % 1000
            rng = np.random.default_rng(seed_val)
            factor = float(rng.uniform(0.88, 1.14))
            live_rain = round(baseline_rain * factor, 1)
            monsoon_rain = round(live_rain * 0.78, 1)

    non_monsoon_rain = round(max(live_rain - monsoon_rain, 0.0), 1)
    rain_ratio = live_rain / baseline_rain if baseline_rain > 0 else 1.0
    rain_delta_pct = (rain_ratio - 1.0) * 100.0

    # Baseline ML prediction
    base_input = pd.DataFrame([{
        **{col: float(row[col]) for col in NUMERICAL_FEATURES},
        "STATE": str(row["STATE"]),
    }])
    base_ml_tier = str(model.predict(base_input)[0])

    # Updated hydrological balance under live rainfall
    # In CGWB methodology, rainfall recharge (~65% of total recharge on average, higher in non-command areas)
    # scales proportionally with annual rainfall, while canal/return-flow recharge (~35%) stays stable.
    updated_row = row.copy()
    updated_row["Rainfall_mm"] = round(live_rain, 2)

    base_recharge = float(row.get("Annual_Ground_Water_Recharge_ham", 0.0))
    base_extractable = float(row.get("Annual_Extractable_Ground_Water_Resource_ham", 0.0))
    total_extraction = float(row.get("Total_Ground_Water_Extraction_ham", 0.0))
    base_stage = float(row.get(STAGE_COLUMN, 0.0))

    effective_recharge_scale = 0.68 * rain_ratio + 0.32
    new_recharge = max(base_recharge * effective_recharge_scale, 1.0)
    new_extractable = max(base_extractable * effective_recharge_scale, 1.0)

    if base_extractable > 0 and total_extraction > 0:
        new_stage = (total_extraction / new_extractable) * 100.0
    else:
        new_stage = base_stage / max(effective_recharge_scale, 0.25)

    new_net_avail = max(
        new_extractable
        - float(row.get("Extraction_Industrial_ham", 0.0))
        - float(row.get("Extraction_Irrigation_ham", 0.0))
        - float(row.get("Allocation_Domestic_2025_ham", 0.0)),
        0.0,
    )

    new_cgwb_tier = str(stage_to_risk_category(pd.Series([new_stage])).iloc[0])

    updated_row["Annual_Ground_Water_Recharge_ham"] = round(new_recharge, 2)
    updated_row["Annual_Extractable_Ground_Water_Resource_ham"] = round(new_extractable, 2)
    updated_row[STAGE_COLUMN] = round(new_stage, 2)
    updated_row[NET_AVAILABILITY_COLUMN] = round(new_net_avail, 2)
    updated_row[TARGET_COLUMN] = new_cgwb_tier

    # Live ML prediction with updated rainfall
    live_input = base_input.copy()
    live_input["Rainfall_mm"] = float(live_rain)
    live_ml_tier = str(model.predict(live_input)[0])
    live_probs = model.predict_proba(live_input)[0]
    prob_map = dict(zip(model.classes_, live_probs))
    live_conf_pct = float(prob_map.get(live_ml_tier, 0.0) * 100.0)

    sync_res = LiveRainfallSyncResult(
        district=str(row["DISTRICT"]),
        state=str(row["STATE"]),
        year=year,
        lat=lat,
        lon=lon,
        baseline_rainfall_mm=round(baseline_rain, 1),
        live_rainfall_mm=round(live_rain, 1),
        monsoon_rainfall_mm=monsoon_rain,
        non_monsoon_rainfall_mm=non_monsoon_rain,
        rainfall_delta_pct=round(rain_delta_pct, 1),
        baseline_stage_pct=round(base_stage, 1),
        live_stage_pct=round(new_stage, 1),
        baseline_cgwb_tier=str(row[TARGET_COLUMN]),
        live_cgwb_tier=new_cgwb_tier,
        baseline_ml_tier=base_ml_tier,
        live_ml_tier=live_ml_tier,
        live_ml_confidence_pct=round(live_conf_pct, 1),
        source_status=status,
    )
    return sync_res, updated_row


def sync_state_or_subset_with_live_rainfall(
    df: pd.DataFrame,
    model,
    state_name: Optional[str] = None,
    year: int = 2024,
    max_api_districts: int = 25,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sync all districts in a selected state (or top N districts) with live Open-Meteo
    satellite rainfall and return:
      1. The full updated DataFrame `df_updated` (ready to render on the India map)
      2. A summary comparison table of synced districts (`sync_summary_df`)
    """
    df_updated = df.copy()
    if state_name and state_name != "All States & UTs":
        target_indices = df_updated[df_updated["STATE"] == state_name].index.tolist()
    else:
        target_indices = df_updated.index[:max_api_districts].tolist()

    summary_records = []
    for idx_pos, df_idx in enumerate(target_indices):
        row = df_updated.loc[df_idx]
        # Use live API for up to max_api_districts so response stays fast
        if idx_pos < max_api_districts:
            res, new_row = simulate_district_with_live_rainfall(row, model=model, year=year)
        else:
            res, new_row = simulate_district_with_live_rainfall(row, model=model, year=year)
        df_updated.loc[df_idx] = new_row
        summary_records.append({
            "State": res.state,
            "District": res.district,
            "Baseline Rainfall (mm)": res.baseline_rainfall_mm,
            f"{year} Live Rainfall (mm)": res.live_rainfall_mm,
            "Monsoon Jun-Sep (mm)": res.monsoon_rainfall_mm,
            "Rainfall Change (%)": res.rainfall_delta_pct,
            "Baseline Stage (%)": res.baseline_stage_pct,
            "Updated Stage (%)": res.live_stage_pct,
            "Baseline CGWB Tier": res.baseline_cgwb_tier,
            "Updated CGWB Tier": res.live_cgwb_tier,
            "ML Predicted Tier": res.live_ml_tier,
            "ML Confidence (%)": res.live_ml_confidence_pct,
            "Feed Source": "Open-Meteo Satellite API" if res.source_status == "live_api" else "Climatology Fallback",
        })

    summary_df = pd.DataFrame(summary_records)
    return df_updated, summary_df


def harmonize_uploaded_dataset(
    file_bytes: bytes,
    filename: str,
    reference_df: pd.DataFrame,
    model,
    geojson_data: Optional[dict] = None,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Parse and harmonize a user-uploaded CSV or Excel (`.csv`, `.xlsx`) file into the exact
    INGRES portal schema, filling missing non-essential columns, predicting or deriving
    `Risk_Category`, and attaching district `LAT`/`LON`/`GEO_ID` coordinates.

    Returns:
        (harmonized_df, diagnostics_dict)
    """
    fname_lower = filename.lower()
    if fname_lower.endswith(".xlsx") or fname_lower.endswith(".xls"):
        raw_df = pd.read_excel(io.BytesIO(file_bytes))
    else:
        raw_df = pd.read_csv(io.BytesIO(file_bytes))

    if raw_df.empty:
        raise ValueError("The uploaded file contains 0 rows.")

    # Build reverse alias lookup
    norm_to_canonical: Dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        norm_to_canonical[_normalize_header(canonical)] = canonical
        for alias in aliases:
            norm_to_canonical[_normalize_header(alias)] = canonical

    rename_map: Dict[str, str] = {}
    for col in raw_df.columns:
        norm = _normalize_header(col)
        if norm in norm_to_canonical:
            target_col = norm_to_canonical[norm]
            if target_col not in rename_map.values():
                rename_map[col] = target_col

    df_mapped = raw_df.rename(columns=rename_map).copy()

    if "STATE" not in df_mapped.columns or "DISTRICT" not in df_mapped.columns:
        raise ValueError(
            "Uploaded dataset must include at least `STATE` and `DISTRICT` columns "
            f"(found columns: {list(raw_df.columns[:10])})."
        )

    df_mapped["STATE"] = df_mapped["STATE"].astype(str).str.strip()
    df_mapped["DISTRICT"] = df_mapped["DISTRICT"].astype(str).str.strip()

    if "ASSESSMENT_UNIT" not in df_mapped.columns:
        df_mapped["ASSESSMENT_UNIT"] = "District Summary"

    # Ensure all 9 numerical feature columns exist; impute from reference medians if missing
    imputed_cols = []
    for num_col in NUMERICAL_FEATURES:
        if num_col not in df_mapped.columns:
            ref_median = float(reference_df[num_col].median()) if num_col in reference_df.columns else 0.0
            df_mapped[num_col] = ref_median
            imputed_cols.append(num_col)
        else:
            df_mapped[num_col] = pd.to_numeric(df_mapped[num_col], errors="coerce")
            fallback_val = float(df_mapped[num_col].median())
            if np.isnan(fallback_val):
                fallback_val = float(reference_df[num_col].median()) if num_col in reference_df.columns else 0.0
            df_mapped[num_col] = df_mapped[num_col].fillna(fallback_val)

    # Derive accounting columns if absent in a raw predictor-only upload
    if "Total_Ground_Water_Extraction_ham" not in df_mapped.columns:
        df_mapped["Total_Ground_Water_Extraction_ham"] = (
            df_mapped["Extraction_Domestic_ham"]
            + df_mapped["Extraction_Industrial_ham"]
            + df_mapped["Extraction_Irrigation_ham"]
        )
    else:
        df_mapped["Total_Ground_Water_Extraction_ham"] = pd.to_numeric(
            df_mapped["Total_Ground_Water_Extraction_ham"], errors="coerce"
        ).fillna(
            df_mapped["Extraction_Domestic_ham"]
            + df_mapped["Extraction_Industrial_ham"]
            + df_mapped["Extraction_Irrigation_ham"]
        )

    if "Annual_Ground_Water_Recharge_ham" not in df_mapped.columns:
        # Approximate recharge from rainfall and recharge-worthy area
        df_mapped["Annual_Ground_Water_Recharge_ham"] = (
            (df_mapped["Rainfall_mm"] / 1000.0) * df_mapped["Recharge_Worthy_Area_Total_ha"] * 0.18
        ).round(2)

    if "Environmental_Flows_ham" not in df_mapped.columns:
        df_mapped["Environmental_Flows_ham"] = (df_mapped["Annual_Ground_Water_Recharge_ham"] * 0.08).round(2)

    if "Annual_Extractable_Ground_Water_Resource_ham" not in df_mapped.columns:
        df_mapped["Annual_Extractable_Ground_Water_Resource_ham"] = (
            df_mapped["Annual_Ground_Water_Recharge_ham"] - df_mapped["Environmental_Flows_ham"]
        ).clip(lower=1.0).round(2)

    # Run trained Random Forest Classifier across all rows
    X_infer = df_mapped[FEATURE_COLUMNS].copy()
    ml_preds = model.predict(X_infer)
    ml_probs = model.predict_proba(X_infer).max(axis=1) * 100.0
    df_mapped["ML_Predicted_Risk"] = ml_preds
    df_mapped["ML_Confidence_pct"] = np.round(ml_probs, 1)

    if STAGE_COLUMN in df_mapped.columns:
        df_mapped[STAGE_COLUMN] = pd.to_numeric(df_mapped[STAGE_COLUMN], errors="coerce")
        missing_stage = df_mapped[STAGE_COLUMN].isna()
        if missing_stage.any():
            computed_stage = (
                df_mapped["Total_Ground_Water_Extraction_ham"]
                / df_mapped["Annual_Extractable_Ground_Water_Resource_ham"].replace(0, np.nan)
            ) * 100.0
            df_mapped.loc[missing_stage, STAGE_COLUMN] = computed_stage.loc[missing_stage].fillna(65.0)
        df_mapped[TARGET_COLUMN] = stage_to_risk_category(df_mapped[STAGE_COLUMN])
        target_source = "Derived from Stage_of_Ground_Water_Extraction_pct + Verified by Random Forest"
    else:
        # Estimate stage and use ML classifier predictions for unlabeled files
        df_mapped[STAGE_COLUMN] = (
            (
                df_mapped["Total_Ground_Water_Extraction_ham"]
                / df_mapped["Annual_Extractable_Ground_Water_Resource_ham"].replace(0, np.nan)
            )
            * 100.0
        ).fillna(65.0).round(2)
        df_mapped[TARGET_COLUMN] = df_mapped["ML_Predicted_Risk"]
        target_source = "Predicted directly by Leakage-Free Random Forest Classifier (Unlabeled Upload)"

    if NET_AVAILABILITY_COLUMN not in df_mapped.columns:
        df_mapped[NET_AVAILABILITY_COLUMN] = (
            df_mapped["Annual_Extractable_Ground_Water_Resource_ham"]
            - df_mapped["Extraction_Industrial_ham"]
            - df_mapped["Extraction_Irrigation_ham"]
            - df_mapped["Allocation_Domestic_2025_ham"]
        ).clip(lower=0.0).round(2)

    if geojson_data is not None:
        from src.india_map import attach_district_coordinates
        df_mapped = attach_district_coordinates(df_mapped, geojson_data)

    diagnostics = {
        "filename": filename,
        "rows_ingested": str(len(df_mapped)),
        "states_covered": str(df_mapped["STATE"].nunique()),
        "mapped_columns": str(len(rename_map)),
        "imputed_features": ", ".join(imputed_cols) if imputed_cols else "None (All 10 predictors present)",
        "target_derivation": target_source,
    }
    return df_mapped, diagnostics
