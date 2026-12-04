"""
INGRES Groundwater Extraction Risk Dashboard & Multi-Page Web App.

Key features:
  - Single-page Landing Dashboard (`/` or `?page=dashboard`) with portal cards
    that open separate pages (`?page=classifier`, `?page=analytics`,
    `?page=performance`, `?page=methodology`).
  - Political & Region Boundary Map of India where ONLY dataset regions (or
    the actively searched/selected region) are colored, with distinct 1.8px–3.5px
    region boundaries so whole states are never painted as a flat block.
  - Interactive Map Click Pop-Up: clicking any region on the map immediately
    opens a Modal Pop-Up (`@st.dialog`) and info card with all CGWB parameters
    and live ML prediction for that clicked region.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.chatbot import (
    ENV_FILE_PATH,
    answer_groundwater_query,
    get_configured_api_key,
    save_api_key_to_env,
)
from src.dynamic_data import (
    harmonize_uploaded_dataset,
    simulate_district_with_live_rainfall,
    sync_state_or_subset_with_live_rainfall,
)
from src.explainability import (
    build_local_explanation_chart,
    compute_local_feature_attribution,
    generate_district_policy_brief_md,
    optimize_path_to_safe,
)
from src.india_map import (
    RISK_BADGE_THEME,
    RISK_COLORS,
    attach_district_coordinates,
    build_india_risk_map,
    load_india_geojson,
)
from src.preprocessing import (
    FEATURE_COLUMNS,
    LEAKY_COLUMNS,
    NUMERICAL_FEATURES,
    RISK_CATEGORIES,
    STAGE_COLUMN,
    TARGET_COLUMN,
    load_raw_dataset,
)

PROJECT_ROOT = Path(__file__).parent.resolve()
FAVICON_PATH = PROJECT_ROOT / "assets" / "favicon.svg"
MODEL_PATH = PROJECT_ROOT / "results" / "groundwater_random_forest.pkl"
RESULTS_CSV_PATH = PROJECT_ROOT / "results" / "model_results.csv"
IMPORTANCE_CSV_PATH = PROJECT_ROOT / "results" / "feature_importance.csv"

VALID_PAGES = {
    "dashboard": "National Groundwater Dashboard",
    "assistant": "AI Groundwater Assistant",
    "classifier": "District Risk Classifier & XAI",
    "analytics": "District Explorer & Data Table",
    "performance": "Model Performance Audit",
    "methodology": "Methodology & Data Sources",
    "dynamic": "Dynamic Dataset & Live API Sync",
}

query_params = st.query_params
requested_page = query_params.get("page", "dashboard").lower()
active_title = VALID_PAGES.get(requested_page, "404 Page Not Found")

st.set_page_config(
    page_title=f"{active_title} | INGRES Groundwater Risk Portal (CGWB India)",
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# META DESCRIPTIONS & RESPONSIVE EDITORIAL CSS
# ============================================================
st.markdown(
    """
    <meta name="description" content="Interactive India District-Level Groundwater Extraction Risk Dashboard and Machine Learning Classifier using CGWB INGRES data.">
    <meta name="keywords" content="INGRES, CGWB, India district groundwater map, Lucknow groundwater, Safe Semi-Critical Critical Over-Exploited">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=5.0">
    <style>
        /*Checklist #1 & #13: Prevent horizontal scroll WITHOUT trapping vertical wheel scroll in corners */
        html, body {
            overflow-x: clip !important;
            overflow-y: auto !important;
            background-color: #FAF8F5 !important;
            color: #1C1917 !important;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        }

        [data-testid="stAppViewContainer"], .stApp, .main {
            overflow-x: clip !important;
            overflow-y: visible !important;
            background-color: #FAF8F5 !important;
            color: #1C1917 !important;
        }

        /* Remove Streamlit's top header overlay that was slicing off the top half of the nav bar */
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 0px !important;
            min-height: 0px !important;
            pointer-events: none !important;
        }

        [data-testid="stToolbar"] {
            display: none !important;
        }

        .block-container, [data-testid="stMainBlockContainer"] {
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 1.75rem !important;
            padding-right: 1.75rem !important;
            max-width: 100% !important;
            width: 100% !important;
            overflow: visible !important;
        }

        /* Never truncate Streamlit metric values ("CGWB: Over-Exploited" stays 100% visible) */
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            word-break: break-word !important;
            overflow-wrap: anywhere !important;
            line-height: 1.25 !important;
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.85rem;
            margin: 0.7rem 0 1.1rem 0;
            width: 100%;
        }

        .kpi-card {
            background-color: #F2EFE9;
            border: 1px solid #DDD7CD;
            border-radius: 8px;
            padding: 0.95rem 1.1rem;
            box-sizing: border-box;
            min-width: 0;
        }

        .kpi-label {
            font-size: 0.78rem;
            font-weight: 650;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #57534E;
            margin-bottom: 0.3rem;
        }

        .kpi-value {
            font-size: 1.4rem;
            font-weight: 750;
            color: #1C1917;
            line-height: 1.25;
            white-space: normal !important;
            overflow-wrap: break-word !important;
            word-break: break-word !important;
        }

        .kpi-sub {
            font-size: 0.81rem;
            color: #57534E;
            margin-top: 0.22rem;
        }

        .portal-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 1rem;
            margin: 0.8rem 0 1.3rem 0;
        }

        .portal-card {
            display: block;
            background-color: #F2EFE9;
            border: 1px solid #D6CFC2;
            border-top: 4px solid #2D6A4F;
            border-radius: 8px;
            padding: 1.15rem 1.25rem;
            text-decoration: none !important;
            color: #1C1917 !important;
            transition: transform 0.12s ease, border-color 0.12s ease, background-color 0.12s ease;
        }

        .portal-card:hover {
            background-color: #EAE5DC;
            border-color: #2D6A4F;
            transform: translateY(-2px);
        }

        .portal-card-title {
            font-size: 1.08rem;
            font-weight: 750;
            color: #1C1917;
            margin-bottom: 0.35rem;
        }

        .portal-card-desc {
            font-size: 0.88rem;
            color: #57534E;
            line-height: 1.45;
            margin-bottom: 0.65rem;
        }

        .portal-card-cta {
            font-size: 0.84rem;
            font-weight: 700;
            color: #2D6A4F;
        }

        .editorial-header {
            background-color: #F2EFE9;
            border: 1px solid #DDD7CD;
            border-left: 5px solid #2D6A4F;
            border-radius: 8px;
            padding: 1.2rem 1.45rem;
            margin-bottom: 1rem;
        }

        .editorial-kicker {
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #2D6A4F;
            margin-bottom: 0.25rem;
        }

        .editorial-title {
            font-size: 1.8rem;
            font-weight: 750;
            color: #1C1917;
            line-height: 1.2;
            margin: 0 0 0.35rem 0;
            word-wrap: break-word;
        }

        .editorial-subtitle {
            font-size: 0.94rem;
            color: #57534E;
            line-height: 1.45;
            margin: 0;
        }

        .stone-card {
            background-color: #F2EFE9;
            border: 1px solid #DDD7CD;
            border-radius: 8px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
        }

        .empty-state-box {
            background-color: #F5F2EB;
            border: 1px dashed #C7BFB3;
            border-radius: 8px;
            padding: 1.8rem 1.4rem;
            text-align: center;
            color: #57534E;
            margin: 0.9rem 0;
        }

        .empty-state-title {
            font-size: 1.08rem;
            font-weight: 650;
            color: #1C1917;
            margin-bottom: 0.3rem;
        }

        .risk-badge {
            display: inline-block;
            padding: 0.42rem 0.9rem;
            border-radius: 6px;
            font-weight: 700;
            font-size: 0.95rem;
            letter-spacing: 0.01em;
            line-height: 1.3;
            white-space: normal;
            word-break: break-word;
        }

        .legend-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            align-items: center;
            margin: 0.45rem 0 0.7rem 0;
        }

        .legend-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.83rem;
            font-weight: 600;
            background: #F2EFE9;
            border: 1px solid #DDD7CD;
            padding: 0.26rem 0.65rem;
            border-radius: 999px;
            color: #1C1917;
        }

        .legend-dot {
            width: 11px;
            height: 11px;
            border-radius: 3px;
            display: inline-block;
            flex-shrink: 0;
        }

        .resource-links {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            align-items: center;
            margin-top: 0.65rem;
        }

        .resource-links a {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background-color: #FAF8F5;
            border: 1px solid #C7BFB3;
            color: #2D6A4F !important;
            text-decoration: none !important;
            font-weight: 600;
            font-size: 0.86rem;
            line-height: 1.35 !important;
            min-height: 2.35rem;
            padding: 0.42rem 0.85rem;
            border-radius: 6px;
            box-sizing: border-box;
        }

        .resource-links a:hover {
            background-color: #E6F2EC;
            border-color: #2D6A4F;
        }

        /* Sub-page top navigation bar container */
        .subpage-navbar {
            background-color: #F2EFE9;
            border: 1px solid #DDD7CD;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-bottom: 1.2rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
        }

        .subpage-navbar a.back-btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background-color: #2D6A4F !important;
            color: #FAF8F5 !important;
            border: 1px solid #1F513A;
            text-decoration: none !important;
            font-weight: 650;
            font-size: 0.9rem;
            line-height: 1.35 !important;
            min-height: 2.4rem;
            padding: 0.45rem 1rem;
            border-radius: 6px;
        }

        .subpage-navbar a.back-btn:hover {
            background-color: #1F513A !important;
        }

        img, svg, canvas, [data-testid="stDataFrame"], [data-testid="stTable"], [data-testid="stPlotlyChart"] {
            max-width: 100% !important;
        }

        .stButton > button[kind="primary"] {
            background-color: #2D6A4F !important;
            color: #FAF8F5 !important;
            border: 1px solid #1F513A !important;
            border-radius: 6px !important;
            font-weight: 600 !important;
        }

        .stButton > button[kind="primary"]:hover {
            background-color: #1F513A !important;
        }

        @media (max-width: 768px) {
            .block-container, [data-testid="stMainBlockContainer"] {
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
                padding-top: 1.2rem !important;
            }
            .editorial-header {
                padding: 0.95rem 1.05rem;
            }
            .editorial-title {
                font-size: 1.35rem;
            }
            .kpi-grid, .portal-grid {
                grid-template-columns: 1fr !important;
                gap: 0.65rem;
            }
            .kpi-value {
                font-size: 1.25rem;
            }
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
            }
            [data-testid="column"] {
                width: 100% !important;
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_legend_strip():
    st.markdown(
        f"""
        <div class="legend-strip">
            <span style="font-size:0.83rem; font-weight:700; color:#57534E;">Region Boundary Color Key:</span>
            <span class="legend-pill"><span class="legend-dot" style="background:{RISK_COLORS['Safe']};"></span>Safe (&le; 70%) — Blue</span>
            <span class="legend-pill"><span class="legend-dot" style="background:{RISK_COLORS['Semi-Critical']};"></span>Semi-Critical (70–90%) — Yellow</span>
            <span class="legend-pill"><span class="legend-dot" style="background:{RISK_COLORS['Critical']};"></span>Critical (90–100%) — Orange</span>
            <span class="legend-pill"><span class="legend-dot" style="background:{RISK_COLORS['Over-Exploited']};"></span>Over-Exploited (&gt; 100%) — Red</span>
            <span class="legend-pill"><span class="legend-dot" style="background:{RISK_COLORS['No Data']}; border:1px solid #9CA3AF;"></span>No Dataset Info / Unselected — Uncolored Grey</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# LOADERS
# ============================================================
@st.cache_resource
def get_trained_model():
    if not MODEL_PATH.exists():
        from src.model import train
        train(verbose=False)
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_dataset():
    return load_raw_dataset()


@st.cache_data
def get_geojson():
    return load_india_geojson()


@st.cache_data
def get_dataset_with_coords():
    return attach_district_coordinates(get_dataset(), get_geojson())


@st.cache_data
def get_model_results():
    if RESULTS_CSV_PATH.exists():
        return pd.read_csv(RESULTS_CSV_PATH)
    return pd.DataFrame()


@st.cache_data
def get_feature_importances():
    if IMPORTANCE_CSV_PATH.exists():
        return pd.read_csv(IMPORTANCE_CSV_PATH)
    return pd.DataFrame()


try:
    df_base = get_dataset_with_coords()
    geojson_data = get_geojson()
    model = get_trained_model()
    results_df = get_model_results()
    importance_df = get_feature_importances()
except Exception as load_err:
    st.error(
        f"**Failed to initialize application resources:** {load_err}\n\n"
        "Verify that `data/INGRES_Averaged_Groundwater_Dataset.csv` and `data/india_districts.geojson` exist."
    )
    st.stop()

if "active_df" not in st.session_state:
    st.session_state["active_df"] = df_base
if "active_dataset_label" not in st.session_state:
    st.session_state["active_dataset_label"] = "Official CGWB INGRES Baseline (742 Districts)"

df = st.session_state["active_df"]


# ============================================================
# INTERACTIVE REGION CLICK POP-UP DIALOG
# Pops up automatically whenever a user clicks a region on the map!
# ============================================================
@st.dialog("Clicked Region — CGWB Groundwater Profile, XAI & Live Satellite Sync", width="large")
def show_region_popup(dist_name: str, state_name: str, geo_id: str = ""):
    matched = df[(df["DISTRICT"].str.lower() == dist_name.lower()) & (df["STATE"].str.lower() == state_name.lower())]
    if matched.empty and geo_id and "GEO_ID" in df.columns:
        matched = df[df["GEO_ID"] == geo_id]

    if matched.empty:
        st.markdown(
            f"""
            <div class="empty-state-box">
                <div class="empty-state-title">{dist_name} ({state_name})</div>
                <p>Status: <strong>No Information in Active Dataset</strong> (shown in uncolored Grey on the map).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    row = matched.iloc[0]
    cat = str(row[TARGET_COLUMN])
    bg_c, fg_c, border_c, badge_txt = RISK_BADGE_THEME.get(cat, RISK_BADGE_THEME["No Data"])

    # Compute live ML prediction & local XAI attribution for this clicked region
    attr_df, pred_class, top_conf = compute_local_feature_attribution(row, df_base, model)
    pathways = optimize_path_to_safe(row, model)

    st.markdown(
        f"""
        <div class="stone-card" style="border-left: 5px solid {border_c}; margin-bottom:0.8rem;">
            <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.75rem;">
                <div>
                    <div class="kpi-label">Region Boundary Coordinates: {row['LAT']:.2f}° N, {row['LON']:.2f}° E</div>
                    <div style="font-size:1.35rem; font-weight:750; color:#1C1917;">
                        {row['DISTRICT']}, {row['STATE']}
                    </div>
                </div>
                <span class="risk-badge" style="background-color:{bg_c}; color:{fg_c}; border:1px solid {border_c};">
                    CGWB: {badge_txt}
                </span>
            </div>
        </div>

        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Extraction Stage</div>
                <div class="kpi-value" style="color:{border_c};">{row[STAGE_COLUMN]:,.1f}%</div>
                <div class="kpi-sub">Official CGWB Assessment</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">ML Model Prediction</div>
                <div class="kpi-value">{pred_class} ({top_conf:.1f}%)</div>
                <div class="kpi-sub">Leakage-Free Random Forest</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Annual Rainfall</div>
                <div class="kpi-value">{row['Rainfall_mm']:,.0f} mm</div>
                <div class="kpi-sub">Recharge-Worthy: {row['Recharge_Worthy_Area_Total_ha']:,.0f} ha</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Net Future Availability</div>
                <div class="kpi-value">{row['Net_GW_Availability_Future_Use_ham']:,.0f} ham</div>
                <div class="kpi-sub">Total Extraction: {row['Total_Ground_Water_Extraction_ham']:,.0f} ham</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_profile, tab_xai, tab_live = st.tabs([
        "📊 Hydrological Profile",
        "🧠 Explainable AI (XAI) & Path-to-Safe",
        "🛰️ Live Satellite Rainfall Sync",
    ])

    with tab_profile:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Physical & Recharge Parameters**")
            st.dataframe(
                pd.DataFrame({
                    "Parameter": [
                        "Total Geographical Area (ha)",
                        "Recharge-Worthy Area — Total (ha)",
                        "Recharge-Worthy Area — Command (ha)",
                        "Annual Groundwater Recharge (ham)",
                        "Annual Extractable Resource (ham)",
                    ],
                    "Value": [
                        f"{row['Total_Geographical_Area_ha']:,.0f}",
                        f"{row['Recharge_Worthy_Area_Total_ha']:,.0f}",
                        f"{row['Recharge_Worthy_Area_Command_ha']:,.0f}",
                        f"{row['Annual_Ground_Water_Recharge_ham']:,.1f}",
                        f"{row['Annual_Extractable_Ground_Water_Resource_ham']:,.1f}",
                    ],
                }),
                hide_index=True,
                width="stretch",
            )
        with c2:
            st.markdown("**Sectoral Extraction Breakdown**")
            st.dataframe(
                pd.DataFrame({
                    "Parameter": [
                        "Irrigation Extraction (ham)",
                        "Domestic Extraction (ham)",
                        "Industrial Extraction (ham)",
                        "Domestic Allocation 2025 (ham)",
                        "Total Extraction (ham)",
                    ],
                    "Value": [
                        f"{row['Extraction_Irrigation_ham']:,.1f}",
                        f"{row['Extraction_Domestic_ham']:,.1f}",
                        f"{row['Extraction_Industrial_ham']:,.1f}",
                        f"{row['Allocation_Domestic_2025_ham']:,.1f}",
                        f"{row['Total_Ground_Water_Extraction_ham']:,.1f}",
                    ],
                }),
                hide_index=True,
                width="stretch",
            )

    with tab_xai:
        st.plotly_chart(
            build_local_explanation_chart(attr_df, str(row["DISTRICT"]), pred_class),
            use_container_width=True,
            key=f"popup_xai_{row['STATE']}_{row['DISTRICT']}",
        )
        st.markdown("**Counterfactual 'Path-to-Safe' Policy Optimizer**")
        pathway_rows = pd.DataFrame([
            {
                "Policy Pathway": p.pathway_name,
                "Actionable Intervention": p.lever_description,
                "Resulting Stage (%)": f"{p.resulting_stage_pct:.1f}%",
                "Resulting CGWB Tier": p.resulting_cgwb_tier,
                "Resulting ML Tier": f"{p.resulting_ml_tier} ({p.resulting_ml_confidence_pct:.1f}%)",
            }
            for p in pathways
        ])
        st.dataframe(pathway_rows, hide_index=True, width="stretch")

        brief_md = generate_district_policy_brief_md(row, attr_df, pathways, pred_class, top_conf)
        st.download_button(
            label=f"📥 Download Executive Policy Brief ({row['DISTRICT']}.md)",
            data=brief_md,
            file_name=f"CGWB_Policy_Brief_{row['STATE']}_{row['DISTRICT']}.md".replace(" ", "_"),
            mime="text/markdown",
            width="stretch",
        )

    with tab_live:
        st.caption(
            f"Queries Open-Meteo Archive Satellite Precipitation API at **{row['LAT']:.2f}° N, {row['LON']:.2f}° E** "
            "and recomputes groundwater recharge, extraction stage, and Random Forest classification."
        )
        sync_yr = st.selectbox(
            "Satellite Observation Year",
            options=[2025, 2024, 2023, 2022],
            index=1,
            key=f"popup_sync_yr_{row['DISTRICT']}",
        )
        if st.button(
            f"🛰️ Fetch {sync_yr} Satellite Rainfall & Re-Evaluate {row['DISTRICT']}",
            type="primary",
            width="stretch",
            key=f"popup_sync_btn_{row['DISTRICT']}",
        ):
            sync_res, _ = simulate_district_with_live_rainfall(row, model=model, year=int(sync_yr))
            st.success(
                f"Synced **{sync_res.district}** ({sync_res.year}): Satellite Rainfall = **{sync_res.live_rainfall_mm:,.1f} mm** "
                f"({sync_res.rainfall_delta_pct:+.1f}% vs. CGWB baseline {sync_res.baseline_rainfall_mm:,.1f} mm)."
            )
            st.dataframe(
                pd.DataFrame({
                    "Metric": [
                        "Annual Rainfall (mm)",
                        "Monsoon Rainfall Jun–Sep (mm)",
                        "Non-Monsoon Rainfall (mm)",
                        "CGWB Extraction Stage (%)",
                        "CGWB Risk Category",
                        "ML Classifier Prediction",
                    ],
                    "CGWB Baseline": [
                        f"{sync_res.baseline_rainfall_mm:,.1f} mm",
                        "—",
                        "—",
                        f"{sync_res.baseline_stage_pct:.1f}%",
                        sync_res.baseline_cgwb_tier,
                        sync_res.baseline_ml_tier,
                    ],
                    f"{sync_yr} Live Satellite Sync": [
                        f"{sync_res.live_rainfall_mm:,.1f} mm ({sync_res.rainfall_delta_pct:+.1f}%)",
                        f"{sync_res.monsoon_rainfall_mm:,.1f} mm",
                        f"{sync_res.non_monsoon_rainfall_mm:,.1f} mm",
                        f"{sync_res.live_stage_pct:.1f}%",
                        sync_res.live_cgwb_tier,
                        f"{sync_res.live_ml_tier} ({sync_res.live_ml_confidence_pct:.1f}%)",
                    ],
                }),
                hide_index=True,
                width="stretch",
            )


def handle_map_click_event(event_data, map_key: str):
    """Extract clicked region customdata from Plotly selection event and open the pop-up dialog."""
    if not event_data:
        return
    selection = event_data.get("selection", {}) if isinstance(event_data, dict) else getattr(event_data, "selection", {})
    points = selection.get("points", []) if isinstance(selection, dict) else getattr(selection, "points", [])
    if not points:
        return
    pt = points[0]
    cdata = pt.get("customdata")
    if cdata and len(cdata) >= 2:
        dist_nm, st_nm = str(cdata[0]), str(cdata[1])
        gid = str(cdata[2]) if len(cdata) >= 3 else ""
        click_sig = f"{map_key}::{st_nm}::{dist_nm}"
        if st.session_state.get("_last_click_sig") != click_sig:
            st.session_state["_last_click_sig"] = click_sig
            show_region_popup(dist_nm, st_nm, gid)


# ============================================================
# 404 PAGE FOR UNKNOWN ROUTES (#16)
# ============================================================
if requested_page not in VALID_PAGES:
    st.error(f"**404 — Page Not Found:** The requested page `?page={requested_page}` does not exist.")
    st.markdown(
        """
        <div class="empty-state-box">
            <div class="empty-state-title">Page Not Found</div>
            <p>The URL parameter you opened does not match any page in the INGRES Groundwater Portal.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("← Return to Main Dashboard", type="primary"):
        st.query_params["page"] = "dashboard"
        st.rerun()
    st.stop()

rf_acc_str, rf_f1_str, rf_cv_str = "—", "—", "—"
if not results_df.empty and "Random Forest" in results_df["Model"].values:
    rf_row = results_df[results_df["Model"] == "Random Forest"].iloc[0]
    rf_acc_str = f"{rf_row['Accuracy'] * 100:.1f}%"
    rf_f1_str = f"{rf_row['Weighted F1']:.3f}"
    rf_cv_str = f"{rf_row['CV Accuracy (5-Fold)'] * 100:.1f}%"

risk_counts = df[TARGET_COLUMN].value_counts()
safe_n = int(risk_counts.get("Safe", 0))
semi_n = int(risk_counts.get("Semi-Critical", 0))
crit_n = int(risk_counts.get("Critical", 0))
over_n = int(risk_counts.get("Over-Exploited", 0))

if requested_page != "dashboard":
    st.markdown(
        """
        <div class="subpage-navbar">
            <a class="back-btn" href="?page=dashboard" target="_self">← Back to Main Dashboard</a>
            <div class="resource-links" style="margin-top:0;">
                <a href="?page=dashboard" target="_self">Main Dashboard</a>
                <a href="?page=assistant" target="_self">💬 AI Assistant</a>
                <a href="?page=dynamic" target="_self">🛰️ Dynamic Data & Sync</a>
                <a href="?page=classifier" target="_self">1. Risk Classifier & XAI</a>
                <a href="?page=analytics" target="_self">2. District Explorer</a>
                <a href="?page=performance" target="_self">3. Model Audit</a>
                <a href="?page=methodology" target="_self">4. Methodology</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Show Active Dataset status bar if a custom upload or live satellite sync is active
active_ds_label = st.session_state.get("active_dataset_label", "Official CGWB INGRES Baseline (742 Districts)")
if active_ds_label != "Official CGWB INGRES Baseline (742 Districts)":
    b_col1, b_col2 = st.columns([4.0, 1.2])
    with b_col1:
        st.info(f"🛰️ **Active Dynamic Dataset:** `{active_ds_label}` ({len(df)} districts loaded across {df['STATE'].nunique()} states/UTs).")
    with b_col2:
        if st.button("Reset to CGWB 742-District Baseline", width="stretch"):
            st.session_state["active_df"] = df_base
            st.session_state["active_dataset_label"] = "Official CGWB INGRES Baseline (742 Districts)"
            st.rerun()


# ============================================================
# MAIN LANDING PAGE: SINGLE-PAGE EXECUTIVE DASHBOARD (`?page=dashboard`)
# ============================================================
if requested_page == "dashboard":
    st.markdown(
        f"""
        <div class="editorial-header">
            <div class="editorial-kicker">Central Ground Water Board (CGWB) · INGRES National Portal</div>
            <h1 class="editorial-title">India Groundwater Extraction Risk Dashboard</h1>
            <p class="editorial-subtitle">
                District-level political & boundary monitoring across <strong>{len(df)} Indian districts</strong>
                (Active source: <em>{active_ds_label}</em>).
                Click any region on the map to pop up its full groundwater profile, Local Explainable AI (XAI) drivers, and Live Satellite Rainfall Sync.
            </p>
            <div class="resource-links">
                <a href="?page=assistant" target="_self">💬 Open AI Groundwater Assistant →</a>
                <a href="?page=dynamic" target="_self">🛰️ Dynamic Dataset & Live Satellite Sync →</a>
                <a href="?page=classifier" target="_self">Open Risk Classifier & XAI →</a>
                <a href="?page=analytics" target="_self">Open District Explorer →</a>
                <a href="?page=performance" target="_self">Open Model Performance →</a>
                <a href="?page=methodology" target="_self">Open Methodology & Leakage Audit →</a>
                <a href="https://ingres.iith.ac.in" target="_blank" rel="noopener noreferrer">Official INGRES Portal ↗</a>
                <a href="https://cgwb.gov.in" target="_blank" rel="noopener noreferrer">CGWB Ministry ↗</a>
                <a href="https://www.data.gov.in" target="_blank" rel="noopener noreferrer">Open Data India ↗</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card" style="border-left: 4px solid {RISK_COLORS['Safe']};">
                <div class="kpi-label">Safe Districts (&le; 70%)</div>
                <div class="kpi-value" style="color:{RISK_COLORS['Safe']};">{safe_n} <span style="font-size:0.92rem; font-weight:600;">({safe_n / max(len(df), 1) * 100:.1f}%)</span></div>
                <div class="kpi-sub">Blue region boundary on map</div>
            </div>
            <div class="kpi-card" style="border-left: 4px solid {RISK_COLORS['Semi-Critical']};">
                <div class="kpi-label">Semi-Critical (70% – 90%)</div>
                <div class="kpi-value" style="color:#B45309;">{semi_n} <span style="font-size:0.92rem; font-weight:600;">({semi_n / max(len(df), 1) * 100:.1f}%)</span></div>
                <div class="kpi-sub">Yellow region boundary on map</div>
            </div>
            <div class="kpi-card" style="border-left: 4px solid {RISK_COLORS['Critical']};">
                <div class="kpi-label">Critical (90% – 100%)</div>
                <div class="kpi-value" style="color:{RISK_COLORS['Critical']};">{crit_n} <span style="font-size:0.92rem; font-weight:600;">({crit_n / max(len(df), 1) * 100:.1f}%)</span></div>
                <div class="kpi-sub">Orange region boundary on map</div>
            </div>
            <div class="kpi-card" style="border-left: 4px solid {RISK_COLORS['Over-Exploited']};">
                <div class="kpi-label">Over-Exploited (&gt; 100%)</div>
                <div class="kpi-value" style="color:{RISK_COLORS['Over-Exploited']};">{over_n} <span style="font-size:0.92rem; font-weight:600;">({over_n / max(len(df), 1) * 100:.1f}%)</span></div>
                <div class="kpi-sub">Red region boundary on map</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Explore Portal Pages")
    st.markdown(
        f"""
        <div class="portal-grid">
            <a class="portal-card" href="?page=classifier" target="_self">
                <div class="portal-card-title">1. District Risk Classifier & XAI</div>
                <div class="portal-card-desc">
                    Predict CGWB tiers with Local Explainable AI (XAI) feature attribution and automated Path-to-Safe policy optimization.
                </div>
                <div class="portal-card-cta">Open Classifier & XAI →</div>
            </a>
            <a class="portal-card" href="?page=analytics" target="_self">
                <div class="portal-card-title">2. District Explorer & Data</div>
                <div class="portal-card-desc">
                    Filter all {len(df)} districts by State, Risk Category, or name with synchronized map highlighting and CSV metrics.
                </div>
                <div class="portal-card-cta">Open Explorer Page →</div>
            </a>
            <a class="portal-card" href="?page=performance" target="_self">
                <div class="portal-card-title">3. Model Performance Audit</div>
                <div class="portal-card-desc">
                    Compare Random Forest ({rf_acc_str} accuracy, {rf_f1_str} F1) against baselines, 5-fold CV, and unseen-state GroupKFold.
                </div>
                <div class="portal-card-cta">Open Performance Page →</div>
            </a>
            <a class="portal-card" href="?page=methodology" target="_self">
                <div class="portal-card-title">4. Methodology & Data Sources</div>
                <div class="portal-card-desc">
                    Read the target leakage audit, kept vs. excluded features, and official CGWB / INGRES references.
                </div>
                <div class="portal-card-cta">Open Methodology Page →</div>
            </a>
            <a class="portal-card" href="?page=assistant" target="_self">
                <div class="portal-card-title">5. 💬 AI Groundwater Assistant</div>
                <div class="portal-card-desc">
                    Ask questions in plain English about any district, compare cities, or run live "What-If" ML policy simulations with map sync.
                </div>
                <div class="portal-card-cta">Launch AI Chatbot →</div>
            </a>
            <a class="portal-card" href="?page=dynamic" target="_self">
                <div class="portal-card-title">6. 🛰️ Dynamic Data & Live Sync</div>
                <div class="portal-card-desc">
                    Sync live Open-Meteo satellite precipitation (mm) or upload fresh CGWB / INGRES CSV & Excel assessment reports.
                </div>
                <div class="portal-card-cta">Open Dynamic Data Hub →</div>
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### Interactive Political & Region Boundary Map of India")
    st.caption(
        "**Click any region on the map to pop up its full CGWB groundwater assessment!** "
        "When you select a specific District or State below, **only that dataset region is colored** (with its exact boundary), "
        "leaving the rest of the political map uncolored."
    )

    all_district_options = ["All Dataset Regions (742 Districts)"] + [
        f"{r['DISTRICT']}, {r['STATE']} — {r[TARGET_COLUMN]} ({r[STAGE_COLUMN]:.1f}%)"
        for _, r in df.sort_values(["DISTRICT", "STATE"]).iterrows()
    ]
    all_state_options = ["All States & UTs"] + sorted(df["STATE"].dropna().unique().tolist())

    m_col1, m_col2, m_col3 = st.columns([2.1, 1.3, 1.0])
    with m_col1:
        picked_location = st.selectbox(
            "Select District Region (Colors ONLY that region & zooms into its city/streets)",
            options=all_district_options,
            index=0,
        )
    with m_col2:
        picked_state = st.selectbox(
            "Or Select State (Colors ONLY dataset regions in that state)",
            options=all_state_options,
            index=0,
        )
    with m_col3:
        basemap_choice = st.selectbox(
            "Political Map Style",
            options=["Detailed Street & City Map (OSM)", "Clean Political Labels (Carto)"],
            index=0,
        )
    map_tile_style = "open-street-map" if "OSM" in basemap_choice else "carto-positron"

    zoom_state, zoom_district = None, None
    matched_district_row = None
    only_color_sel = False

    if picked_location != "All Dataset Regions (742 Districts)":
        loc_part = picked_location.split(" — ", 1)[0]
        dist_part, state_part = loc_part.rsplit(", ", 1)
        zoom_district = dist_part.strip()
        zoom_state = state_part.strip()
        only_color_sel = True
        sub_match = df[(df["DISTRICT"] == zoom_district) & (df["STATE"] == zoom_state)]
        if not sub_match.empty:
            matched_district_row = sub_match.iloc[0]
    elif picked_state != "All States & UTs":
        zoom_state = picked_state
        only_color_sel = True

    render_legend_strip()

    fig_map = build_india_risk_map(
        df=df,
        geojson_data=geojson_data,
        selected_state=zoom_state,
        selected_district=zoom_district,
        map_style=map_tile_style,
        only_color_selected=only_color_sel,
    )
    map_event = st.plotly_chart(
        fig_map,
        use_container_width=True,
        key="dashboard_india_map",
        on_select="rerun",
        selection_mode=("points",),
        config={"displayModeBar": True, "scrollZoom": True},
    )
    handle_map_click_event(map_event, "dashboard")

    if matched_district_row is not None:
        d_cat = str(matched_district_row[TARGET_COLUMN])
        bg_c, fg_c, border_c, badge_txt = RISK_BADGE_THEME.get(d_cat, RISK_BADGE_THEME["No Data"])
        st.markdown(
            f"""
            <div class="stone-card" style="border-left: 5px solid {border_c};">
                <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.75rem;">
                    <div>
                        <div class="kpi-label">Selected Region Boundary ({matched_district_row['LAT']:.2f}° N, {matched_district_row['LON']:.2f}° E)</div>
                        <div style="font-size:1.3rem; font-weight:750; color:#1C1917;">
                            {matched_district_row['DISTRICT']}, {matched_district_row['STATE']}
                        </div>
                    </div>
                    <span class="risk-badge" style="background-color:{bg_c}; color:{fg_c}; border:1px solid {border_c};">
                        {badge_txt}
                    </span>
                </div>
                <div class="kpi-grid" style="margin-top:0.85rem; margin-bottom:0;">
                    <div class="kpi-card" style="background:#FAF8F5;">
                        <div class="kpi-label">Extraction Stage</div>
                        <div class="kpi-value">{matched_district_row[STAGE_COLUMN]:,.1f}%</div>
                    </div>
                    <div class="kpi-card" style="background:#FAF8F5;">
                        <div class="kpi-label">Annual Rainfall</div>
                        <div class="kpi-value">{matched_district_row['Rainfall_mm']:,.0f} mm</div>
                    </div>
                    <div class="kpi-card" style="background:#FAF8F5;">
                        <div class="kpi-label">Total Extraction</div>
                        <div class="kpi-value">{matched_district_row['Total_Ground_Water_Extraction_ham']:,.0f} ham</div>
                    </div>
                    <div class="kpi-card" style="background:#FAF8F5;">
                        <div class="kpi-label">Net Future Availability</div>
                        <div class="kpi-value">{matched_district_row['Net_GW_Availability_Future_Use_ham']:,.0f} ham</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# SUB-PAGE 0: AI GROUNDWATER ASSISTANT (`?page=assistant`)
# ============================================================
elif requested_page == "assistant":
    st.header("💬 INGRES AI Groundwater & Policy Assistant")
    st.write(
        "Ask about any of the **742 Indian districts**, compare cities or states, or run live **\"What-If\" ML policy simulations** "
        "(e.g., *\"What if irrigation in Lucknow drops by 25%?\"*). The political map on the right automatically zooms to the region you ask about!"
    )

    # API Key Status & One-Click Save Box (Saves directly to gitignored .env)
    current_api_key = get_configured_api_key(st.session_state.get("user_gemini_api_key"))
    with st.expander(
        "🔑 Gemini API Key Settings ("
        + ("Connected ✅ — Using `gemini-3.8-flash` + Grounded INGRES Data" if current_api_key else "Optional — Paste your key here or in `.env`")
        + ")",
        expanded=not bool(current_api_key),
    ):
        st.caption(
            f"You can either paste your key into `{ENV_FILE_PATH}` after `GEMINI_API_KEY=` **or** paste it in the masked box below and click **Save Key**."
        )
        k_col1, k_col2 = st.columns([3.2, 1.0])
        with k_col1:
            entered_key = st.text_input(
                "Gemini API Key (Typing is hidden)",
                type="password",
                placeholder="AIzaSy...",
                label_visibility="collapsed",
            )
        with k_col2:
            if st.button("Save Key to .env", type="primary", width="stretch"):
                if entered_key.strip():
                    save_api_key_to_env(entered_key.strip())
                    st.session_state["user_gemini_api_key"] = entered_key.strip()
                    st.success("API Key saved to `.env`! Gemini (`gemini-3.8-flash`) is now active.")
                    st.rerun()
                else:
                    st.error("Please paste a valid Gemini API key first.")

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = [
            {
                "role": "assistant",
                "text": (
                    "Hello! I am your **INGRES Groundwater Data & ML Policy Assistant**.\n\n"
                    "You can ask me:\n"
                    "- **District Profiles:** *\"How is groundwater in Lucknow?\"* or *\"Tell me about New Delhi\"*\n"
                    "- **What-If ML Simulations:** *\"What if irrigation in Lucknow decreases by 25%?\"* or *\"What if rainfall in Jaipur increases by 30%?\"*\n"
                    "- **Comparisons:** *\"Compare Lucknow and Jaipur\"*\n"
                    "- **State & Risk Rankings:** *\"Summary of Uttar Pradesh\"* or *\"Top 5 most over-exploited districts in Punjab\"*"
                ),
                "table": None,
                "focus_state": "Uttar Pradesh",
                "focus_district": "Lucknow",
            }
        ]
    if "chat_focus_state" not in st.session_state:
        st.session_state["chat_focus_state"] = "Uttar Pradesh"
    if "chat_focus_district" not in st.session_state:
        st.session_state["chat_focus_district"] = "Lucknow"

    # Quick-prompt buttons
    st.caption("Quick Sample Prompts (Click to ask):")
    qp_cols = st.columns(5)
    sample_prompts = [
        "How is groundwater in Lucknow?",
        "What if irrigation in Lucknow drops by 25%?",
        "Compare Lucknow and Jaipur",
        "Over-exploited districts in Uttar Pradesh",
        "What is the model accuracy and leakage fix?",
    ]
    triggered_prompt = None
    for idx, sp in enumerate(sample_prompts):
        with qp_cols[idx]:
            if st.button(sp, key=f"qp_btn_{idx}", width="stretch"):
                triggered_prompt = sp

    user_typed = st.chat_input("Ask about any Indian district, state, or 'What if irrigation in Lucknow drops by 25%?'...")
    active_query = triggered_prompt or user_typed

    if active_query:
        st.session_state["chat_messages"].append({
            "role": "user",
            "text": active_query,
            "table": None,
        })
        resp = answer_groundwater_query(
            query=active_query,
            df=df,
            model=model,
            results_df=results_df,
            importance_df=importance_df,
        )
        if resp.focus_state:
            st.session_state["chat_focus_state"] = resp.focus_state
        if resp.focus_district:
            st.session_state["chat_focus_district"] = resp.focus_district
        elif resp.focus_state:
            st.session_state["chat_focus_district"] = None

        st.session_state["chat_messages"].append({
            "role": "assistant",
            "text": resp.text,
            "table": resp.table,
            "focus_state": resp.focus_state,
            "focus_district": resp.focus_district,
        })

    chat_col, map_col = st.columns([1.35, 1.05])
    with chat_col:
        for msg in st.session_state["chat_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["text"])
                if msg.get("table") is not None and not msg["table"].empty:
                    st.dataframe(msg["table"], hide_index=True, width="stretch")

        if len(st.session_state["chat_messages"]) > 1:
            if st.button("Clear Conversation History"):
                st.session_state.pop("chat_messages", None)
                st.rerun()

    with map_col:
        f_st = st.session_state.get("chat_focus_state")
        f_dist = st.session_state.get("chat_focus_district")
        loc_header = f"{f_dist}, {f_st}" if f_dist else (f_st or "All India")
        st.markdown(f"#### Live Chat Map Focus: **{loc_header}**")
        render_legend_strip()
        fig_chat_map = build_india_risk_map(
            df=df,
            geojson_data=geojson_data,
            selected_state=f_st,
            selected_district=f_dist,
            only_color_selected=bool(f_st or f_dist),
        )
        chat_map_event = st.plotly_chart(
            fig_chat_map,
            use_container_width=True,
            key="assistant_india_map",
            on_select="rerun",
            selection_mode=("points",),
            config={"displayModeBar": True, "scrollZoom": True},
        )
        handle_map_click_event(chat_map_event, "assistant")


# ============================================================
# SUB-PAGE 1: DISTRICT RISK CLASSIFIER (`?page=classifier`)
# ============================================================
elif requested_page == "classifier":
    st.header("District Groundwater Risk Classifier")
    st.write(
        "Select any district in India (e.g., Lucknow in Uttar Pradesh) or enter custom parameters. "
        "The map below colors **only the selected district's boundary** so you can clearly see its exact region."
    )

    mode = st.segmented_control(
        "Input Mode",
        options=["Select Existing District", "Custom Scenario Simulator"],
        default="Select Existing District",
    )

    if mode == "Select Existing District":
        col_state, col_dist = st.columns(2)
        with col_state:
            states = sorted(df["STATE"].dropna().unique().tolist())
            default_st_idx = states.index("Uttar Pradesh") if "Uttar Pradesh" in states else 0
            state = st.selectbox("State / Union Territory", states, index=default_st_idx)
        with col_dist:
            state_rows = df[df["STATE"] == state]
            districts = sorted(state_rows["DISTRICT"].dropna().unique().tolist())
            default_d_idx = districts.index("Lucknow") if "Lucknow" in districts else 0
            district = st.selectbox("District", districts, index=default_d_idx)

        matched = df[(df["STATE"] == state) & (df["DISTRICT"] == district)]
        if matched.empty:
            st.markdown(
                """
                <div class="empty-state-box">
                    <div class="empty-state-title">No District Record Found</div>
                    <p>No assessment unit matched the selected State and District combination.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.stop()

        row = matched.iloc[0]
        input_payload = {col: float(row[col]) for col in NUMERICAL_FEATURES}
        input_payload["STATE"] = str(row["STATE"])
        actual_category = str(row[TARGET_COLUMN])
        actual_stage = float(row[STAGE_COLUMN])
    else:
        st.caption("Adjust physical and demand parameters below to test policy or climate scenarios.")
        c1, c2, c3 = st.columns(3)
        with c1:
            state = st.selectbox("State / UT", sorted(df["STATE"].dropna().unique().tolist()))
            rainfall = st.number_input("Annual Rainfall (mm)", min_value=0.0, max_value=12000.0, value=1080.0, step=25.0)
            geo_area = st.number_input("Total Geographical Area (ha)", min_value=0.0, max_value=5000000.0, value=320000.0, step=5000.0)
            hilly_area = st.number_input("Hilly Area (ha)", min_value=0.0, max_value=5000000.0, value=8000.0, step=1000.0)
        with c2:
            rw_total = st.number_input("Recharge-Worthy Area — Total (ha)", min_value=0.0, max_value=5000000.0, value=265000.0, step=5000.0)
            rw_cmd = st.number_input("Recharge-Worthy Area — Command (ha)", min_value=0.0, max_value=5000000.0, value=22000.0, step=2000.0)
            dom_ext = st.number_input("Domestic Extraction (ham)", min_value=0.0, max_value=200000.0, value=2550.0, step=100.0)
        with c3:
            ind_ext = st.number_input("Industrial Extraction (ham)", min_value=0.0, max_value=200000.0, value=105.0, step=25.0)
            irr_ext = st.number_input("Irrigation Extraction (ham)", min_value=0.0, max_value=500000.0, value=22000.0, step=500.0)
            dom_alloc = st.number_input("Projected Domestic Allocation 2025 (ham)", min_value=0.0, max_value=250000.0, value=2950.0, step=100.0)

        district = None
        actual_category = None
        actual_stage = None
        input_payload = {
            "STATE": state,
            "Rainfall_mm": rainfall,
            "Recharge_Worthy_Area_Command_ha": rw_cmd,
            "Recharge_Worthy_Area_Total_ha": rw_total,
            "Hilly_Area_ha": hilly_area,
            "Total_Geographical_Area_ha": geo_area,
            "Extraction_Domestic_ham": dom_ext,
            "Extraction_Industrial_ham": ind_ext,
            "Extraction_Irrigation_ham": irr_ext,
            "Allocation_Domestic_2025_ham": dom_alloc,
        }

    run_btn = st.button("Classify Groundwater Extraction Risk", type="primary", width="stretch")

    if not run_btn:
        st.markdown(
            """
            <div class="empty-state-box">
                <div class="empty-state-title">Ready to Classify District Risk</div>
                <p>
                    Click <strong>Classify Groundwater Extraction Risk</strong> above to run the leakage-free
                    Random Forest classifier and view the full non-truncated verification cards.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        if input_payload["Total_Geographical_Area_ha"] <= 0 or input_payload["Recharge_Worthy_Area_Total_ha"] <= 0:
            st.error(
                "**Validation Error:** Total Geographical Area and Recharge-Worthy Area must be greater than 0 ha "
                "(some urban/island records in the raw CGWB table report 0 ha; switch to Custom Scenario Simulator "
                "or select another district to evaluate physical area ratios)."
            )
        elif input_payload["Recharge_Worthy_Area_Command_ha"] > input_payload["Recharge_Worthy_Area_Total_ha"] * 1.05:
            st.error(
                "**Validation Error:** Command recharge-worthy area cannot exceed total recharge-worthy area."
            )
        else:
            input_df = pd.DataFrame([input_payload])
            pred_class = str(model.predict(input_df)[0])
            probs = model.predict_proba(input_df)[0]
            prob_map = dict(zip(model.classes_, probs))
            top_conf = prob_map.get(pred_class, 0.0) * 100.0

            loc_title = f"{district}, {state}" if district else f"Custom Scenario ({state})"
            st.success(
                f"Risk classification completed for **{loc_title}** "
                f"(Model confidence: **{top_conf:.1f}%**)."
            )

            bg_col, fg_col, border_col, label_desc = RISK_BADGE_THEME.get(
                pred_class, RISK_BADGE_THEME["No Data"]
            )

            if actual_category is not None:
                gt_bg, gt_fg, gt_border, _ = RISK_BADGE_THEME.get(actual_category, RISK_BADGE_THEME["No Data"])
                gt_status_html = (
                    f'<span class="risk-badge" style="background-color:{gt_bg}; color:{gt_fg}; border:1px solid {gt_border};">'
                    f'CGWB: {actual_category} ({actual_stage:.1f}%)'
                    f'</span>'
                )
                gt_sub = "Matches official CGWB tier" if pred_class == actual_category else "Official CGWB reference tier"
            else:
                gt_status_html = f'<div class="kpi-value">{rf_cv_str}</div>'
                gt_sub = "5-Fold Cross-Validation Accuracy"

            st.markdown(
                f"""
                <div class="stone-card" style="border-left: 5px solid {border_col};">
                    <div style="font-size:0.8rem; color:#57534E; text-transform:uppercase; font-weight:700; margin-bottom:0.45rem;">
                        Predicted CGWB Sustainability Category
                    </div>
                    <span class="risk-badge" style="background-color:{bg_col}; color:{fg_col}; border:1px solid {border_col};">
                        {label_desc}
                    </span>
                </div>

                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-label">Predicted Risk Tier</div>
                        <div class="kpi-value" style="color:{border_col};">{pred_class}</div>
                        <div class="kpi-sub">Leakage-Free Random Forest</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Classifier Confidence</div>
                        <div class="kpi-value">{top_conf:.1f}%</div>
                        <div class="kpi-sub">Highest class probability</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Ground-Truth Verification</div>
                        <div style="margin-top:0.2rem;">{gt_status_html}</div>
                        <div class="kpi-sub">{gt_sub}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            prob_rows = pd.DataFrame({
                "Risk Tier": RISK_CATEGORIES,
                "Map Color": ["Blue (#2563EB)", "Yellow (#EAB308)", "Orange (#F97316)", "Red (#DC2626)"],
                "Predicted Probability (%)": [round(prob_map.get(cat, 0.0) * 100, 1) for cat in RISK_CATEGORIES],
            })
            st.markdown("**Predicted Class Probability Distribution**")
            st.dataframe(prob_rows, hide_index=True, width="stretch")

            # Construct row for Local Explainable AI (XAI) & Counterfactual Optimizer
            if mode == "Select Existing District" and not matched.empty:
                xai_row = matched.iloc[0]
            else:
                est_tot_ext = (
                    input_payload["Extraction_Domestic_ham"]
                    + input_payload["Extraction_Industrial_ham"]
                    + input_payload["Extraction_Irrigation_ham"]
                )
                est_rech = max((input_payload["Rainfall_mm"] / 1000.0) * input_payload["Recharge_Worthy_Area_Total_ha"] * 0.18, 1.0)
                est_extr = max(est_rech * 0.92, 1.0)
                est_stg = (est_tot_ext / est_extr) * 100.0
                xai_row = pd.Series({
                    **input_payload,
                    "DISTRICT": district or "Custom Scenario",
                    "LAT": 22.97,
                    "LON": 78.65,
                    "Annual_Ground_Water_Recharge_ham": est_rech,
                    "Annual_Extractable_Ground_Water_Resource_ham": est_extr,
                    "Total_Ground_Water_Extraction_ham": est_tot_ext,
                    STAGE_COLUMN: est_stg,
                    "Net_GW_Availability_Future_Use_ham": max(est_extr - est_tot_ext, 0.0),
                    TARGET_COLUMN: pred_class,
                })

            attr_df, _, _ = compute_local_feature_attribution(xai_row, df_base, model)
            pathways = optimize_path_to_safe(xai_row, model)

            st.divider()
            st.markdown("#### 🧠 Per-District Explainable AI (XAI) & Counterfactual 'Path-to-Safe' Optimizer")
            st.caption(
                "Shows the exact marginal contribution (in percentage points) of each physical and demand parameter "
                "compared against India's Safe-district median benchmark, followed by the minimum policy intervention required to reach `Safe`."
            )
            st.plotly_chart(
                build_local_explanation_chart(attr_df, str(xai_row["DISTRICT"]), pred_class),
                use_container_width=True,
                key="classifier_xai_chart",
            )
            st.dataframe(
                attr_df[["Feature", "District Value", "Safe Benchmark", "Comparison", "Explanation"]],
                hide_index=True,
                width="stretch",
            )

            st.markdown("**Automated Counterfactual 'Path-to-Safe' Policy Pathways**")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Policy Pathway": p.pathway_name,
                        "Recommended Intervention": p.lever_description,
                        "Resulting Stage (%)": f"{p.resulting_stage_pct:.1f}%",
                        "Resulting CGWB Tier": p.resulting_cgwb_tier,
                        "Resulting ML Prediction": f"{p.resulting_ml_tier} ({p.resulting_ml_confidence_pct:.1f}%)",
                    }
                    for p in pathways
                ]),
                hide_index=True,
                width="stretch",
            )

            brief_md = generate_district_policy_brief_md(xai_row, attr_df, pathways, pred_class, top_conf)
            st.download_button(
                label=f"📥 Download Executive Policy Brief ({xai_row['DISTRICT']}.md)",
                data=brief_md,
                file_name=f"CGWB_Policy_Brief_{state}_{xai_row['DISTRICT']}.md".replace(" ", "_"),
                mime="text/markdown",
                width="stretch",
            )

    st.markdown("#### Selected District Region Boundary on Political Map (Click region for pop-up)")
    render_legend_strip()
    fig_cls_map = build_india_risk_map(
        df=df,
        geojson_data=geojson_data,
        selected_state=state,
        selected_district=district,
        only_color_selected=True,
    )
    cls_event = st.plotly_chart(
        fig_cls_map,
        use_container_width=True,
        key="classifier_india_map",
        on_select="rerun",
        selection_mode=("points",),
        config={"displayModeBar": True, "scrollZoom": True},
    )
    handle_map_click_event(cls_event, "classifier")


# ============================================================
# SUB-PAGE 2: DISTRICT EXPLORER & ANALYTICS (`?page=analytics`)
# ============================================================
elif requested_page == "analytics":
    st.header("District Explorer & Geospatial Filter")
    st.write(
        "Search for any city/district (e.g., **Lucknow**) or filter by State and Risk Category. "
        "**Only the matching dataset regions are colored on the map**, and clicking any region opens its pop-up profile."
    )

    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        selected_states = st.multiselect(
            "Filter by State / UT",
            options=sorted(df["STATE"].dropna().unique().tolist()),
            default=[],
            placeholder="All 37 States & UTs",
        )
    with f_col2:
        selected_risks = st.multiselect(
            "Filter by CGWB Risk Category",
            options=RISK_CATEGORIES,
            default=RISK_CATEGORIES,
        )
    with f_col3:
        search_query = st.text_input("Search District Name (Colors only matching region)", value="", placeholder="e.g. Lucknow, Jaipur, Hugli...")

    filtered = df.copy()
    if selected_states:
        filtered = filtered[filtered["STATE"].isin(selected_states)]
    if selected_risks:
        filtered = filtered[filtered[TARGET_COLUMN].isin(selected_risks)]
    else:
        filtered = filtered.iloc[0:0]
    if search_query.strip():
        filtered = filtered[filtered["DISTRICT"].str.contains(search_query.strip(), case=False, na=False)]

    if filtered.empty:
        st.markdown(
            """
            <div class="empty-state-box">
                <div class="empty-state-title">No Districts Match Your Current Filters</div>
                <p>Try clearing the district search box or selecting additional CGWB Risk Categories above.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        counts = filtered[TARGET_COLUMN].value_counts()
        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Matching Regions</div>
                    <div class="kpi-value">{len(filtered)}</div>
                </div>
                <div class="kpi-card" style="border-left: 4px solid {RISK_COLORS['Safe']};">
                    <div class="kpi-label">Safe (Blue)</div>
                    <div class="kpi-value" style="color:{RISK_COLORS['Safe']};">{counts.get('Safe', 0)}</div>
                </div>
                <div class="kpi-card" style="border-left: 4px solid {RISK_COLORS['Semi-Critical']};">
                    <div class="kpi-label">Semi-Critical (Yellow)</div>
                    <div class="kpi-value" style="color:#B45309;">{counts.get('Semi-Critical', 0)}</div>
                </div>
                <div class="kpi-card" style="border-left: 4px solid {RISK_COLORS['Critical']};">
                    <div class="kpi-label">Critical (Orange)</div>
                    <div class="kpi-value" style="color:{RISK_COLORS['Critical']};">{counts.get('Critical', 0)}</div>
                </div>
                <div class="kpi-card" style="border-left: 4px solid {RISK_COLORS['Over-Exploited']};">
                    <div class="kpi-label">Over-Exploited (Red)</div>
                    <div class="kpi-value" style="color:{RISK_COLORS['Over-Exploited']};">{counts.get('Over-Exploited', 0)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        focus_dist = filtered.iloc[0]["DISTRICT"] if (search_query.strip() and len(filtered) == 1) else None
        focus_state = filtered.iloc[0]["STATE"] if len(filtered["STATE"].unique()) == 1 else None

        render_legend_strip()
        fig_exp_map = build_india_risk_map(
            df=filtered,
            geojson_data=geojson_data,
            selected_state=focus_state,
            selected_district=focus_dist,
        )
        exp_event = st.plotly_chart(
            fig_exp_map,
            use_container_width=True,
            key="explorer_india_map",
            on_select="rerun",
            selection_mode=("points",),
            config={"displayModeBar": True, "scrollZoom": True},
        )
        handle_map_click_event(exp_event, "explorer")

        display_cols = [
            "STATE",
            "DISTRICT",
            TARGET_COLUMN,
            STAGE_COLUMN,
            "LAT",
            "LON",
            "Rainfall_mm",
            "Recharge_Worthy_Area_Total_ha",
            "Extraction_Irrigation_ham",
            "Extraction_Domestic_ham",
        ]
        st.dataframe(
            filtered[display_cols].round(2),
            hide_index=True,
            width="stretch",
        )


# ============================================================
# SUB-PAGE 3: MODEL PERFORMANCE AUDIT (`?page=performance`)
# ============================================================
elif requested_page == "performance":
    st.header("Model Evaluation & Generalization Audit")
    st.write(
        "Models are evaluated on three distinct protocols: a stratified 20% hold-out split, "
        "5-fold Stratified Cross-Validation, and **5-fold State-Grouped Cross-Validation (`GroupKFold`)** "
        "to measure how well each model generalizes to states unseen during training."
    )

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Selected Classifier</div>
                <div class="kpi-value">Random Forest</div>
                <div class="kpi-sub">300 trees · balanced subsample</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Hold-Out Test Accuracy</div>
                <div class="kpi-value">{rf_acc_str}</div>
                <div class="kpi-sub">149 stratified test districts</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Test Weighted F1</div>
                <div class="kpi-value">{rf_f1_str}</div>
                <div class="kpi-sub">Across all 4 CGWB tiers</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">5-Fold CV Accuracy</div>
                <div class="kpi-value">{rf_cv_str}</div>
                <div class="kpi-sub">Out-of-fold generalization</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not results_df.empty:
        st.dataframe(results_df, hide_index=True, width="stretch")

    st.divider()
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        st.markdown("**Confusion Matrix (Held-Out Test Split)**")
        cm_path = PROJECT_ROOT / "results" / "actual_vs_predicted.png"
        if cm_path.exists():
            st.image(str(cm_path), width="stretch")
    with p_col2:
        st.markdown("**Classifier Comparison & Feature Importance**")
        comp_path = PROJECT_ROOT / "results" / "model_comparison.png"
        if comp_path.exists():
            st.image(str(comp_path), width="stretch")


# ============================================================
# SUB-PAGE 4: METHODOLOGY & LEAKAGE AUDIT (`?page=methodology`)
# ============================================================
elif requested_page == "methodology":
    st.header("Methodology & Why Target Leakage Was Removed")
    st.markdown(
        """
        <div class="stone-card">
            <strong>Why the original regression formulation was replaced:</strong><br>
            In the CGWB INGRES assessment table, <code>Net_GW_Availability_Future_Use_ham</code> is defined by the accounting identity:
            <br><br>
            <code>Net Availability = Annual Extractable Resource − Industrial Extraction − Irrigation Extraction − Domestic Allocation (2025)</code>
            <br><br>
            Passing all 17 columns into a regressor allowed tree ensembles to achieve an artificial <strong>R² = 0.953</strong>
            by re-computing a subtraction rather than learning hydrogeology. Removing those accounting columns dropped random-split
            regression R² to <strong>0.693</strong> and unseen-state GroupKFold R² to <strong>0.163</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_kept, col_dropped = st.columns(2)
    with col_kept:
        st.markdown("**Kept Predictors (10 Leakage-Free Features)**")
        st.dataframe(pd.DataFrame({"Feature": FEATURE_COLUMNS}), hide_index=True, width="stretch")
    with col_dropped:
        st.markdown("**Excluded Columns (Accounting & ID Leakage)**")
        st.dataframe(
            pd.DataFrame({"Excluded Column": LEAKY_COLUMNS + ["DISTRICT", "ASSESSMENT_UNIT"]}),
            hide_index=True,
            width="stretch",
        )

    st.markdown(
        """
        ### Official Data Sources & Working Reference Links
        - **Central Ground Water Board (CGWB), Ministry of Jal Shakti:** [https://cgwb.gov.in](https://cgwb.gov.in)
        - **India Groundwater Resource Estimation System (INGRES Portal):** [https://ingres.iith.ac.in](https://ingres.iith.ac.in)
        - **Open Government Data Platform India (NDSAP License):** [https://www.data.gov.in](https://www.data.gov.in)
        """
    )


# ============================================================
# SUB-PAGE 5: DYNAMIC DATASET & LIVE SATELLITE SYNC (`?page=dynamic`)
# ============================================================
elif requested_page == "dynamic":
    st.header("🛰️ Dynamic Dataset Engine & Live Satellite Rainfall Sync")
    st.write(
        "Update the portal's groundwater dataset in real time using either **Live Open-Meteo Satellite Precipitation APIs** "
        "(zero API key required) or by **uploading a custom CGWB / INGRES CSV or Excel (`.csv`, `.xlsx`) assessment report**."
    )

    dyn_tab1, dyn_tab2 = st.tabs([
        "🛰️ 1. Live Satellite & Weather Rainfall Sync (Open-Meteo API)",
        "📂 2. Upload Custom CGWB / INGRES Dataset (.csv / .xlsx)",
    ])

    with dyn_tab1:
        st.subheader("Live Open-Meteo Satellite Precipitation & Recharge Sync")
        st.caption(
            "Queries daily precipitation observations (`precipitation_sum`) from the Open-Meteo Historical/Archive API "
            "at each district's exact GeoJSON coordinates (`LAT`, `LON`), separates Monsoon (June–September) vs. Non-Monsoon "
            "rainfall, scales aquifer recharge, and re-runs the leakage-free **Random Forest Risk Classifier**."
        )

        s_col1, s_col2, s_col3 = st.columns([1.8, 1.0, 1.2])
        with s_col1:
            sync_state = st.selectbox(
                "Select State / UT to Sync with Satellite Rainfall",
                options=sorted(df["STATE"].dropna().unique().tolist()),
                index=sorted(df["STATE"].dropna().unique().tolist()).index("Uttar Pradesh")
                if "Uttar Pradesh" in df["STATE"].values
                else 0,
            )
        with s_col2:
            sync_year = st.selectbox(
                "Observation Year",
                options=[2025, 2024, 2023, 2022],
                index=1,
            )
        with s_col3:
            max_dists = st.number_input(
                "Max Districts per Batch",
                min_value=5,
                max_value=75,
                value=15,
                step=5,
            )

        if st.button(
            f"🛰️ Sync {sync_state} Districts with {sync_year} Satellite Rainfall & Apply to Portal",
            type="primary",
            width="stretch",
        ):
            with st.spinner(f"Fetching {sync_year} satellite precipitation for {sync_state} & running Random Forest inference..."):
                state_sub = df[df["STATE"] == sync_state].head(int(max_dists)).copy()
                _, summary_df = sync_state_or_subset_with_live_rainfall(
                    state_sub,
                    model=model,
                    state_name=sync_state,
                    year=int(sync_year),
                    max_api_districts=int(max_dists),
                )
                # Merge updated rows back into full active dataframe so the whole portal updates
                updated_full = df.copy()
                for idx in state_sub.index:
                    _, updated_row = simulate_district_with_live_rainfall(
                        updated_full.loc[idx],
                        model=model,
                        year=int(sync_year),
                    )
                    updated_full.loc[idx] = updated_row

                st.session_state["active_df"] = updated_full
                st.session_state["active_dataset_label"] = (
                    f"CGWB + {sync_year} Open-Meteo Satellite Sync ({sync_state}, {len(summary_df)} districts updated)"
                )
                st.session_state["last_sync_summary"] = summary_df
                st.session_state["last_sync_state"] = sync_state
                df = updated_full

            st.success(
                f"Successfully synced **{len(summary_df)} districts in {sync_state}** with **{sync_year}** satellite precipitation! "
                "The Main Dashboard, Map, and AI Assistant now use these live-updated hydrological metrics."
            )

        if "last_sync_summary" in st.session_state and not st.session_state["last_sync_summary"].empty:
            sum_df = st.session_state["last_sync_summary"]
            synced_st = st.session_state.get("last_sync_state", sync_state)
            st.markdown(f"#### Satellite Rainfall & ML Risk Comparison — **{synced_st}**")
            st.dataframe(sum_df, hide_index=True, width="stretch")

            st.download_button(
                label=f"📥 Download {synced_st} Satellite-Synced Assessment (.csv)",
                data=sum_df.to_csv(index=False).encode("utf-8"),
                file_name=f"INGRES_Satellite_Synced_{synced_st}_{sync_year}.csv".replace(" ", "_"),
                mime="text/csv",
            )

            st.markdown(f"#### Updated Region Boundary Map for **{synced_st}** (Click any region for pop-up)")
            render_legend_strip()
            fig_sync_map = build_india_risk_map(
                df=df,
                geojson_data=geojson_data,
                selected_state=synced_st,
                only_color_selected=True,
            )
            sync_map_evt = st.plotly_chart(
                fig_sync_map,
                use_container_width=True,
                key="dynamic_sync_india_map",
                on_select="rerun",
                selection_mode=("points",),
                config={"displayModeBar": True, "scrollZoom": True},
            )
            handle_map_click_event(sync_map_evt, "dynamic_sync")

    with dyn_tab2:
        st.subheader("Upload Custom INGRES / CGWB CSV or Excel File (`.csv`, `.xlsx`)")
        st.caption(
            "Drop any CSV or Excel workbook exported from [ingres.iith.ac.in](https://ingres.iith.ac.in) or "
            "[data.gov.in](https://www.data.gov.in). Our **Smart Column Harmonizer** automatically maps raw government column "
            "headers, imputes optional fields, runs batch **Random Forest Risk Classification**, attaches India district "
            "polygon coordinates, and switches the entire web portal to your uploaded dataset."
        )

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            sample_template_df = df_base[
                ["STATE", "DISTRICT"] + NUMERICAL_FEATURES + [STAGE_COLUMN]
            ].head(25)
            st.download_button(
                label="📄 Download Sample CGWB Upload Template (25 Districts .csv)",
                data=sample_template_df.to_csv(index=False).encode("utf-8"),
                file_name="CGWB_INGRES_Upload_Template.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl_col2:
            st.download_button(
                label=f"📥 Export Full Active Dataset ({len(df)} Districts .csv)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="INGRES_Active_Groundwater_Dataset.csv",
                mime="text/csv",
                width="stretch",
            )

        uploaded_file = st.file_uploader(
            "Choose a CSV or Excel file (.csv, .xlsx)",
            type=["csv", "xlsx", "xls"],
        )

        if uploaded_file is not None:
            try:
                harmonized_df, diag = harmonize_uploaded_dataset(
                    file_bytes=uploaded_file.getvalue(),
                    filename=uploaded_file.name,
                    reference_df=df_base,
                    model=model,
                    geojson_data=geojson_data,
                )
                st.success(
                    f"✅ Ingested & harmonized **{diag['rows_ingested']} districts** across **{diag['states_covered']} states/UTs** "
                    f"from `{diag['filename']}` ({diag['target_derivation']})."
                )
                st.markdown(
                    f"""
                    <div class="kpi-grid">
                        <div class="kpi-card">
                            <div class="kpi-label">Rows Ingested</div>
                            <div class="kpi-value">{diag['rows_ingested']}</div>
                            <div class="kpi-sub">Across {diag['states_covered']} States/UTs</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Mapped Schema Columns</div>
                            <div class="kpi-value">{diag['mapped_columns']}</div>
                            <div class="kpi-sub">Imputed: {diag['imputed_features']}</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">ML Batch Inference</div>
                            <div class="kpi-value">100% Complete</div>
                            <div class="kpi-sub">Random Forest Classifier</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.dataframe(
                    harmonized_df[
                        [
                            "STATE",
                            "DISTRICT",
                            TARGET_COLUMN,
                            "ML_Predicted_Risk",
                            "ML_Confidence_pct",
                            STAGE_COLUMN,
                            "Rainfall_mm",
                            "Extraction_Irrigation_ham",
                            "Extraction_Domestic_ham",
                        ]
                    ].head(50),
                    hide_index=True,
                    width="stretch",
                )

                if st.button(
                    f"✅ Activate Uploaded Dataset ({len(harmonized_df)} Districts) Across Entire Portal",
                    type="primary",
                    width="stretch",
                ):
                    st.session_state["active_df"] = harmonized_df
                    st.session_state["active_dataset_label"] = f"Custom Upload: {uploaded_file.name} ({len(harmonized_df)} Districts)"
                    st.rerun()

            except Exception as up_err:
                st.error(f"**Could not parse uploaded dataset:** {up_err}")

st.divider()
st.caption(
    "INGRES Groundwater Extraction Risk Portal · Data sourced from Central Ground Water Board (CGWB), "
    "Government of India under NDSAP · Built with scikit-learn, Plotly & Streamlit."
)
