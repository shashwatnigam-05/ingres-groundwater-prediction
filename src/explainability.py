"""
INGRES Groundwater Portal — Explainable AI (XAI) & Counterfactual Policy Optimizer.

Provides:
  1. Per-District Local Feature Attribution (`compute_local_feature_attribution`):
     Measures how each physical and sectoral feature pushes the Random Forest model's
     probability toward the district's predicted risk category compared against the
     national "Safe" district benchmark.
  2. Automated Counterfactual "Path-to-Safe" Policy Optimizer (`optimize_path_to_safe`):
     Computes the minimum actionable reduction in irrigation/sectoral extraction or
     managed aquifer recharge expansion required to transition an Over-Exploited,
     Critical, or Semi-Critical district into a safer sustainability tier.
  3. Executive District Policy Brief Generator (`generate_district_policy_brief_md`):
     Produces a structured, downloadable policy report for any Indian district.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.preprocessing import (
    NUMERICAL_FEATURES,
    STAGE_COLUMN,
    TARGET_COLUMN,
    stage_to_risk_category,
)

FEATURE_LABELS: Dict[str, Tuple[str, str]] = {
    "Rainfall_mm": ("Annual Rainfall", "mm"),
    "Recharge_Worthy_Area_Command_ha": ("Command Recharge Area", "ha"),
    "Recharge_Worthy_Area_Total_ha": ("Total Recharge-Worthy Area", "ha"),
    "Hilly_Area_ha": ("Hilly / Non-Recharge Area", "ha"),
    "Total_Geographical_Area_ha": ("Total Geographical Area", "ha"),
    "Extraction_Domestic_ham": ("Domestic Extraction", "ham"),
    "Extraction_Industrial_ham": ("Industrial Extraction", "ham"),
    "Extraction_Irrigation_ham": ("Irrigation Extraction", "ham"),
    "Allocation_Domestic_2025_ham": ("2025 Domestic Allocation", "ham"),
}


@dataclass
class PolicyPathway:
    """Actionable policy intervention pathway computed by the counterfactual optimizer."""
    pathway_name: str
    lever_description: str
    required_change_pct: float
    volume_saved_or_added_ham: float
    resulting_stage_pct: float
    resulting_cgwb_tier: str
    resulting_ml_tier: str
    resulting_ml_confidence_pct: float
    feasible: bool


def compute_local_feature_attribution(
    row: pd.Series,
    df_reference: pd.DataFrame,
    model,
) -> Tuple[pd.DataFrame, str, float]:
    """
    Compute per-district local feature attributions using counterfactual baseline replacement
    against the median profile of 'Safe' districts in the dataset.

    For each numerical feature i, measures:
        attribution_i = P(y = pred_class | x_district) - P(y = pred_class | x_district with feature i = Safe_Median_i)

    Positive attribution (+% pts) means the district's value for that feature actively pushes
    the model toward the predicted class; negative (-% pts) means it counteracts that class.
    """
    safe_df = df_reference[df_reference[TARGET_COLUMN] == "Safe"]
    if safe_df.empty:
        safe_df = df_reference

    safe_medians = {col: float(safe_df[col].median()) for col in NUMERICAL_FEATURES}

    base_payload = {col: float(row[col]) for col in NUMERICAL_FEATURES}
    base_payload["STATE"] = str(row["STATE"])
    base_input_df = pd.DataFrame([base_payload])

    pred_class = str(model.predict(base_input_df)[0])
    classes = list(model.classes_)
    pred_idx = classes.index(pred_class)
    base_probs = model.predict_proba(base_input_df)[0]
    base_target_prob = float(base_probs[pred_idx])

    # Build batch of single-feature replacements for fast single-call inference
    perturbed_rows = []
    for col in NUMERICAL_FEATURES:
        mod = base_payload.copy()
        mod[col] = safe_medians[col]
        perturbed_rows.append(mod)

    perturbed_df = pd.DataFrame(perturbed_rows)
    perturbed_probs = model.predict_proba(perturbed_df)[:, pred_idx]

    records = []
    for i, col in enumerate(NUMERICAL_FEATURES):
        label, unit = FEATURE_LABELS.get(col, (col, ""))
        dist_val = base_payload[col]
        bench_val = safe_medians[col]
        # Probability contribution in percentage points
        delta_pct_pts = (base_target_prob - float(perturbed_probs[i])) * 100.0

        if bench_val > 0:
            ratio_vs_safe = ((dist_val - bench_val) / bench_val) * 100.0
            comparison_str = f"{ratio_vs_safe:+.0f}% vs Safe median"
        else:
            comparison_str = "At baseline"

        if delta_pct_pts >= 1.5:
            effect_desc = f"Drives {pred_class} (+{delta_pct_pts:.1f}% pts)"
        elif delta_pct_pts <= -1.5:
            effect_desc = f"Buffers against {pred_class} ({delta_pct_pts:.1f}% pts)"
        else:
            effect_desc = f"Neutral impact ({delta_pct_pts:+.1f}% pts)"

        records.append({
            "Feature_Key": col,
            "Feature": f"{label} ({unit})",
            "District Value": round(dist_val, 1),
            "Safe Benchmark": round(bench_val, 1),
            "Comparison": comparison_str,
            "Impact_Pct_Pts": round(delta_pct_pts, 2),
            "Explanation": effect_desc,
        })

    attr_df = pd.DataFrame(records).sort_values(
        by="Impact_Pct_Pts", key=lambda s: s.abs(), ascending=False
    ).reset_index(drop=True)

    return attr_df, pred_class, round(base_target_prob * 100.0, 1)


def build_local_explanation_chart(attr_df: pd.DataFrame, district_name: str, pred_class: str) -> go.Figure:
    """Build a horizontal waterfall/bar chart of per-district local feature attributions."""
    plot_df = attr_df.iloc[:8].iloc[::-1].copy()
    colors = [
        "#DC2626" if (val > 0 and pred_class != "Safe")
        else ("#2563EB" if (val > 0 and pred_class == "Safe") else "#2D6A4F")
        for val in plot_df["Impact_Pct_Pts"]
    ]

    fig = go.Figure(
        go.Bar(
            x=plot_df["Impact_Pct_Pts"],
            y=plot_df["Feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}% pts" for v in plot_df["Impact_Pct_Pts"]],
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Impact on %{customdata[2]} probability: <b>%{x:+.2f}% pts</b><br>"
                "District Value: %{customdata[0]:,.1f} | Safe Median: %{customdata[1]:,.1f}<extra></extra>"
            ),
            customdata=np.stack(
                [
                    plot_df["District Value"],
                    plot_df["Safe Benchmark"],
                    [pred_class] * len(plot_df),
                ],
                axis=-1,
            ),
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Local Explainable AI (XAI): Why {district_name} is Classified as '{pred_class}'",
            font=dict(size=14, color="#1C1917"),
        ),
        xaxis_title="Marginal Probability Contribution (Percentage Points vs. Safe Median)",
        yaxis_title="",
        paper_bgcolor="#FAF8F5",
        plot_bgcolor="#F2EFE9",
        font=dict(color="#1C1917", size=12),
        height=310,
        margin=dict(l=10, r=55, t=42, b=35),
        xaxis=dict(zeroline=True, zerolinewidth=1.5, zerolinecolor="#57534E"),
    )
    return fig


def optimize_path_to_safe(
    row: pd.Series,
    model,
    target_stage_pct: float = 70.0,
) -> List[PolicyPathway]:
    """
    Compute three concrete counterfactual policy pathways to transition a stressed district
    to 'Safe' (<= 70% extraction stage and/or Safe ML classification):
      1. Pathway 1: Precision Irrigation Demand Reduction (Drip/Sprinkler & Crop Shift)
      2. Pathway 2: Comprehensive Sectoral Extraction Cap (Irrigation + Industrial + Domestic)
      3. Pathway 3: Integrated Supply + Demand (25% Managed Aquifer Recharge Boost + Irrigation Cut)
    """
    base_stage = float(row.get(STAGE_COLUMN, 0.0))
    extractable = max(float(row.get("Annual_Extractable_Ground_Water_Resource_ham", 1.0)), 1.0)
    irr_ext = float(row.get("Extraction_Irrigation_ham", 0.0))
    dom_ext = float(row.get("Extraction_Domestic_ham", 0.0))
    ind_ext = float(row.get("Extraction_Industrial_ham", 0.0))
    total_ext = max(float(row.get("Total_Ground_Water_Extraction_ham", irr_ext + dom_ext + ind_ext)), 1.0)

    base_payload = {col: float(row[col]) for col in NUMERICAL_FEATURES}
    base_payload["STATE"] = str(row["STATE"])

    # If already Safe, return maintenance pathways
    if base_stage <= target_stage_pct:
        base_df = pd.DataFrame([base_payload])
        ml_pred = str(model.predict(base_df)[0])
        ml_conf = float(model.predict_proba(base_df).max() * 100.0)
        return [
            PolicyPathway(
                pathway_name="Pathway 1 — Sustainable Extraction Maintenance",
                lever_description="District is already within the Safe extraction threshold (<= 70%). Maintain current recharge & draft balance.",
                required_change_pct=0.0,
                volume_saved_or_added_ham=0.0,
                resulting_stage_pct=round(base_stage, 1),
                resulting_cgwb_tier="Safe",
                resulting_ml_tier=ml_pred,
                resulting_ml_confidence_pct=round(ml_conf, 1),
                feasible=True,
            )
        ]

    target_total_extraction = (target_stage_pct / 100.0) * extractable
    required_total_reduction_ham = max(total_ext - target_total_extraction, 0.0)

    pathways: List[PolicyPathway] = []

    # --- Pathway 1: Irrigation-Only Reduction (Grid search 5% to 95%) ---
    best_irr_pct = None
    best_irr_row = None
    for pct in range(5, 96, 5):
        frac = pct / 100.0
        new_irr = irr_ext * (1.0 - frac)
        new_tot = new_irr + dom_ext + ind_ext
        new_stg = (new_tot / extractable) * 100.0
        cand = base_payload.copy()
        cand["Extraction_Irrigation_ham"] = new_irr
        cand_df = pd.DataFrame([cand])
        ml_t = str(model.predict(cand_df)[0])
        ml_c = float(model.predict_proba(cand_df).max() * 100.0)
        if new_stg <= target_stage_pct or ml_t == "Safe":
            best_irr_pct = float(pct)
            best_irr_row = (new_irr, new_stg, ml_t, ml_c)
            break

    if best_irr_pct is not None and best_irr_row is not None:
        new_irr, new_stg, ml_t, ml_c = best_irr_row
        saved_ham = irr_ext - new_irr
        cgwb_t = str(stage_to_risk_category(pd.Series([new_stg])).iloc[0])
        pathways.append(
            PolicyPathway(
                pathway_name="Pathway 1 — Precision Irrigation Reform (Drip/Sprinkler)",
                lever_description=f"Reduce agricultural irrigation draft by {best_irr_pct:.0f}% ({saved_ham:,.0f} ham/yr saved)",
                required_change_pct=-best_irr_pct,
                volume_saved_or_added_ham=round(saved_ham, 1),
                resulting_stage_pct=round(new_stg, 1),
                resulting_cgwb_tier=cgwb_t,
                resulting_ml_tier=ml_t,
                resulting_ml_confidence_pct=round(ml_c, 1),
                feasible=best_irr_pct <= 60.0,
            )
        )
    else:
        # Even 95% irrigation cut isn't enough alone (urban/domestic-heavy district like New Delhi/Chennai)
        new_irr = irr_ext * 0.10
        new_tot = new_irr + dom_ext + ind_ext
        new_stg = (new_tot / extractable) * 100.0
        cand = base_payload.copy()
        cand["Extraction_Irrigation_ham"] = new_irr
        cand_df = pd.DataFrame([cand])
        ml_t = str(model.predict(cand_df)[0])
        ml_c = float(model.predict_proba(cand_df).max() * 100.0)
        cgwb_t = str(stage_to_risk_category(pd.Series([new_stg])).iloc[0])
        pathways.append(
            PolicyPathway(
                pathway_name="Pathway 1 — Agricultural Draft Cap (90% Cut)",
                lever_description="District extraction is heavily urban/domestic; irrigation cuts alone must be paired with domestic/industrial recycling.",
                required_change_pct=-90.0,
                volume_saved_or_added_ham=round(irr_ext * 0.90, 1),
                resulting_stage_pct=round(new_stg, 1),
                resulting_cgwb_tier=cgwb_t,
                resulting_ml_tier=ml_t,
                resulting_ml_confidence_pct=round(ml_c, 1),
                feasible=False,
            )
        )

    # --- Pathway 2: Comprehensive All-Sector Demand Cap (Irrigation + Industrial + Domestic) ---
    all_sector_cut_pct = min(max((required_total_reduction_ham / total_ext) * 100.0, 5.0), 92.0)
    scale_f = 1.0 - (all_sector_cut_pct / 100.0)
    cand2 = base_payload.copy()
    cand2["Extraction_Irrigation_ham"] = irr_ext * scale_f
    cand2["Extraction_Domestic_ham"] = dom_ext * scale_f
    cand2["Extraction_Industrial_ham"] = ind_ext * scale_f
    cand2["Allocation_Domestic_2025_ham"] = float(row.get("Allocation_Domestic_2025_ham", dom_ext)) * scale_f
    cand2_df = pd.DataFrame([cand2])
    ml_t2 = str(model.predict(cand2_df)[0])
    ml_c2 = float(model.predict_proba(cand2_df).max() * 100.0)
    new_stg2 = base_stage * scale_f
    cgwb_t2 = str(stage_to_risk_category(pd.Series([new_stg2])).iloc[0])
    pathways.append(
        PolicyPathway(
            pathway_name="Pathway 2 — Multi-Sector Extraction Cap (All Sectors)",
            lever_description=f"Uniform {all_sector_cut_pct:.1f}% reduction across Irrigation, Domestic & Industrial groundwater draft",
            required_change_pct=-round(all_sector_cut_pct, 1),
            volume_saved_or_added_ham=round(total_ext * (all_sector_cut_pct / 100.0), 1),
            resulting_stage_pct=round(new_stg2, 1),
            resulting_cgwb_tier=cgwb_t2,
            resulting_ml_tier=ml_t2,
            resulting_ml_confidence_pct=round(ml_c2, 1),
            feasible=all_sector_cut_pct <= 50.0,
        )
    )

    # --- Pathway 3: Integrated Managed Aquifer Recharge (+25% Recharge) + Moderate Demand Cut ---
    boosted_extractable = extractable * 1.25
    target_ext_boosted = (target_stage_pct / 100.0) * boosted_extractable
    needed_cut_boosted_ham = max(total_ext - target_ext_boosted, 0.0)
    needed_cut_boosted_pct = min((needed_cut_boosted_ham / total_ext) * 100.0, 85.0)
    scale_f3 = 1.0 - (needed_cut_boosted_pct / 100.0)

    cand3 = base_payload.copy()
    cand3["Recharge_Worthy_Area_Command_ha"] = min(
        float(row.get("Recharge_Worthy_Area_Command_ha", 0.0)) * 1.25 + 5000.0,
        float(row.get("Recharge_Worthy_Area_Total_ha", 100000.0)),
    )
    cand3["Rainfall_mm"] = float(row.get("Rainfall_mm", 800.0)) * 1.15  # Effective infiltration boost
    cand3["Extraction_Irrigation_ham"] = irr_ext * scale_f3
    cand3["Extraction_Domestic_ham"] = dom_ext * scale_f3
    cand3["Extraction_Industrial_ham"] = ind_ext * scale_f3
    cand3_df = pd.DataFrame([cand3])
    ml_t3 = str(model.predict(cand3_df)[0])
    ml_c3 = float(model.predict_proba(cand3_df).max() * 100.0)
    new_stg3 = (total_ext * scale_f3 / boosted_extractable) * 100.0
    cgwb_t3 = str(stage_to_risk_category(pd.Series([new_stg3])).iloc[0])

    pathways.append(
        PolicyPathway(
            pathway_name="Pathway 3 — Integrated MAR Recharge (+25%) + Demand Moderation",
            lever_description=(
                f"Expand artificial recharge / percolation tanks by +25% (+{extractable * 0.25:,.0f} ham) "
                f"paired with a {needed_cut_boosted_pct:.1f}% draft reduction"
            ),
            required_change_pct=-round(needed_cut_boosted_pct, 1),
            volume_saved_or_added_ham=round((extractable * 0.25) + needed_cut_boosted_ham, 1),
            resulting_stage_pct=round(new_stg3, 1),
            resulting_cgwb_tier=cgwb_t3,
            resulting_ml_tier=ml_t3,
            resulting_ml_confidence_pct=round(ml_c3, 1),
            feasible=True,
        )
    )

    return pathways


def generate_district_policy_brief_md(
    row: pd.Series,
    attr_df: pd.DataFrame,
    pathways: List[PolicyPathway],
    pred_class: str,
    pred_conf_pct: float,
) -> str:
    """Generate a formatted Markdown Executive Policy Brief for 1-click download."""
    dist = str(row.get("DISTRICT", "Unknown"))
    state = str(row.get("STATE", "Unknown"))
    stage = float(row.get(STAGE_COLUMN, 0.0))
    cgwb_cat = str(row.get(TARGET_COLUMN, "Unknown"))
    lat = float(row.get("LAT", 0.0))
    lon = float(row.get("LON", 0.0))

    lines = [
        f"# CGWB INGRES Executive Groundwater Policy Brief: {dist}, {state}",
        "",
        f"- **Coordinates:** {lat:.4f}° N, {lon:.4f}° E",
        f"- **Official CGWB Extraction Stage:** {stage:.1f}% ({cgwb_cat})",
        f"- **Leakage-Free Random Forest Prediction:** {pred_class} ({pred_conf_pct:.1f}% confidence)",
        f"- **Annual Rainfall:** {float(row.get('Rainfall_mm', 0)):,.1f} mm",
        f"- **Annual Extractable Groundwater Resource:** {float(row.get('Annual_Extractable_Ground_Water_Resource_ham', 0)):,.1f} ham",
        f"- **Total Annual Groundwater Extraction:** {float(row.get('Total_Ground_Water_Extraction_ham', 0)):,.1f} ham",
        f"- **Net Availability for Future Use:** {float(row.get('Net_GW_Availability_Future_Use_ham', 0)):,.1f} ham",
        "",
        "## 1. Local Explainable AI (XAI) — Top Risk Drivers",
        "",
        "| Feature | District Value | National Safe Median | Marginal Impact (% pts) | Interpretation |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]

    for _, r in attr_df.head(6).iterrows():
        lines.append(
            f"| {r['Feature']} | {r['District Value']:,.1f} | {r['Safe Benchmark']:,.1f} | "
            f"{r['Impact_Pct_Pts']:+.2f}% pts | {r['Explanation']} |"
        )

    lines.extend([
        "",
        "## 2. Counterfactual 'Path-to-Safe' Policy Recommendations",
        "",
        "| Policy Pathway | Recommended Intervention | Target Stage (%) | Resulting CGWB Tier | Resulting ML Prediction |",
        "| :--- | :--- | ---: | :--- | :--- |",
    ])

    for p in pathways:
        lines.append(
            f"| **{p.pathway_name}** | {p.lever_description} | {p.resulting_stage_pct:.1f}% | "
            f"{p.resulting_cgwb_tier} | {p.resulting_ml_tier} ({p.resulting_ml_confidence_pct:.1f}%) |"
        )

    lines.extend([
        "",
        "---",
        "*Generated by the INGRES Groundwater Extraction Risk & Policy Portal (CGWB India Methodology).*",
    ])
    return "\n".join(lines)
