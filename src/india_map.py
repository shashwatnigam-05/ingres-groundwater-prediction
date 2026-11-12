"""
Interactive Political & District Region Groundwater Risk Map of India.

Key behaviors:
  1. Colors are applied ONLY to the specific district regions present in the dataset
     (and matching the active search/filter). Places NOT in the dataset have NO color
     fill (transparent/white over the political map with subtle grey region outlines).
  2. Every dataset region has a crisp, distinct region boundary (`#1C1917` border) so
     individual districts are clearly separated and never merge into a whole-state blob.
  3. Clicking any region on the map triggers an interactive Region Information Pop-Up
     via `customdata` + Streamlit `on_select="rerun"`.
  4. Risk colors strictly follow:
       - Safe:           Blue   (#2563EB)
       - Semi-Critical:  Yellow (#EAB308)
       - Critical:       Orange (#F97316)
       - Over-Exploited: Red    (#DC2626)
       - No Data:        Uncolored / Transparent Grey outline (#F9FAFB)
"""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.preprocessing import RISK_CATEGORIES, STAGE_COLUMN, TARGET_COLUMN

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
DISTRICTS_GEOJSON_PATH = PROJECT_ROOT / "data" / "india_districts.geojson"

RISK_COLORS = {
    "Safe": "#2563EB",           # Blue
    "Semi-Critical": "#EAB308",  # Yellow
    "Critical": "#F97316",       # Orange
    "Over-Exploited": "#DC2626", # Red
    "No Data": "#E5E7EB",        # Unrecorded / No Info
}

RISK_BADGE_THEME = {
    "Safe": ("#DBEAFE", "#1E40AF", "#2563EB", "Safe (<= 70% extraction)"),
    "Semi-Critical": ("#FEF9C3", "#854D0E", "#EAB308", "Semi-Critical (70% - 90% extraction)"),
    "Critical": ("#FFEDD5", "#9A3412", "#F97316", "Critical (90% - 100% extraction)"),
    "Over-Exploited": ("#FEE2E2", "#991B1B", "#DC2626", "Over-Exploited (> 100% extraction)"),
    "No Data": ("#F3F4F6", "#4B5563", "#9CA3AF", "No Information in Dataset"),
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower().strip())


STATE_ALIAS = {
    "andamanandnicobarislands": "andamanandnicobarislands",
    "dadraandnagarhaveli": "dadraandnagarhavelianddamananddiu",
    "damananddiu": "dadraandnagarhavelianddamananddiu",
    "lakshdweep": "lakshadweep",
    "tamilnadu": "tamilnadu",
}

DISTRICT_ALIAS = {
    "nandmandaman": "northandmiddleandaman",
    "nicobar": "nicobars",
    "ananthapuramu": "anantapur",
    "sripottisriramulunellore": "spsnellore",
    "ntr": "krishna",
    "konaseema": "eastgodavari",
    "kakinada": "eastgodavari",
    "eluru": "westgodavari",
    "bapatla": "guntur",
    "palnadu": "guntur",
    "annamayya": "ysrkadapa",
    "tirupathi": "chittoor",
    "nandyal": "kurnool",
    "srisathyasai": "anantapur",
    "anakapalli": "visakhapatnam",
    "allurisitharamaraju": "visakhapatnam",
    "parvathipurammanyam": "vizianagaram",
    "dibangvalley": "upperdibangvalley",
    "kamrupm": "kamrupmetropolitan",
    "sibsagar": "sivasagar",
    "purnea": "purnia",
    "bemetara": "bametara",
    "dantewada": "dakshinbastardantewada",
    "kabirdham": "kabeerdham",
    "kanker": "uttarbastarkanker",
    "korea": "koriya",
    "dadranagarhaveli": "dadraandnagarhaveli",
    "goanorth": "northgoa",
    "goasouth": "southgoa",
    "arvalli": "aravalli",
    "chhotaudepur": "chhotaudaipur",
    "kachchh": "kutch",
    "ranaandkutch": "kutch",
    "mahesana": "mehsana",
    "gurgaon": "gurugram",
    "mewat": "nuh",
    "bls": "bilaspur",
    "chm": "chamba",
    "hmp": "hamirpur",
    "kin": "kinnaur",
    "kng": "kangra",
    "kul": "kullu",
    "las": "lahaulandspiti",
    "mnd": "mandi",
    "shm": "shimla",
    "sln": "solan",
    "srm": "sirmaur",
    "unavalleybeascatchment": "una",
    "unavalleysutlejcatchment": "una",
    "dharamshalapalampurvalley": "kangra",
    "nurpurindauravalley": "kangra",
    "chauntravalley": "mandi",
    "nalagarhvalley": "solan",
    "poantavalley": "sirmaur",
    "barmulla": "baramulla",
    "kupwarar": "kupwara",
    "poonch": "punch",
    "shopian": "shopiyan",
    "srinagarhillyarea": "srinagar",
    "bagalkot": "bagalkote",
    "bengalurusouth": "bengaluruurban",
    "kalburgi": "kalaburagi",
    "kolara": "kolar",
    "vijayanagara": "ballari",
    "kasargod": "kasaragod",
    "kozhikkode": "kozhikode",
    "amini": "lakshadweep",
    "androth": "lakshadweep",
    "kavaratti": "lakshadweep",
    "kiltan": "lakshadweep",
    "minicoy": "lakshadweep",
    "maihar": "satna",
    "mauganj": "rewa",
    "pandhurna": "chhindwara",
    "ahilyanagar": "ahmednagar",
    "chsambhajinagar": "aurangabad",
    "dharashiv": "osmanabad",
    "gondiya": "gondia",
    "mumbaisuburban": "mumbai",
    "churachanpur": "churachandpur",
    "bolangir": "balangir",
    "keonjhar": "kendujhar",
    "khurda": "khordha",
    "firozpur": "ferozepur",
    "malerkotla": "sangrur",
    "muktsar": "srimuktsarsahib",
    "sbsnagar": "shahidbhagatsinghnagar",
    "mohali": "sasnagar",
    "chittaurgarh": "chittorgarh",
    "dhaulpur": "dholpur",
    "jalor": "jalore",
    "gangtok": "eastsikkim",
    "pakyong": "eastsikkim",
    "gyalsingh": "westsikkim",
    "soreng": "westsikkim",
    "mangan": "northsikkim",
    "namchi": "southsikkim",
    "kallakurichchi": "kallakurichi",
    "kanniyakumari": "kanyakumari",
    "mayiladuthurai": "nagapattinam",
    "sivagangai": "sivaganga",
    "thenilgiris": "nilgiris",
    "thoothukudi": "thoothukkudi",
    "tiruvallur": "thiruvallur",
    "villupuram": "viluppuram",
    "hanumakonda": "warangalurban",
    "warangal": "warangalrural",
    "komarambheemasifabad": "komarambheem",
    "mulug": "mulugu",
    "peddapalle": "peddapalli",
    "rajannasiricilla": "rajannasircilla",
    "sepahijala": "sipahijala",
    "unakoti": "unokoti",
    "bagpat": "baghpat",
    "bulandshahar": "bulandshahr",
    "gbnagar": "gautambuddhanagar",
    "mahrajganj": "maharajganj",
    "maunathbhanjan": "mau",
    "raibareli": "raebareli",
    "santravidasnagar": "bhadohi",
    "allahabad": "prayagraj",
    "faizabad": "ayodhya",
    "darjiling": "darjeeling",
    "haora": "howrah",
    "hugli": "hooghly",
    "kochbihar": "coochbehar",
    "kolkatta": "kolkata",
    "paschimbarddhaman": "paschimbardhaman",
    "purbabarddhaman": "purbabardhaman",
    "puruliya": "purulia",
    "newdelhi": "delhi",
    "olddelhi": "delhi",
    "central": "delhi",
    "centralnorth": "delhi",
    "east": "delhi",
    "north": "delhi",
    "northeast": "delhi",
    "northwest": "delhi",
    "outernorth": "delhi",
    "south": "delhi",
    "southeast": "delhi",
    "southwest": "delhi",
}


def _iter_coords(geometry: dict):
    gtype = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if gtype == "Polygon":
        for ring in coords:
            for pt in ring:
                yield pt[0], pt[1]
    elif gtype == "MultiPolygon":
        for poly in coords:
            for ring in poly:
                for pt in ring:
                    yield pt[0], pt[1]


def load_india_geojson() -> dict:
    with open(DISTRICTS_GEOJSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    for feat in data.get("features", []):
        props = feat.setdefault("properties", {})
        st_nm = str(props.get("st_nm", "")).strip()
        dist_nm = str(props.get("district", "")).strip()
        geo_id = f"{st_nm}::{dist_nm}"
        props["GEO_ID"] = geo_id

        pts = list(_iter_coords(feat.get("geometry", {})))
        if pts:
            lons = [p[0] for p in pts]
            lats = [p[1] for p in pts]
            props["lat"] = round((min(lats) + max(lats)) / 2.0, 4)
            props["lon"] = round((min(lons) + max(lons)) / 2.0, 4)
            props["span"] = round(max(max(lats) - min(lats), max(lons) - min(lons), 0.25), 4)
        else:
            props["lat"], props["lon"], props["span"] = 22.8, 79.5, 1.0

    return data


def _build_geojson_lookup(geojson_data: dict):
    by_state_dist = {}
    by_dist_only = {}
    meta_by_id = {}
    state_bounds = {}

    for feat in geojson_data.get("features", []):
        p = feat["properties"]
        gid = p["GEO_ID"]
        st_nm = p.get("st_nm", "")
        dist_nm = p.get("district", "")
        st_k = _norm(st_nm)
        d_k = _norm(dist_nm)

        by_state_dist[(st_k, d_k)] = gid
        by_dist_only.setdefault(d_k, gid)
        meta_by_id[gid] = p

        sb = state_bounds.setdefault(st_k, {"lats": [], "lons": []})
        sb["lats"].append(p["lat"])
        sb["lons"].append(p["lon"])

    return by_state_dist, by_dist_only, meta_by_id, state_bounds


def resolve_ingres_to_geo_id(state_str: str, dist_str: str, by_state_dist: dict, by_dist_only: dict) -> str:
    """
    Strictly resolve an INGRES (STATE, DISTRICT) pair to its GeoJSON district polygon
    within the SAME state so a district name never accidentally matches another state.
    """
    st_k = STATE_ALIAS.get(_norm(state_str), _norm(state_str))
    d_k = _norm(dist_str)
    d_mapped = DISTRICT_ALIAS.get(d_k, d_k)

    if (st_k, d_k) in by_state_dist:
        return by_state_dist[(st_k, d_k)]
    if (st_k, d_mapped) in by_state_dist:
        return by_state_dist[(st_k, d_mapped)]
    return ""


def attach_district_coordinates(df: pd.DataFrame, geojson_data: dict) -> pd.DataFrame:
    by_state_dist, by_dist_only, meta_by_id, state_bounds = _build_geojson_lookup(geojson_data)
    out = df.copy()

    geo_ids, lats, lons = [], [], []
    for _, r in out.iterrows():
        gid = resolve_ingres_to_geo_id(r["STATE"], r["DISTRICT"], by_state_dist, by_dist_only)
        geo_ids.append(gid)
        if gid and gid in meta_by_id:
            lats.append(meta_by_id[gid]["lat"])
            lons.append(meta_by_id[gid]["lon"])
        else:
            st_k = STATE_ALIAS.get(_norm(r["STATE"]), _norm(r["STATE"]))
            sb = state_bounds.get(st_k)
            if sb and sb["lats"]:
                lats.append(float(np.mean(sb["lats"])))
                lons.append(float(np.mean(sb["lons"])))
            else:
                lats.append(22.8)
                lons.append(79.5)

    out["GEO_ID"] = geo_ids
    out["LAT"] = lats
    out["LON"] = lons
    return out


def build_state_summary(df: pd.DataFrame, geojson_data: dict = None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[
            "ST_NM", "Risk_Category", "Avg_Stage_pct", "District_Count",
            "Over_Exploited_Count", "Critical_Count", "Semi_Critical_Count", "Safe_Count"
        ])

    rows = []
    for st_name, grp in df.groupby("STATE", sort=True):
        vc = grp[TARGET_COLUMN].value_counts()
        avg_stage = float(grp[STAGE_COLUMN].mean())
        if avg_stage <= 70.0:
            cat = "Safe"
        elif avg_stage <= 90.0:
            cat = "Semi-Critical"
        elif avg_stage <= 100.0:
            cat = "Critical"
        else:
            cat = "Over-Exploited"

        rows.append({
            "ST_NM": st_name,
            "Risk_Category": cat,
            "Avg_Stage_pct": round(avg_stage, 1),
            "District_Count": int(len(grp)),
            "Over_Exploited_Count": int(vc.get("Over-Exploited", 0)),
            "Critical_Count": int(vc.get("Critical", 0)),
            "Semi_Critical_Count": int(vc.get("Semi-Critical", 0)),
            "Safe_Count": int(vc.get("Safe", 0)),
        })
    return pd.DataFrame(rows)


def build_india_risk_map(
    df: pd.DataFrame,
    geojson_data: dict,
    selected_state: str = None,
    selected_district: str = None,
    map_style: str = "open-street-map",
    fill_opacity: float = 0.48,
    only_color_selected: bool = False,
) -> go.Figure:
    """
    Build an interactive Political & District Region Map of India:
      - ONLY regions present in `df` (and matching `selected_district` when
        `only_color_selected=True`) are colored by their CGWB category:
          * Safe:           Blue   (#2563EB)
          * Semi-Critical:  Yellow (#EAB308)
          * Critical:       Orange (#F97316)
          * Over-Exploited: Red    (#DC2626)
      - Every colored region has a distinct dark region boundary (`width=1.8`) so
        adjacent districts never blend into a single whole-state color block.
      - Places NOT in the dataset (or outside the selection) are rendered with a
        near-transparent grey/white fill (`opacity=0.12`) so the political map underneath
        stays crisp and uncolored.
      - Clicking ANY region on the map returns its `GEO_ID` and `DISTRICT` in
        `customdata` so Streamlit pops up the full Region Information card!
    """
    df_coords = attach_district_coordinates(df, geojson_data)
    _, _, meta_by_id, state_bounds = _build_geojson_lookup(geojson_data)

    # Filter which dataset rows get colored on the map
    active_df = df_coords
    if only_color_selected and selected_district:
        active_df = df_coords[
            df_coords["DISTRICT"].str.lower().str.strip() == selected_district.strip().lower()
        ]
        if selected_state:
            active_df = active_df[
                active_df["STATE"].str.lower().str.strip() == selected_state.strip().lower()
            ]
    elif only_color_selected and selected_state:
        active_df = df_coords[
            df_coords["STATE"].str.lower().str.strip() == selected_state.strip().lower()
        ]

    records_by_gid = {}
    for _, r in active_df.iterrows():
        gid = r["GEO_ID"]
        if gid:
            records_by_gid.setdefault(gid, []).append(r)

    all_geo_ids = [f["properties"]["GEO_ID"] for f in geojson_data.get("features", [])]

    poly_rows = []
    for gid in all_geo_ids:
        meta = meta_by_id[gid]
        st_nm = meta.get("st_nm", "")
        dist_nm = meta.get("district", "")
        matched_list = records_by_gid.get(gid, [])

        if not matched_list:
            poly_rows.append({
                "GEO_ID": gid,
                "DISTRICT": dist_nm,
                "STATE": st_nm,
                "Risk_Category": "No Data",
                "Hover": (
                    f"<b>{dist_nm} ({st_nm})</b><br>"
                    f"Status: <b>Not in Dataset / Uncolored Region</b><br>"
                    f"<i>Click any colored region to open its CGWB groundwater profile</i>"
                ),
            })
        else:
            chosen = matched_list[0]
            if selected_district:
                for cand in matched_list:
                    if str(cand["DISTRICT"]).lower().strip() == selected_district.lower().strip():
                        chosen = cand
                        break
            cat = str(chosen[TARGET_COLUMN])
            stage_val = float(chosen[STAGE_COLUMN])
            rain_val = float(chosen["Rainfall_mm"])
            net_val = float(chosen["Net_GW_Availability_Future_Use_ham"])
            poly_rows.append({
                "GEO_ID": gid,
                "DISTRICT": str(chosen["DISTRICT"]),
                "STATE": str(chosen["STATE"]),
                "Risk_Category": cat,
                "Hover": (
                    f"<b>{chosen['DISTRICT']} Region ({chosen['STATE']})</b><br>"
                    f"CGWB Category: <b>{cat}</b> ({stage_val:.1f}% extraction)<br>"
                    f"Annual Rainfall: {rain_val:,.0f} mm<br>"
                    f"Net Future Availability: {net_val:,.0f} ham<br>"
                    f"<b>👉 Click this region on the map to pop up full details</b>"
                ),
            })

    poly_df = pd.DataFrame(poly_rows)
    fig = go.Figure()

    category_order = ["Safe", "Semi-Critical", "Critical", "Over-Exploited", "No Data"]
    for idx, cat in enumerate(category_order):
        sub_p = poly_df[poly_df["Risk_Category"] == cat]
        color = RISK_COLORS[cat]
        legend_name = "No Dataset Info (Grey/White)" if cat == "No Data" else f"{cat}"

        # Unrecorded regions stay nearly transparent so they never look falsely colored;
        # dataset regions get distinct region boundary borders (width=1.8) so every
        # individual district polygon is clearly delineated!
        if cat == "No Data":
            layer_opacity = 0.14
            line_width = 0.7
            line_color = "#9CA3AF"
        else:
            layer_opacity = fill_opacity
            line_width = 1.8
            line_color = "#1C1917"

        if sub_p.empty:
            fig.add_trace(
                go.Scattermap(
                    lon=[None],
                    lat=[None],
                    mode="markers",
                    marker=dict(size=12, color=color),
                    name=legend_name,
                    showlegend=True,
                )
            )
            continue

        custom_payload = np.stack([sub_p["DISTRICT"].values, sub_p["STATE"].values, sub_p["GEO_ID"].values], axis=-1)

        fig.add_trace(
            go.Choroplethmap(
                geojson=geojson_data,
                featureidkey="properties.GEO_ID",
                locations=sub_p["GEO_ID"],
                z=[idx] * len(sub_p),
                colorscale=[[0, color], [1, color]],
                showscale=False,
                name=legend_name,
                showlegend=True,
                text=sub_p["Hover"],
                hoverinfo="text",
                customdata=custom_payload,
                marker=dict(
                    opacity=layer_opacity,
                    line=dict(color=line_color, width=line_width),
                ),
            )
        )

    # Determine zoom & center on the political map
    center_lat, center_lon, zoom_level = 22.6, 79.8, 4.0
    highlighted_row = None

    if selected_district and not df_coords.empty:
        m = df_coords[df_coords["DISTRICT"].str.lower().str.strip() == selected_district.strip().lower()]
        if selected_state:
            m_st = m[m["STATE"].str.lower().str.strip() == selected_state.strip().lower()]
            if not m_st.empty:
                m = m_st
        if not m.empty:
            highlighted_row = m.iloc[0]
            center_lat = float(highlighted_row["LAT"])
            center_lon = float(highlighted_row["LON"])
            zoom_level = 9.0
    elif selected_state:
        st_k = STATE_ALIAS.get(_norm(selected_state), _norm(selected_state))
        sb = state_bounds.get(st_k)
        if sb and sb["lats"]:
            center_lat = float(np.mean(sb["lats"]))
            center_lon = float(np.mean(sb["lons"]))
            span = max(max(sb["lats"]) - min(sb["lats"]), max(sb["lons"]) - min(sb["lons"]), 1.0)
            zoom_level = float(np.clip(8.2 - np.log2(max(span, 0.8)), 5.2, 8.8))

    # Highlight the selected region's exact boundary with a bold 3.5px outline + city marker
    if highlighted_row is not None and highlighted_row["GEO_ID"]:
        h_gid = highlighted_row["GEO_ID"]
        h_cat = str(highlighted_row[TARGET_COLUMN])
        h_color = RISK_COLORS.get(h_cat, "#1C1917")

        fig.add_trace(
            go.Choroplethmap(
                geojson=geojson_data,
                featureidkey="properties.GEO_ID",
                locations=[h_gid],
                z=[1],
                colorscale=[[0, h_color], [1, h_color]],
                showscale=False,
                name=f"Selected Region: {highlighted_row['DISTRICT']}",
                showlegend=True,
                hoverinfo="skip",
                customdata=[[str(highlighted_row["DISTRICT"]), str(highlighted_row["STATE"]), h_gid]],
                marker=dict(
                    opacity=0.62,
                    line=dict(color="#1C1917", width=3.5),
                ),
            )
        )

        fig.add_trace(
            go.Scattermap(
                lon=[highlighted_row["LON"]],
                lat=[highlighted_row["LAT"]],
                mode="markers+text",
                text=[f"  {highlighted_row['DISTRICT']} ({h_cat})"],
                textposition="top right",
                textfont=dict(size=14, color="#1C1917", family="Arial Black"),
                customdata=[[str(highlighted_row["DISTRICT"]), str(highlighted_row["STATE"]), h_gid]],
                hoverinfo="text",
                hovertext=[
                    f"<b>SELECTED REGION: {highlighted_row['DISTRICT']}, {highlighted_row['STATE']}</b><br>"
                    f"CGWB Status: <b>{h_cat}</b> ({highlighted_row[STAGE_COLUMN]:.1f}% extraction stage)<br>"
                    f"Rainfall: {highlighted_row['Rainfall_mm']:,.0f} mm<br>"
                    f"Net Future Availability: {highlighted_row['Net_GW_Availability_Future_Use_ham']:,.0f} ham"
                ],
                name=f"Pin: {highlighted_row['DISTRICT']}",
                showlegend=False,
                marker=dict(size=15, color=h_color),
            )
        )

    fig.update_layout(
        map=dict(
            style=map_style,
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom_level,
        ),
        clickmode="event+select",
        margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="#FAF8F5",
        plot_bgcolor="#FAF8F5",
        height=620,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(250, 248, 245, 0.94)",
            bordercolor="#DDD7CD",
            borderwidth=1,
            font=dict(size=12, color="#1C1917"),
            title=dict(text="Region Risk Key: ", font=dict(size=12, color="#1C1917")),
        ),
        hoverlabel=dict(
            bgcolor="#1C1917",
            font_size=12,
            font_family="sans-serif",
            font_color="#FAF8F5",
        ),
    )
    return fig
