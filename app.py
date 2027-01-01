"""EnCode 2027 'Spend It Right' — Creator Budget Planner (Streamlit UI Round 2).

Follows AGENTS.md: white/light surface, teal accent (#0F766E), max 2 fonts,
no eyebrow/badge above headings, honest numbers, simulated pricing labelled.

Run:
    streamlit run app.py
"""
from __future__ import annotations

import html
import math

import altair as alt
import pandas as pd
import streamlit as st

from recommender import (
    TIER_CPM_INR,
    RecommenderArtifacts,
    fit_recommender,
    recommend,
    recommend_baseline_largest,
)

st.set_page_config(
    page_title="Spend It Right — Creator Budget Planner",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

GITHUB_URL = "https://github.com/reddyjagan233-prog/spend-it-right"
KAGGLE_URL = (
    "https://www.kaggle.com/datasets/bhavyadhingra00020/"
    "top-100-social-media-influencers-2024-countrywise"
)

GOAL_OPTIONS = [
    "Engagement (eng. / ₹)",
    "Balanced (reach + eng.)",
    "Awareness (reach / ₹)",
]
GOAL_MAP = {
    "Engagement (eng. / ₹)": "engagement",
    "Balanced (reach + eng.)": "balanced",
    "Awareness (reach / ₹)": "awareness",
}
CPM_OPTIONS = ["-50% (0.5×)", "Base (1.0×)", "+50% (1.5×)"]
CPM_MAP = {"-50% (0.5×)": 0.5, "Base (1.0×)": 1.0, "+50% (1.5×)": 1.5}
MIN_FOL_OPTIONS = [0, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000, 25_000_000]
MAX_TOTAL_OPTIONS = ["No limit", 1, 2, 3, 5, 8, 10, 15, 20]

# Preset definitions grounded strictly in existing India (excl. TikTok) niches.
PRESETS = [
    {
        "key": "preset_skincare",
        "label": "D2C skincare launch ₹4L",
        "budget_lakhs": 4,
        "goal_label": "Engagement (eng. / ₹)",
        "country": "India (excl. TikTok)",
        "platforms": [],
        "niches": ["beauty_fashion"],
        "max_per_niche": 2,
        "cpm_label": "Base (1.0×)",
    },
    {
        "key": "preset_sports",
        "label": "Sports awareness ₹50L",
        "budget_lakhs": 50,
        "goal_label": "Awareness (reach / ₹)",
        "country": "India (excl. TikTok)",
        "platforms": [],
        "niches": ["sports"],
        "max_per_niche": 2,
        "cpm_label": "Base (1.0×)",
    },
    {
        "key": "preset_entertainment",
        "label": "Entertainment push ₹25L",
        "budget_lakhs": 25,
        "goal_label": "Balanced (reach + eng.)",
        "country": "India (excl. TikTok)",
        "platforms": [],
        "niches": ["entertainment"],
        "max_per_niche": 2,
        "cpm_label": "Base (1.0×)",
    },
]

# --- White/light typography & layout (1 font family + tabular-nums, zero eyebrows) ---
st.markdown(
    """
    <style>
      .stApp {
        background-color: #FFFFFF;
        color: #111827;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      }
      .block-container {
        max-width: 1120px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
      }
      /* Header: starts directly with h1 (no eyebrow/badge above heading) */
      .sir-header {
        border-bottom: 1px solid #E5E7EB;
        padding-bottom: 0.9rem;
        margin-bottom: 1.1rem;
      }
      .sir-title {
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: #111827;
        margin: 0;
        line-height: 1.1;
      }
      .sir-subtitle {
        font-size: 0.94rem;
        color: #4B5563;
        margin: 0.35rem 0 0 0;
        max-width: 68ch;
        line-height: 1.45;
      }
      /* Subtle label above interactive controls (sentence case) */
      .sir-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #374151;
        margin: 0.4rem 0 0.25rem 0;
      }
      /* Callouts */
      .sir-note {
        background: #F8FAFC;
        border: 1px solid #E5E7EB;
        border-left: 3px solid #0F766E;
        border-radius: 8px;
        padding: 0.6rem 0.85rem;
        font-size: 0.84rem;
        color: #374151;
        margin: 0.5rem 0 0.9rem 0;
        line-height: 1.45;
      }
      .sir-warn {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 3px solid #D97706;
        border-radius: 8px;
        padding: 0.55rem 0.85rem;
        font-size: 0.83rem;
        color: #78350F;
        margin: 0.35rem 0;
        line-height: 1.45;
      }
      /* Summary KPI grid (tabular numbers, sentence case) */
      .sir-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.85rem 0 0.6rem 0;
      }
      .sir-kpi {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 0.85rem 1rem;
      }
      .sir-kpi-label {
        font-size: 0.8125rem;
        font-weight: 600;
        color: #4B5563;
        margin-bottom: 0.25rem;
      }
      .sir-kpi-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #111827;
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
      }
      .sir-kpi-sub {
        font-size: 0.8125rem;
        color: #6B7280;
        margin-top: 0.22rem;
        font-variant-numeric: tabular-nums;
      }
      .sir-risk-moderate { color: #0F766E; }
      .sir-risk-high { color: #B45309; }
      .sir-risk-very { color: #9F1239; }
      /* Sticky summary bar */
      .sir-sticky-anchor {
        position: sticky;
        top: 3.1rem;
        z-index: 40;
        background: rgba(255, 255, 255, 0.96);
        backdrop-filter: blur(6px);
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 0.5rem 0.9rem;
        margin: 0.2rem 0 0.75rem 0;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.4rem 1rem;
        font-size: 0.84rem;
        color: #374151;
        font-variant-numeric: tabular-nums;
      }
      .sir-sticky-anchor strong { color: #111827; }
      /* Budget bar */
      .sir-bar-track {
        width: 100%;
        height: 7px;
        background: #F1F5F9;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.35rem 0 0.55rem 0;
      }
      .sir-bar-fill {
        height: 100%;
        background: #0F766E;
        border-radius: 999px;
      }
      /* Compact plain-text mix line */
      .sir-mix-line {
        font-size: 0.83rem;
        color: #4B5563;
        margin: 0.15rem 0 0.75rem 0;
        line-height: 1.45;
      }
      .sir-mix-line strong { color: #111827; }
      /* Sensitivity / what-if strip */
      .sir-strip-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.65rem;
        margin: 0.3rem 0 0.55rem 0;
      }
      .sir-strip-item {
        background: #F8FAFC;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
        font-variant-numeric: tabular-nums;
      }
      .sir-strip-active {
        background: #F0FDFA;
        border-color: #99F6E4;
      }
      .sir-m-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #4B5563;
      }
      .sir-m-val {
        font-size: 1rem;
        font-weight: 700;
        color: #111827;
        margin-top: 0.12rem;
        font-variant-numeric: tabular-nums;
      }
      .sir-m-sub {
        font-size: 0.8rem;
        color: #6B7280;
        font-variant-numeric: tabular-nums;
      }
      /* Creator cards (clean typography, no decorative badges) */
      .sir-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.35rem;
      }
      .sir-card-top {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        flex-wrap: wrap;
        gap: 0.3rem 0.8rem;
        margin-bottom: 0.6rem;
      }
      .sir-name {
        font-size: 1rem;
        font-weight: 700;
        color: #111827;
        word-break: break-word;
      }
      .sir-meta {
        font-size: 0.83rem;
        color: #4B5563;
      }
      .sir-meta-warn {
        color: #B45309;
        font-weight: 600;
      }
      .sir-metrics {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.6rem;
        background: #F8FAFC;
        border-top: 1px solid #F1F5F9;
        border-bottom: 1px solid #F1F5F9;
        padding: 0.6rem 0.75rem;
        margin-bottom: 0.55rem;
      }
      .sir-why {
        font-size: 0.85rem;
        color: #374151;
        line-height: 1.45;
      }
      .sir-why strong { color: #111827; }
      /* Comparison grids */
      .sir-cmp-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.45rem 0 0.6rem 0;
      }
      .sir-cmp-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        font-variant-numeric: tabular-nums;
      }
      .sir-cmp-highlight {
        background: #F0FDFA;
        border-color: #99F6E4;
      }
      .sir-section-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #111827;
        margin: 1.25rem 0 0.2rem 0;
        letter-spacing: -0.015em;
      }
      .sir-section-sub {
        font-size: 0.84rem;
        color: #4B5563;
        margin: 0 0 0.55rem 0;
      }
      .sir-pos { color: #0F766E; font-weight: 700; }
      .sir-neg { color: #B45309; font-weight: 700; }
      /* Footer */
      .sir-footer {
        border-top: 1px solid #E5E7EB;
        margin-top: 1.75rem;
        padding-top: 0.9rem;
        font-size: 0.83rem;
        color: #6B7280;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 0.4rem 1.2rem;
      }
      .sir-footer a {
        color: #0F766E;
        text-decoration: none;
        font-weight: 600;
      }
      .sir-footer a:hover { text-decoration: underline; }
      /* Mobile 390px discipline */
      @media (max-width: 768px) {
        .block-container {
          padding-top: 0.9rem;
          padding-left: 0.75rem;
          padding-right: 0.75rem;
        }
        .sir-title { font-size: 1.55rem; }
        .sir-kpi-grid,
        .sir-metrics,
        .sir-cmp-grid {
          grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .sir-strip-grid {
          grid-template-columns: 1fr;
        }
        .sir-sticky-anchor {
          position: static;
          font-size: 0.8rem;
        }
        .sir-kpi-value { font-size: 1.18rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training ER model & scoring catalog...")
def load_artifacts() -> RecommenderArtifacts:
    return fit_recommender()


def _html(markup: str) -> None:
    """Strip leading indentation so Markdown never treats HTML as code blocks."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def fmt_inr(amount: float) -> str:
    if amount >= 1e7:
        return f"₹{amount / 1e7:.2f} Cr"
    if amount >= 1e5:
        return f"₹{amount / 1e5:.2f}L"
    return f"₹{amount:,.0f}"


def fmt_count(value: float) -> str:
    if value >= 1e6:
        return f"{value / 1e6:.2f}M"
    if value >= 1e3:
        return f"{value / 1e3:.1f}K"
    return f"{value:,.0f}"


def risk_color_class(risk_level: str) -> str:
    if risk_level == "Moderate":
        return "sir-risk-moderate"
    if risk_level == "High":
        return "sir-risk-high"
    if risk_level == "Very High":
        return "sir-risk-very"
    return ""


def _init_state() -> None:
    defaults = {
        "budget_lakhs": 25,
        "goal_label": GOAL_OPTIONS[0],
        "country_choice": "India (excl. TikTok)",
        "selected_platforms": [],
        "selected_niches": [],
        "max_per_niche": 2,
        "cpm_label": CPM_OPTIONS[1],
        "exclude_niches": [],
        "min_followers": 0,
        "max_total_choice": "No limit",
        "active_preset": None,
        "plan_a": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset(preset: dict) -> None:
    st.session_state["budget_lakhs"] = preset["budget_lakhs"]
    st.session_state["goal_label"] = preset["goal_label"]
    st.session_state["country_choice"] = preset["country"]
    st.session_state["selected_platforms"] = list(preset["platforms"])
    st.session_state["selected_niches"] = list(preset["niches"])
    st.session_state["max_per_niche"] = preset["max_per_niche"]
    st.session_state["cpm_label"] = preset["cpm_label"]
    st.session_state["exclude_niches"] = []
    st.session_state["min_followers"] = 0
    st.session_state["max_total_choice"] = "No limit"
    st.session_state["active_preset"] = preset["label"]


def _reset_filters() -> None:
    st.session_state["selected_platforms"] = []
    st.session_state["selected_niches"] = []
    st.session_state["exclude_niches"] = []
    st.session_state["min_followers"] = 0
    st.session_state["max_total_choice"] = "No limit"
    st.session_state["max_per_niche"] = 2
    st.session_state["active_preset"] = None


def _switch_all_countries() -> None:
    st.session_state["country_choice"] = "All countries"
    st.session_state["selected_platforms"] = []
    st.session_state["active_preset"] = None


def _raise_budget(target_lakhs: int) -> None:
    st.session_state["budget_lakhs"] = min(100, max(1, target_lakhs))
    st.session_state["active_preset"] = None


def _build_card_html(rank: int, row: pd.Series, show_country: bool) -> str:
    name_val = row["name"]
    name = html.escape("Unnamed creator" if pd.isna(name_val) else str(name_val))
    platform = html.escape(str(row["platform"]).title())
    niche = html.escape(str(row["niche"]).replace("_", " ").title())
    country_val = row["country"]
    country = html.escape("Unknown" if pd.isna(country_val) else str(country_val))
    tier = html.escape(str(row["follower_tier"]))
    why = html.escape(str(row["explanation"])).replace("Rs ", "₹")

    meta_parts = [platform, niche]
    if show_country:
        meta_parts.append(country)
    if int(row.get("selection_pass", 1)) == 2:
        meta_parts.append(f'<span class="sir-meta-warn">Pass 2 (cap {int(row["applied_niche_cap"])})</span>')
    if bool(row["low_er_data_flag"]):
        meta_parts.append('<span class="sir-meta-warn">Verify ER (CSV ≤0.05%)</span>')
    meta_html = " · ".join(meta_parts)

    return "".join(
        line.strip()
        for line in f"""
        <div class="sir-card">
          <div class="sir-card-top">
            <div class="sir-name">{rank}. {name}</div>
            <div class="sir-meta">{meta_html}</div>
          </div>
          <div class="sir-metrics">
            <div>
              <div class="sir-m-label">Followers</div>
              <div class="sir-m-val">{fmt_count(float(row['followers']))}</div>
              <div class="sir-m-sub">{tier}</div>
            </div>
            <div>
              <div class="sir-m-label">Predicted ER</div>
              <div class="sir-m-val">{row['pred_er']:.2f}%</div>
              <div class="sir-m-sub">80% band: {row['pred_er_low']:.2f} to {row['pred_er_high']:.2f}%</div>
            </div>
            <div>
              <div class="sir-m-label">Simulated cost*</div>
              <div class="sir-m-val">{fmt_inr(float(row['ranking_cost_inr']))}</div>
              <div class="sir-m-sub">₹{row['cpm_inr']:.0f}/1K CPM est.</div>
            </div>
            <div>
              <div class="sir-m-label">Exp. engagements</div>
              <div class="sir-m-val">{fmt_count(float(row['expected_engagements']))}</div>
              <div class="sir-m-sub">{fmt_count(float(row['expected_eng_low']))} to {fmt_count(float(row['expected_eng_high']))}</div>
            </div>
          </div>
          <div class="sir-why"><strong>Why selected:</strong> {why}</div>
        </div>
        """.splitlines()
    )


def _render_creator_detail(
    row: pd.Series,
    artifacts: RecommenderArtifacts,
    cpm_multiplier: float,
) -> None:
    """Expanded creator detail: full why, ER band visual, cost math, risk reason."""
    raw_name = "Unnamed creator" if pd.isna(row["name"]) else str(row["name"])
    short_name = raw_name if len(raw_name) <= 36 else raw_name[:35] + "…"
    why = str(row["explanation"]).replace("Rs ", "₹")
    plat = str(row["platform"])
    rb = artifacts.residuals
    if plat in rb.by_platform:
        qlo, qhi, n_res = rb.by_platform[plat]
        band_note = f"{plat.title()} held-out residuals (n = {n_res:,}: q10 {qlo:+.3f}, q90 {qhi:+.3f} ER pts)"
    else:
        band_note = f"Global held-out residuals (n = {rb.global_n:,}: q10 {rb.global_low:+.3f}, q90 {rb.global_high:+.3f} ER pts)"

    base_cpm = float(row["cpm_inr"]) / cpm_multiplier if cpm_multiplier > 0 else float(row["cpm_inr"])
    followers = float(row["followers"])
    sim_cost = float(row["ranking_cost_inr"])
    csv_cost = float(row["est_cost_inr"])
    band_width = float(row["pred_er_high"] - row["pred_er_low"])

    with st.expander(f"Details: {short_name}", expanded=False):
        d1, d2 = st.columns([1.25, 1.0])
        with d1:
            st.markdown(f"**Full rationale:** {why}")
            st.markdown(
                f"**Simulated tier-CPM cost math (not real pricing):**  \n"
                f"`{followers:,.0f} followers ÷ 1,000 × ₹{base_cpm:.0f} ({row['follower_tier']}) × {cpm_multiplier:.1f}× = ₹{sim_cost:,.0f}`  \n"
                f"Reference-only CSV `est_cost_inr`: ₹{csv_cost:,.0f} (depends on actual ER; never used to rank)."
            )
            risk_parts = [f"Band width is **{band_width:.2f} ER pts** ({row['pred_er_low']:.2f}% to {row['pred_er_high']:.2f}%), derived from {band_note}."]
            if str(row["country"]).lower() != "all":
                risk_parts.append("Residuals come from the global 20% split, not a single country alone.")
            if bool(row["low_er_data_flag"]):
                risk_parts.append("Source CSV reports **ER ≤ 0.05%** for this row (likely data artifact); verify directly before booking.")
            st.markdown("**Risk & uncertainty reason:** " + " ".join(risk_parts))

        with d2:
            x_max = max(3.5, float(row["pred_er_high"]) * 1.15, artifacts.train_median_er * 1.4)
            band_df = pd.DataFrame([{
                "label": "ER (%)",
                "low": float(row["pred_er_low"]),
                "pred": float(row["pred_er"]),
                "high": float(row["pred_er_high"]),
                "med": float(artifacts.train_median_er),
            }])
            whisker = (
                alt.Chart(band_df)
                .mark_rule(strokeWidth=6, color="#CCFBF1", strokeCap="round")
                .encode(
                    x=alt.X("low:Q", title="Engagement rate (%)", scale=alt.Scale(domain=[0, x_max])),
                    x2="high:Q",
                    y=alt.Y("label:N", title=None, axis=alt.Axis(labels=False, ticks=False)),
                )
            )
            dot = (
                alt.Chart(band_df)
                .mark_circle(size=120, color="#0F766E")
                .encode(
                    x="pred:Q",
                    y="label:N",
                    tooltip=[
                        alt.Tooltip("pred:Q", title="Predicted ER %", format=".2f"),
                        alt.Tooltip("low:Q", title="80% Low %", format=".2f"),
                        alt.Tooltip("high:Q", title="80% High %", format=".2f"),
                    ],
                )
            )
            med_rule = (
                alt.Chart(band_df)
                .mark_rule(strokeDash=[4, 3], color="#6B7280", strokeWidth=1.5)
                .encode(x="med:Q")
            )
            er_chart = (
                (whisker + med_rule + dot)
                .properties(height=86, title="Predicted ER & 80% band (dashed = median)")
                .configure_view(stroke=None)
                .configure(background="#FFFFFF")
            )
            st.altair_chart(er_chart, width="stretch")


def _render_allocation_charts(shortlist: pd.DataFrame) -> None:
    """Under-KPIs Altair charts: donut spend by platform + bar engagements w/ 80% whiskers."""
    st.markdown('<div class="sir-section-title">Budget allocation and expected reach</div>', unsafe_allow_html=True)
    c_left, c_right = st.columns([1.0, 1.55])

    with c_left:
        spend_plat = (
            shortlist.groupby("platform", as_index=False)
            .agg(spend=("ranking_cost_inr", "sum"), creators=("name", "count"))
        )
        total_s = float(spend_plat["spend"].sum())
        spend_plat["platform_label"] = spend_plat["platform"].str.title()
        spend_plat["share_pct"] = (spend_plat["spend"] / total_s * 100.0) if total_s > 0 else 0.0
        spend_plat["spend_label"] = spend_plat["spend"].map(fmt_inr)

        color_palette = {
            "Instagram": "#0F766E",
            "Threads": "#64748B",
            "Youtube": "#0E7490",
            "Tiktok": "#94A3B8",
        }
        present_plats = spend_plat["platform_label"].tolist()
        present_colors = [color_palette.get(p, "#475569") for p in present_plats]

        st.markdown('<div class="sir-m-label" style="margin-bottom:0.2rem;">Simulated spend by platform</div>', unsafe_allow_html=True)
        donut = (
            alt.Chart(spend_plat)
            .mark_arc(innerRadius=44, outerRadius=76, stroke="#FFFFFF", strokeWidth=2)
            .encode(
                theta=alt.Theta("spend:Q", title="Spend"),
                color=alt.Color(
                    "platform_label:N",
                    title=None,
                    scale=alt.Scale(domain=present_plats, range=present_colors),
                    legend=alt.Legend(
                        orient="bottom",
                        direction="horizontal",
                        padding=14,
                        symbolType="circle",
                    ),
                ),
                tooltip=[
                    alt.Tooltip("platform_label:N", title="Platform"),
                    alt.Tooltip("spend_label:N", title="Simulated spend"),
                    alt.Tooltip("share_pct:Q", title="Share %", format=".1f"),
                    alt.Tooltip("creators:Q", title="Creators"),
                ],
            )
            .properties(height=230, padding={"top": 12, "bottom": 12, "left": 8, "right": 8})
            .configure_view(stroke=None)
            .configure(background="#FFFFFF")
        )
        st.altair_chart(donut, width="stretch")

    with c_right:
        chart_df = shortlist.sort_values("expected_engagements", ascending=False).head(12).copy()
        def _short(val):
            s = "Unnamed" if pd.isna(val) else str(val).split("@")[0].strip()
            if not s:
                s = str(val)
            return s if len(s) <= 20 else s[:19] + "…"
        chart_df["label"] = chart_df["name"].map(_short)
        counts = chart_df.groupby("label").cumcount()
        chart_df["label"] = [
            f"{lbl} ({c + 1})" if c > 0 else lbl for lbl, c in zip(chart_df["label"], counts)
        ]

        order = chart_df["label"].tolist()
        bar_title = (
            f"Expected engagements per creator (top 12 of {len(shortlist)})"
            if len(shortlist) > 12
            else "Expected engagements per creator"
        )
        st.markdown(f'<div class="sir-m-label" style="margin-bottom:0.2rem;">{bar_title}</div>', unsafe_allow_html=True)
        bars = (
            alt.Chart(chart_df)
            .mark_bar(color="#0F766E", opacity=0.85, cornerRadiusEnd=3)
            .encode(
                y=alt.Y(
                    "label:N",
                    sort=order,
                    title=None,
                    axis=alt.Axis(labelOverlap=False, labelLimit=145, tickSize=0, labelPadding=6),
                ),
                x=alt.X(
                    "expected_engagements:Q",
                    title="Expected engagements (80% band whiskers)",
                    axis=alt.Axis(format="~s"),
                ),
                tooltip=[
                    alt.Tooltip("name:N", title="Creator"),
                    alt.Tooltip("expected_engagements:Q", title="Expected eng.", format=",.0f"),
                    alt.Tooltip("expected_eng_low:Q", title="80% Low", format=",.0f"),
                    alt.Tooltip("expected_eng_high:Q", title="80% High", format=",.0f"),
                    alt.Tooltip("pred_er:Q", title="Pred ER %", format=".2f"),
                ],
            )
        )
        whiskers = (
            alt.Chart(chart_df)
            .mark_rule(color="#334155", strokeWidth=1.5)
            .encode(
                y=alt.Y("label:N", sort=order),
                x="expected_eng_low:Q",
                x2="expected_eng_high:Q",
            )
        )
        caps_lo = alt.Chart(chart_df).mark_tick(color="#334155", thickness=1.5, size=8).encode(
            y=alt.Y("label:N", sort=order), x="expected_eng_low:Q"
        )
        caps_hi = alt.Chart(chart_df).mark_tick(color="#334155", thickness=1.5, size=8).encode(
            y=alt.Y("label:N", sort=order), x="expected_eng_high:Q"
        )
        bar_chart = (
            (bars + whiskers + caps_lo + caps_hi)
            .properties(
                height=max(240, 32 * len(chart_df) + 36),
                padding={"top": 8, "bottom": 8, "left": 4, "right": 10},
            )
            .configure_view(stroke="#E5E7EB")
            .configure(background="#FFFFFF")
        )
        st.altair_chart(bar_chart, width="stretch")


def main() -> None:
    _init_state()
    artifacts = load_artifacts()
    catalog = artifacts.catalog

    # Header — starts directly with H1 per AGENTS.md (no pill/badge/eyebrow above heading)
    _html(
        """
        <div class="sir-header">
          <h1 class="sir-title">Spend It Right</h1>
          <p class="sir-subtitle">
            Plan a creator campaign budget with predicted engagement rate, empirical
            80% uncertainty bands, simulated tier-CPM pricing, and plain-language rationale.
          </p>
        </div>
        """
    )

    # --- Feature 1: Preset chips ---
    _html('<div class="sir-label">Quick campaign presets</div>')
    pcols = st.columns(3)
    for col, preset in zip(pcols, PRESETS):
        with col:
            is_active = st.session_state["active_preset"] == preset["label"]
            st.button(
                preset["label"],
                key=preset["key"],
                type="primary" if is_active else "secondary",
                on_click=_apply_preset,
                args=(preset,),
                width="stretch",
            )

    # --- Controls ---
    budget_lakhs = st.slider(
        "Campaign budget (₹ lakhs)",
        min_value=1,
        max_value=100,
        step=1,
        format="₹%dL",
        key="budget_lakhs",
        help="Slide to test what-if budgets live from ₹1L to ₹1Cr (₹100L).",
    )
    budget_inr = float(budget_lakhs) * 100_000.0

    other_countries = sorted(
        str(c) for c in catalog["country"].dropna().unique() if str(c) != "India"
    )
    country_options = ["India (excl. TikTok)", "All countries"] + other_countries
    if st.session_state["country_choice"] not in country_options:
        st.session_state["country_choice"] = "India (excl. TikTok)"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        goal_label = st.selectbox("Campaign goal", options=GOAL_OPTIONS, key="goal_label")
        goal = GOAL_MAP[goal_label]

    with c2:
        country_choice = st.selectbox("Market / country", options=country_options, key="country_choice")
        if country_choice == "India (excl. TikTok)":
            country_arg = "India"
            exclude_tt = True
            scope_df = catalog[(catalog["country"] == "India") & (catalog["platform"] != "tiktok")]
        elif country_choice == "All countries":
            country_arg = "All"
            exclude_tt = False
            scope_df = catalog
        else:
            country_arg = country_choice
            exclude_tt = False
            scope_df = catalog[catalog["country"] == country_choice]

    avail_platforms = sorted(str(p) for p in scope_df["platform"].dropna().unique())
    st.session_state["selected_platforms"] = [
        p for p in st.session_state["selected_platforms"] if p in avail_platforms
    ]
    with c3:
        selected_platforms = st.multiselect(
            "Platforms (empty = all)",
            options=avail_platforms,
            key="selected_platforms",
            format_func=lambda p: p.title(),
            placeholder="All platforms",
        )

    avail_niches = sorted(str(n) for n in scope_df["niche"].dropna().unique())
    st.session_state["selected_niches"] = [
        n for n in st.session_state["selected_niches"] if n in avail_niches
    ]
    with c4:
        selected_niches = st.multiselect(
            "Niches (empty = all)",
            options=avail_niches,
            key="selected_niches",
            format_func=lambda n: n.replace("_", " ").title(),
            placeholder="All niches",
        )

    cap_col, cpm_col = st.columns([1.15, 1.85])
    with cap_col:
        max_per_niche = st.slider(
            "Max creators per niche (pass 1)",
            min_value=1,
            max_value=8,
            key="max_per_niche",
            help="Pass 1 respects this cap; pass 2 relaxes only this cap if unspent budget remains.",
        )
    with cpm_col:
        cpm_label = st.radio(
            "Simulated CPM pricing scenario (not real rates)",
            options=CPM_OPTIONS,
            horizontal=True,
            key="cpm_label",
            help="Scales the illustrative follower-tier CPM schedule per PS — not real pricing.",
        )
        cpm_multiplier = CPM_MAP[cpm_label]

    all_niche_opts = sorted(str(n) for n in catalog["niche"].dropna().unique())
    with st.expander("Brand-safety & audience filters (optional, defaults off)", expanded=False):
        b1, b2, b3 = st.columns(3)
        with b1:
            exclude_niches = st.multiselect(
                "Exclude niches (brand safety)",
                options=all_niche_opts,
                key="exclude_niches",
                format_func=lambda n: n.replace("_", " ").title(),
                placeholder="None excluded",
            )
        with b2:
            min_followers = st.select_slider(
                "Minimum followers",
                options=MIN_FOL_OPTIONS,
                key="min_followers",
                format_func=lambda x: "No min" if x == 0 else fmt_count(float(x)),
            )
        with b3:
            max_total_choice = st.selectbox(
                "Max creators total",
                options=MAX_TOTAL_OPTIONS,
                key="max_total_choice",
            )
            max_creators = None if max_total_choice == "No limit" else int(max_total_choice)
        active_bs = int(bool(exclude_niches)) + int(min_followers > 0) + int(max_creators is not None)
        if active_bs > 0:
            st.caption(
                f"{active_bs} brand-safety / audience filter(s) active; never relaxed in pass 2."
            )

    _html(
        f'<div class="sir-note">'
        f'<strong>*Simulated pricing notice:</strong> Ranking uses illustrative follower-tier '
        f'CPM × <strong>{cpm_multiplier:.1f}</strong> (base: micro ₹250 · mid ₹200 · macro ₹150 · '
        f'mega ₹100 per 1K followers), <strong>simulated per problem statement and not real creator rates</strong>. '
        f'Actual ER is never used in cost calculation.'
        f'</div>'
    )

    common_kwargs = dict(
        budget_inr=budget_inr,
        niche=selected_niches or None,
        platform=selected_platforms or None,
        country=country_arg,
        exclude_tiktok_in_india=exclude_tt,
        max_per_niche=max_per_niche,
        max_creators=max_creators,
        exclude_niches=exclude_niches or None,
        min_followers=float(min_followers),
        cpm_multiplier=cpm_multiplier,
    )
    shortlist, summary = recommend(artifacts, goal=goal, **common_kwargs)
    naive_shortlist, naive_summary = recommend_baseline_largest(artifacts, **common_kwargs)

    # --- Sticky summary line ---
    cap_txt = (
        f"Cap relaxed {summary['max_per_niche']}→{summary['final_niche_cap']}"
        if summary.get("cap_relaxed", False)
        else f"Cap {summary['max_per_niche']}/niche"
    )
    _html(
        '<div class="sir-sticky-anchor">'
        f'<span><strong>{fmt_inr(summary["total_cost_inr"])}</strong> / {fmt_inr(summary["budget_inr"])} ({summary["budget_used_pct"]:.1f}%)</span>'
        f'<span><strong>{summary["num_creators"]}</strong> creators</span>'
        f'<span><strong>{fmt_count(summary["total_expected_engagements"])}</strong> exp. eng.</span>'
        f'<span>Risk: <strong class="{risk_color_class(summary["risk_level"])}">{html.escape(summary["risk_level"])}</strong></span>'
        f'<span>{cap_txt}</span>'
        '</div>'
    )

    # --- KPI Grid ---
    risk_level = summary["risk_level"]
    _html(
        f"""
        <div class="sir-kpi-grid">
          <div class="sir-kpi">
            <div class="sir-kpi-label">Simulated total cost*</div>
            <div class="sir-kpi-value">{fmt_inr(summary['total_cost_inr'])}</div>
            <div class="sir-kpi-sub">{summary['budget_used_pct']:.1f}% of {fmt_inr(summary['budget_inr'])} budget</div>
          </div>
          <div class="sir-kpi">
            <div class="sir-kpi-label">Shortlist size</div>
            <div class="sir-kpi-value">{summary['num_creators']}</div>
            <div class="sir-kpi-sub">{summary['affordable_pool_size']:,} affordable / {summary['candidate_pool_size']:,} in scope</div>
          </div>
          <div class="sir-kpi">
            <div class="sir-kpi-label">Expected engagements</div>
            <div class="sir-kpi-value">{fmt_count(summary['total_expected_engagements'])}</div>
            <div class="sir-kpi-sub">80% range: {fmt_count(summary['expected_eng_low'])} to {fmt_count(summary['expected_eng_high'])}</div>
          </div>
          <div class="sir-kpi">
            <div class="sir-kpi-label">Uncertainty / risk</div>
            <div class="sir-kpi-value {risk_color_class(risk_level)}">{html.escape(risk_level)}</div>
            <div class="sir-kpi-sub">Weighted pred ER: {summary['weighted_pred_er']:.2f}%</div>
          </div>
        </div>
        <div class="sir-bar-track" title="Budget used: {summary['budget_used_pct']:.1f}%">
          <div class="sir-bar-fill" style="width:{min(100.0, summary['budget_used_pct']):.1f}%;"></div>
        </div>
        """
    )

    if summary["num_creators"] > 0:
        plat_str = " · ".join(
            f"{html.escape(p.title())} {c}" for p, c in summary["platform_mix"].items()
        )
        niche_str = " · ".join(
            f"{html.escape(n.replace('_', ' ').title())} {c}" for n, c in summary["niche_mix"].items()
        )
        _html(
            f'<div class="sir-mix-line"><strong>Platforms:</strong> {plat_str} '
            f'&nbsp;|&nbsp; <strong>Niches:</strong> {niche_str}</div>'
        )

    if summary.get("cap_relaxed", False):
        _html(
            '<div class="sir-note">'
            '<strong>Niche cap relaxed to use full budget</strong> '
            f'({summary["max_per_niche"]} → {summary["final_niche_cap"]} per niche; '
            f'{summary["pass2_creators_count"]} creator(s) added in pass 2). '
            'Excluded niches, platforms, min followers, and max creators stayed intact.'
            '</div>'
        )

    for w in summary["warnings"]:
        if w.startswith("Niche cap relaxed from "):
            continue
        _html(f'<div class="sir-warn">⚠ {html.escape(w)}</div>')

    # --- Feature 2: Allocation visuals under KPIs ---
    if not shortlist.empty:
        _render_allocation_charts(shortlist)

    # --- Feature 3: Compare two plans (Save as Plan A / Clear) ---
    st.markdown('<div class="sir-section-title">Compare two plans</div>', unsafe_allow_html=True)
    btn_a, btn_clr, btn_hint = st.columns([1.0, 0.9, 2.6])
    with btn_a:
        if st.button("Save as Plan A", key="save_plan_a", width="stretch"):
            plan_name = (
                st.session_state["active_preset"]
                or f"{country_choice} · {fmt_inr(budget_inr)} · {goal.title()}"
            )
            st.session_state["plan_a"] = {
                "label": plan_name,
                "goal": goal,
                "country": country_choice,
                "cpm_multiplier": cpm_multiplier,
                "summary": dict(summary),
            }
    with btn_clr:
        if st.session_state["plan_a"] is not None:
            if st.button("Clear Plan A", key="clear_plan_a", width="stretch"):
                st.session_state["plan_a"] = None
                st.rerun()
    with btn_hint:
        if st.session_state["plan_a"] is None:
            st.caption("Save your current shortlist as Plan A, then change budget, preset, goal, or filters to compare side-by-side.")
        else:
            st.caption(f"Comparing saved Plan A against your live plan below.")

    plan_a = st.session_state["plan_a"]
    if plan_a is not None:
        sa = plan_a["summary"]
        d_eng = summary["total_expected_engagements"] - sa["total_expected_engagements"]
        d_eng_pct = (d_eng / sa["total_expected_engagements"] * 100.0) if sa["total_expected_engagements"] > 0 else 0.0
        d_epl = summary["eng_per_lakh"] - sa["eng_per_lakh"]
        d_cost = summary["total_cost_inr"] - sa["total_cost_inr"]
        eng_cls = "sir-pos" if d_eng >= 0 else "sir-neg"
        epl_cls = "sir-pos" if d_epl >= 0 else "sir-neg"
        _html(
            '<div class="sir-cmp-grid">'
            '<div class="sir-cmp-card">'
            f'<div class="sir-m-label">Plan A · {html.escape(plan_a["label"])}</div>'
            f'<div class="sir-m-val">{fmt_count(sa["total_expected_engagements"])} exp. eng.</div>'
            f'<div class="sir-m-sub">{sa["num_creators"]} creators · {fmt_inr(sa["total_cost_inr"])} ({sa["budget_used_pct"]:.1f}% of {fmt_inr(sa["budget_inr"])})</div>'
            f'<div class="sir-m-sub">{fmt_count(sa["eng_per_lakh"])} eng/lakh · Pred ER {sa["weighted_pred_er"]:.2f}% · Risk {html.escape(sa["risk_level"])}</div>'
            '</div>'
            '<div class="sir-cmp-card sir-cmp-highlight">'
            f'<div class="sir-m-label">Current plan · {html.escape(country_choice)} · {fmt_inr(budget_inr)} ({html.escape(goal.title())})</div>'
            f'<div class="sir-m-val">{fmt_count(summary["total_expected_engagements"])} exp. eng.</div>'
            f'<div class="sir-m-sub">{summary["num_creators"]} creators · {fmt_inr(summary["total_cost_inr"])} ({summary["budget_used_pct"]:.1f}% of {fmt_inr(summary["budget_inr"])})</div>'
            f'<div class="sir-m-sub">vs Plan A: <span class="{eng_cls}">{d_eng:+,.0f} eng. ({d_eng_pct:+.1f}%)</span> · '
            f'<span class="{epl_cls}">{d_epl:+,.0f} eng/lakh</span> · cost {fmt_inr(abs(d_cost))} {"higher" if d_cost > 0 else ("lower" if d_cost < 0 else "same")}</div>'
            '</div>'
            '</div>'
        )

    # --- Shortlist display (Cards + Details or Table) ---
    if shortlist.empty:
        # Smart empty state explaining exact reason + actionable one-click fixes.
        reason_lines = []
        pool_check = catalog.copy()
        if country_arg != "All":
            pool_check = pool_check[pool_check["country"].str.lower() == country_arg.lower()]
            if country_arg.lower() == "india" and exclude_tt:
                pool_check = pool_check[pool_check["platform"].str.lower() != "tiktok"]
        if selected_platforms:
            pool_check = pool_check[pool_check["platform"].isin(selected_platforms)]
        if selected_niches:
            pool_check = pool_check[pool_check["niche"].isin(selected_niches)]
        if exclude_niches:
            pool_check = pool_check[~pool_check["niche"].isin(exclude_niches)]
        if min_followers > 0:
            pool_check = pool_check[pool_check["followers"] >= float(min_followers)]

        min_needed_lakh = None
        if pool_check.empty:
            reason_lines.append("Zero creators match your current country, platform, niche, and brand-safety filters.")
        else:
            tier_map = {label: cpm for _, cpm, label in TIER_CPM_INR}
            cpms = pool_check["follower_tier"].map(tier_map) if "follower_tier" in pool_check.columns else None
            if cpms is not None:
                min_cost = float((pool_check["followers"] / 1000.0 * cpms * cpm_multiplier).min())
            else:
                def _cost_only(f):
                    for upper, cpm, _ in TIER_CPM_INR:
                        if f < upper:
                            return f / 1000.0 * cpm * cpm_multiplier
                    return f / 1000.0 * TIER_CPM_INR[-1][1] * cpm_multiplier
                min_cost = float(pool_check["followers"].map(_cost_only).min())
            min_needed_lakh = int(math.ceil(min_cost / 100_000.0))
            reason_lines.append(
                f"{len(pool_check):,} creator(s) match your filters, but the cheapest simulated cost "
                f"is {fmt_inr(min_cost)} (above your {fmt_inr(budget_inr)} budget)."
            )
        _html(
            '<div class="sir-warn"><strong>No shortlist fits right now.</strong> '
            + html.escape(" ".join(reason_lines))
            + '</div>'
        )
        e1, e2, e3 = st.columns(3)
        with e1:
            st.button("Reset all filters", key="empty_reset", on_click=_reset_filters, width="stretch")
        with e2:
            if country_choice != "All countries":
                st.button("Switch to All countries", key="empty_all", on_click=_switch_all_countries, width="stretch")
        with e3:
            if min_needed_lakh is not None and min_needed_lakh <= 100:
                st.button(
                    f"Raise budget to ₹{min_needed_lakh}L",
                    key="empty_raise",
                    on_click=_raise_budget,
                    args=(min_needed_lakh,),
                    width="stretch",
                )
    else:
        st.markdown('<div class="sir-section-title">Recommended shortlist</div>', unsafe_allow_html=True)
        tab_cards, tab_table = st.tabs(["Shortlist cards", "Compact table & export"])
        show_country = country_arg == "All"

        with tab_cards:
            for i, row in shortlist.iterrows():
                _html(_build_card_html(i + 1, row, show_country=show_country))
                _render_creator_detail(row, artifacts, cpm_multiplier=cpm_multiplier)

        with tab_table:
            display_df = pd.DataFrame({
                "Creator": shortlist["name"].fillna("Unnamed creator"),
                "Platform": shortlist["platform"].str.title(),
                "Country": shortlist["country"].fillna("Unknown"),
                "Niche": shortlist["niche"].str.replace("_", " ").str.title(),
                "Followers": shortlist["followers"].round(0).astype(int),
                "Pred ER (%)": shortlist["pred_er"].round(2),
                "Band Low (%)": shortlist["pred_er_low"].round(2),
                "Band High (%)": shortlist["pred_er_high"].round(2),
                "Simulated Cost (₹)*": shortlist["ranking_cost_inr"].round(0).astype(int),
                "CSV est_cost_inr (₹)†": shortlist["est_cost_inr"].round(0).astype(int),
                "Exp. Engagements": shortlist["expected_engagements"].round(0).astype(int),
                "Pass": shortlist["selection_pass"].astype(int),
                "Why": shortlist["explanation"].str.replace("Rs ", "₹", regex=False),
            })
            st.dataframe(display_df, width="stretch", hide_index=True)
            st.caption(
                "*Simulated tier-CPM cost used for ranking (not real pricing). "
                "†Original CSV `est_cost_inr` depends on actual ER and is shown for reference only."
            )
            st.download_button(
                "Download shortlist CSV",
                data=display_df.to_csv(index=False).encode("utf-8"),
                file_name=f"spend_it_right_{budget_lakhs}L_{goal}.csv",
                mime="text/csv",
            )

    # --- What-if budget & CPM sensitivity ---
    low_b = max(1, int(round(budget_lakhs * 0.75)))
    high_b = min(100, int(round(budget_lakhs * 1.5)))
    if high_b == budget_lakhs and budget_lakhs < 100:
        high_b = 100
    if low_b == budget_lakhs and budget_lakhs > 1:
        low_b = 1

    whatif_cards = []
    for label, b_lakh, is_curr in [
        ("Lower (-25%)", low_b, False),
        ("Current", budget_lakhs, True),
        ("Higher (+50%)", high_b, False),
    ]:
        if is_curr:
            s_w = summary
        else:
            wk = dict(common_kwargs)
            wk["budget_inr"] = float(b_lakh) * 100_000.0
            _, s_w = recommend(artifacts, goal=goal, **wk)
        cls = "sir-strip-item sir-strip-active" if is_curr else "sir-strip-item"
        whatif_cards.append(
            f'<div class="{cls}">'
            f'<div class="sir-m-label">{label} · {fmt_inr(b_lakh * 100_000.0)}</div>'
            f'<div class="sir-m-val">{fmt_count(s_w["total_expected_engagements"])} eng.</div>'
            f'<div class="sir-m-sub">{s_w["num_creators"]} creators · {fmt_inr(s_w["total_cost_inr"])} spend</div>'
            f'</div>'
        )
    st.markdown('<div class="sir-section-title">Sensitivity checks</div>', unsafe_allow_html=True)
    _html(
        '<div class="sir-m-label">What-if budget change</div>'
        f'<div class="sir-strip-grid">{"".join(whatif_cards)}</div>'
    )

    base_kw = dict(common_kwargs)
    base_kw["cpm_multiplier"] = 1.0
    _, base_cpm_sum = recommend(artifacts, goal=goal, **base_kw)
    cpm_cards = []
    for label, mult in [("-50% CPM (0.5×)", 0.5), ("Base CPM (1.0×)", 1.0), ("+50% CPM (1.5×)", 1.5)]:
        if mult == cpm_multiplier:
            s_c = summary
        elif mult == 1.0:
            s_c = base_cpm_sum
        else:
            ck = dict(common_kwargs)
            ck["cpm_multiplier"] = mult
            _, s_c = recommend(artifacts, goal=goal, **ck)
        if mult == 1.0 or base_cpm_sum["total_expected_engagements"] <= 0:
            delta_txt = "baseline rates"
        else:
            pct = (
                (s_c["total_expected_engagements"] - base_cpm_sum["total_expected_engagements"])
                / base_cpm_sum["total_expected_engagements"]
                * 100.0
            )
            delta_txt = f"{pct:+.1f}% eng. vs base CPM"
        cls = "sir-strip-item sir-strip-active" if mult == cpm_multiplier else "sir-strip-item"
        cpm_cards.append(
            f'<div class="{cls}">'
            f'<div class="sir-m-label">{label} · simulated</div>'
            f'<div class="sir-m-val">{fmt_count(s_c["total_expected_engagements"])} eng.</div>'
            f'<div class="sir-m-sub">{s_c["num_creators"]} creators · {delta_txt}</div>'
            f'</div>'
        )
    _html(
        '<div class="sir-m-label" style="margin-top:0.35rem;">CPM sensitivity (simulated pricing, not real rates)</div>'
        f'<div class="sir-strip-grid">{"".join(cpm_cards)}</div>'
    )

    # --- Optimizer vs Naive Baseline ---
    if not shortlist.empty or not naive_shortlist.empty:
        opt_eng = summary["total_expected_engagements"]
        bas_eng = naive_summary["total_expected_engagements"]
        opt_epl = summary["eng_per_lakh"]
        bas_epl = naive_summary["eng_per_lakh"]
        tot_uplift = ((opt_eng - bas_eng) / bas_eng * 100.0) if bas_eng > 0 else 0.0
        epl_uplift = ((opt_epl - bas_epl) / bas_epl * 100.0) if bas_epl > 0 else 0.0
        tot_cls = "sir-pos" if tot_uplift >= 0 else "sir-neg"
        epl_cls = "sir-pos" if epl_uplift >= 0 else "sir-neg"

        naive_cap_note = (
            f" · cap relaxed {naive_summary['max_per_niche']}→{naive_summary['final_niche_cap']}"
            if naive_summary.get("cap_relaxed", False)
            else ""
        )
        _html(
            '<div class="sir-section-title">Optimizer vs naive baseline (biggest followers first)</div>'
            '<div class="sir-section-sub">'
            'Same budget, filters, initial niche cap, and simulated CPM; both evaluated with our '
            'model\'s predicted ER. Naive baseline uses the same niche-cap relaxation as the optimizer.'
            '</div>'
            '<div class="sir-cmp-grid">'
            '<div class="sir-cmp-card sir-cmp-highlight">'
            f'<div class="sir-m-label">Spend It Right ({html.escape(goal.title())})</div>'
            f'<div class="sir-m-val">{fmt_count(opt_eng)} exp. eng.</div>'
            f'<div class="sir-m-sub">{summary["num_creators"]} creators · {fmt_inr(summary["total_cost_inr"])} · {fmt_count(opt_epl)} eng/lakh</div>'
            f'<div class="sir-m-sub" style="margin-top:0.2rem;">vs naive: '
            f'<span class="{tot_cls}">{tot_uplift:+.1f}% total eng.</span> · '
            f'<span class="{epl_cls}">{epl_uplift:+.1f}% eng/lakh</span></div>'
            '</div>'
            '<div class="sir-cmp-card">'
            '<div class="sir-m-label">Naive baseline (biggest followers first)</div>'
            f'<div class="sir-m-val">{fmt_count(bas_eng)} exp. eng.</div>'
            f'<div class="sir-m-sub">{naive_summary["num_creators"]} creators · {fmt_inr(naive_summary["total_cost_inr"])} · {fmt_count(bas_epl)} eng/lakh{naive_cap_note}</div>'
            '<div class="sir-m-sub" style="margin-top:0.2rem;">Ignores predicted ER and cost efficiency</div>'
            '</div>'
            '</div>'
        )
        if tot_uplift < 0:
            _html(
                '<div class="sir-warn">Honest note: total expected engagements trail the naive baseline '
                f'({tot_uplift:+.1f}%) under these exact constraints '
                f'(spend {fmt_inr(summary["total_cost_inr"])} vs {fmt_inr(naive_summary["total_cost_inr"])}). '
                f'Efficiency per lakh is {epl_uplift:+.1f}%.</div>'
            )
        if not naive_shortlist.empty:
            with st.expander("Inspect naive baseline picks", expanded=False):
                naive_tbl = pd.DataFrame({
                    "Creator": naive_shortlist["name"].fillna("Unnamed creator"),
                    "Platform": naive_shortlist["platform"].str.title(),
                    "Niche": naive_shortlist["niche"].str.replace("_", " ").str.title(),
                    "Followers": naive_shortlist["followers"].round(0).astype(int),
                    "Simulated Cost (₹)*": naive_shortlist["ranking_cost_inr"].round(0).astype(int),
                    "Our Pred ER (%)": naive_shortlist["pred_er"].round(2),
                    "Exp. Engagements": naive_shortlist["expected_engagements"].round(0).astype(int),
                })
                st.dataframe(naive_tbl, width="stretch", hide_index=True)

    # --- Model validation, data source & limitations ---
    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    with st.expander("Model validation, data source & limitations", expanded=False):
        st.markdown("#### Held-out model validation (80/20 split, seed 42)")
        st.dataframe(artifacts.validation_table, width="stretch", hide_index=True)
        st.caption(
            "Target: engagement rate (`er`, %). Trained on `log1p(er)` because ER is heavily skewed. "
            "RandomForest (~1.10 MAE) was worse than Ridge (1.033) on these 4 features, so HistGradientBoosting is used."
        )

        st.markdown("#### Predicted vs actual ER & held-out residuals (seed 42, n = 1,991)")
        ev = artifacts.test_eval_df.copy()
        ev["platform_label"] = ev["platform"].str.title()
        rb = artifacts.residuals
        under_pct = float((ev["y_pred"] < ev["y_true"]).mean() * 100.0)
        over_pct = float((ev["y_pred"] > ev["y_true"]).mean() * 100.0)
        mean_res = float(ev["residual"].mean())
        med_res = float(ev["residual"].median())
        hi = ev[ev["y_true"] > 5.0]
        hi_n = int(len(hi))
        hi_true = float(hi["y_true"].mean()) if hi_n else 0.0
        hi_pred = float(hi["y_pred"].mean()) if hi_n else 0.0

        ch1, ch2 = st.columns(2)
        with ch1:
            diag = pd.DataFrame({"x": [0.0, 10.0], "y": [0.0, 10.0]})
            pts = (
                alt.Chart(ev)
                .mark_circle(size=24, opacity=0.38, color="#0F766E")
                .encode(
                    x=alt.X("y_true:Q", title="Actual ER (%)", scale=alt.Scale(domain=[0, 10])),
                    y=alt.Y("y_pred:Q", title="Predicted ER (%)", scale=alt.Scale(domain=[0, 10])),
                    tooltip=[
                        alt.Tooltip("platform_label:N", title="Platform"),
                        alt.Tooltip("niche:N", title="Niche"),
                        alt.Tooltip("y_true:Q", title="Actual ER %", format=".2f"),
                        alt.Tooltip("y_pred:Q", title="Predicted ER %", format=".2f"),
                        alt.Tooltip("residual:Q", title="Actual − Pred", format="+.2f"),
                    ],
                )
            )
            line = (
                alt.Chart(diag)
                .mark_line(strokeDash=[5, 4], color="#6B7280", strokeWidth=1.5)
                .encode(x="x:Q", y="y:Q")
            )
            scatter_chart = (
                (pts + line)
                .properties(height=270, title="Predicted vs actual ER (dashed = y=x)")
                .configure_view(stroke="#E5E7EB")
                .configure(background="#FFFFFF")
            )
            st.altair_chart(scatter_chart, width="stretch")

        with ch2:
            hist = (
                alt.Chart(ev)
                .mark_bar(color="#0F766E", opacity=0.8)
                .encode(
                    x=alt.X(
                        "residual:Q",
                        bin=alt.Bin(step=0.5),
                        title="Residual: Actual − Predicted (ER pts)",
                    ),
                    y=alt.Y("count():Q", title="Creators"),
                    tooltip=[alt.Tooltip("count():Q", title="Count")],
                )
            )
            rules_df = pd.DataFrame({
                "val": [rb.global_low, 0.0, rb.global_high],
                "color": ["#D97706", "#374151", "#D97706"],
            })
            rules = (
                alt.Chart(rules_df)
                .mark_rule(strokeDash=[4, 3], strokeWidth=1.5)
                .encode(x="val:Q", color=alt.Color("color:N", scale=None, legend=None))
            )
            res_chart = (
                (hist + rules)
                .properties(height=270, title="Residual histogram (amber = q10 / q90)")
                .configure_view(stroke="#E5E7EB")
                .configure(background="#FFFFFF")
            )
            st.altair_chart(res_chart, width="stretch")

        st.caption(
            f"Honest error pattern (held-out n={len(ev):,}): **{over_pct:.1f}% over-predicted** vs "
            f"**{under_pct:.1f}% under-predicted** (median residual {med_res:+.3f} ER pts, mean {mean_res:+.3f}). "
            f"Among the {hi_n} held-out creators with actual ER > 5%, mean actual is **{hi_true:.2f}%** "
            f"vs mean predicted **{hi_pred:.2f}%**."
        )

        st.markdown("#### Empirical 80% held-out residual bands (10th to 90th percentile)")
        band_rows = [{
            "Scope": "Global (all platforms)",
            "Held-out n": rb.global_n,
            "q10 error (ER pts)": round(rb.global_low, 3),
            "q90 error (ER pts)": round(rb.global_high, 3),
        }]
        for plat, (qlo, qhi, n_p) in rb.by_platform.items():
            band_rows.append({
                "Scope": plat.title(),
                "Held-out n": n_p,
                "q10 error (ER pts)": round(qlo, 3),
                "q90 error (ER pts)": round(qhi, 3),
            })
        st.dataframe(pd.DataFrame(band_rows), width="stretch", hide_index=True)

        st.markdown("#### Illustrative follower-tier CPM schedule (not real pricing)")
        tier_rows = []
        prev = "0"
        for upper, cpm, label in TIER_CPM_INR:
            tier_rows.append({
                "Follower tier": label,
                "Base CPM (₹ / 1K followers)": f"₹{cpm:.0f}",
                "Range": f"{prev} to {'∞' if upper == float('inf') else fmt_count(upper)}",
            })
            prev = "" if upper == float("inf") else fmt_count(upper)
        st.dataframe(pd.DataFrame(tier_rows), width="stretch", hide_index=True)

        st.markdown(
            f"""
            #### Data source & limitations
            - Public Kaggle dataset: [Top 100 Social Media Influencers 2024 Countrywise]({KAGGLE_URL}) (Apache 2.0).
            - Cleaned catalog (`creators_clean.csv`): **9,952** creators across 67 named countries (+ 150 rows with missing country). India (excl. TikTok): **203** rows (Instagram 95, Threads 93, YouTube 15).
            - **No real pricing:** `ranking_cost_inr` uses illustrative follower-tier CPM only; CSV `est_cost_inr` depends on actual ER and is never used for ranking.
            - **No `potential_reach` target:** reach is ~30% of followers in this dataset (leakage).
            - **Missingness & artifacts:** 3,172 rows lack `topic` (bucketed to `other`), 150 lack `country`, 9 lack `name`, and 5 Indian rows list `ER ≤ 0.05%`. No live scraping.
            """
        )

    # --- Footer ---
    _html(
        f'<footer class="sir-footer">'
        f'<span>EnCode 2027 · IIT Guwahati &nbsp;·&nbsp; <a href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub repo</a> '
        f'&nbsp;·&nbsp; <a href="{KAGGLE_URL}" target="_blank" rel="noopener">Data source (Kaggle, Apache 2.0)</a></span>'
        f'<span>All creator costs are simulated tier-CPM estimates, not real pricing.</span>'
        f'</footer>'
    )


if __name__ == "__main__":
    main()
