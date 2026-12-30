"""EnCode 2027 'Spend It Right' — Step 2: Streamlit web app (white/light theme).

Run:
    streamlit run app.py
"""
from __future__ import annotations

import html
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

# --- Clean white/light editorial styling (mobile-friendly) ---
st.markdown(
    """
    <style>
      .stApp {
        background-color: #FFFFFF;
        color: #111827;
      }
      .block-container {
        max-width: 1120px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
      }
      /* Header */
      .sir-header {
        border-bottom: 1px solid #E5E7EB;
        padding-bottom: 0.9rem;
        margin-bottom: 1.15rem;
      }
      .sir-eyebrow {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #0F766E;
        margin-bottom: 0.25rem;
      }
      .sir-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #111827;
        margin: 0;
        line-height: 1.15;
      }
      .sir-subtitle {
        font-size: 0.95rem;
        color: #4B5563;
        margin-top: 0.3rem;
        margin-bottom: 0;
      }
      /* Estimate banner */
      .sir-note {
        background: #F4F6F8;
        border: 1px solid #E5E7EB;
        border-left: 3px solid #0F766E;
        border-radius: 8px;
        padding: 0.55rem 0.85rem;
        font-size: 0.82rem;
        color: #374151;
        margin: 0.5rem 0 1rem 0;
      }
      .sir-warn {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 3px solid #D97706;
        border-radius: 8px;
        padding: 0.55rem 0.85rem;
        font-size: 0.82rem;
        color: #78350F;
        margin: 0.35rem 0;
      }
      /* Summary KPI grid */
      .sir-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.75rem 0 0.9rem 0;
      }
      .sir-kpi {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 0.85rem 1rem;
      }
      .sir-kpi-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #6B7280;
        margin-bottom: 0.25rem;
      }
      .sir-kpi-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #111827;
        line-height: 1.2;
      }
      .sir-kpi-sub {
        font-size: 0.78rem;
        color: #6B7280;
        margin-top: 0.2rem;
      }
      /* Budget bar */
      .sir-bar-track {
        width: 100%;
        height: 8px;
        background: #F3F4F6;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.4rem 0 0.65rem 0;
      }
      .sir-bar-fill {
        height: 100%;
        background: #0F766E;
        border-radius: 999px;
      }
      /* Pills */
      .sir-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin: 0.35rem 0 0.9rem 0;
      }
      .sir-pill {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        font-size: 0.74rem;
        font-weight: 500;
        border-radius: 999px;
        background: #F3F4F6;
        color: #374151;
        border: 1px solid #E5E7EB;
        white-space: nowrap;
        line-height: 1.3;
      }
      .sir-pill-teal {
        background: #F0FDFA;
        color: #0F766E;
        border-color: #99F6E4;
      }
      .sir-pill-amber {
        background: #FFFBEB;
        color: #92400E;
        border-color: #FCD34D;
      }
      .sir-pill-rose {
        background: #FFF1F2;
        color: #9F1239;
        border-color: #FECDD3;
      }
      /* Creator cards */
      .sir-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
      }
      .sir-card-top {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 0.7rem;
      }
      .sir-rank {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 24px;
        height: 24px;
        border-radius: 999px;
        background: #F0FDFA;
        border: 1px solid #99F6E4;
        color: #0F766E;
        font-size: 0.76rem;
        font-weight: 700;
        margin-right: 0.45rem;
        flex-shrink: 0;
      }
      .sir-name-wrap {
        display: flex;
        align-items: center;
        min-width: 0;
      }
      .sir-name {
        font-size: 1rem;
        font-weight: 650;
        color: #111827;
        word-break: break-word;
      }
      .sir-metrics {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.6rem;
        background: #F9FAFB;
        border: 1px solid #F3F4F6;
        border-radius: 8px;
        padding: 0.65rem 0.8rem;
        margin-bottom: 0.65rem;
      }
      .sir-m-label {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        color: #6B7280;
      }
      .sir-m-val {
        font-size: 0.98rem;
        font-weight: 700;
        color: #111827;
        margin-top: 0.1rem;
      }
      .sir-m-sub {
        font-size: 0.74rem;
        color: #6B7280;
      }
      .sir-why {
        font-size: 0.86rem;
        color: #374151;
        line-height: 1.45;
      }
      .sir-why strong {
        color: #111827;
      }
      /* What-if strip */
      .sir-whatif-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.65rem;
        margin-top: 0.35rem;
        margin-bottom: 0.5rem;
      }
      .sir-whatif {
        background: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
      }
      .sir-whatif-active {
        background: #F0FDFA;
        border-color: #99F6E4;
      }
      /* Comparison & sensitivity grids */
      .sir-cmp-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.5rem 0 0.65rem 0;
      }
      .sir-cmp-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 0.85rem 1rem;
      }
      .sir-cmp-opt {
        border-color: #99F6E4;
        background: #F0FDFA;
      }
      .sir-section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #111827;
        margin: 1.25rem 0 0.2rem 0;
      }
      .sir-section-sub {
        font-size: 0.82rem;
        color: #6B7280;
        margin: 0 0 0.55rem 0;
      }
      .sir-uplift-pos {
        color: #0F766E;
        font-weight: 700;
      }
      .sir-uplift-neg {
        color: #B45309;
        font-weight: 700;
      }
      /* Mobile layout */
      @media (max-width: 768px) {
        .block-container {
          padding-top: 1rem;
          padding-left: 0.9rem;
          padding-right: 0.9rem;
        }
        .sir-title {
          font-size: 1.45rem;
        }
        .sir-kpi-grid,
        .sir-metrics,
        .sir-whatif-grid,
        .sir-cmp-grid {
          grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .sir-kpi-value {
          font-size: 1.18rem;
        }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training ER model & scoring catalog...")
def load_artifacts() -> RecommenderArtifacts:
    return fit_recommender()


def fmt_inr(amount: float) -> str:
    """Format INR cleanly in lakhs/crores."""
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


def risk_badge_class(risk_level: str) -> str:
    if risk_level == "Moderate":
        return "sir-pill sir-pill-teal"
    if risk_level == "High":
        return "sir-pill sir-pill-amber"
    if risk_level == "Very High":
        return "sir-pill sir-pill-rose"
    return "sir-pill"


def _html(markup: str) -> None:
    """Render HTML without leading indentation so Markdown never treats it as code."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def render_card(rank: int, row: pd.Series, show_country: bool) -> str:
    name_val = row["name"]
    name = html.escape("Unnamed creator" if pd.isna(name_val) else str(name_val))
    platform = html.escape(str(row["platform"]).title())
    niche = html.escape(str(row["niche"]).replace("_", " ").title())
    country_val = row["country"]
    country = html.escape("Unknown" if pd.isna(country_val) else str(country_val))
    tier = html.escape(str(row["follower_tier"]))
    why = html.escape(str(row["explanation"])).replace("Rs ", "₹")

    country_pill = f'<span class="sir-pill">{country}</span>' if show_country else ""
    pass2_pill = (
        f'<span class="sir-pill sir-pill-amber">Pass 2 · cap {int(row["applied_niche_cap"])}</span>'
        if int(row.get("selection_pass", 1)) == 2
        else ""
    )
    flag_pill = (
        '<span class="sir-pill sir-pill-amber">Verify ER (CSV ≤0.05%)</span>'
        if bool(row["low_er_data_flag"])
        else ""
    )

    return "".join(
        line.strip()
        for line in f"""
        <div class="sir-card">
          <div class="sir-card-top">
            <div class="sir-name-wrap">
              <span class="sir-rank">{rank}</span>
              <span class="sir-name">{name}</span>
            </div>
            <div class="sir-pills" style="margin:0;">
              <span class="sir-pill sir-pill-teal">{platform}</span>
              <span class="sir-pill">{niche}</span>
              {country_pill}
              {pass2_pill}
              {flag_pill}
            </div>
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
              <div class="sir-m-sub">80% band: {row['pred_er_low']:.2f}–{row['pred_er_high']:.2f}%</div>
            </div>
            <div>
              <div class="sir-m-label">Est. Cost*</div>
              <div class="sir-m-val">{fmt_inr(float(row['ranking_cost_inr']))}</div>
              <div class="sir-m-sub">₹{row['cpm_inr']:.0f}/1K CPM est.</div>
            </div>
            <div>
              <div class="sir-m-label">Exp. Engagements</div>
              <div class="sir-m-val">{fmt_count(float(row['expected_engagements']))}</div>
              <div class="sir-m-sub">range: {fmt_count(float(row['expected_eng_low']))}–{fmt_count(float(row['expected_eng_high']))}</div>
            </div>
          </div>
          <div class="sir-why"><strong>Why this creator:</strong> {why}</div>
        </div>
        """.splitlines()
    )


def main() -> None:
    artifacts = load_artifacts()
    catalog = artifacts.catalog

    # Header
    _html(
        """
        <div class="sir-header">
          <div class="sir-eyebrow">EnCode 2027 · IIT Guwahati</div>
          <h1 class="sir-title">Spend It Right</h1>
          <p class="sir-subtitle">
            Plan a creator campaign budget with predicted engagement rate, empirical
            uncertainty bands, and plain-language selection reasons.
          </p>
        </div>
        """
    )

    # --- Controls (top panel so mobile users see them immediately) ---
    budget_lakhs = st.slider(
        "Campaign budget (₹ lakhs)",
        min_value=1,
        max_value=100,
        value=25,
        step=1,
        format="₹%dL",
        help="Slide to test what-if budgets live from ₹1L to ₹1Cr (₹100L).",
    )
    budget_inr = float(budget_lakhs) * 100_000.0

    other_countries = sorted(
        str(c) for c in catalog["country"].dropna().unique() if str(c) != "India"
    )
    country_options = ["India (excl. TikTok)", "All countries"] + other_countries

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        goal_label = st.selectbox(
            "Campaign goal",
            options=[
                "Engagement (eng. / ₹)",
                "Balanced (reach + eng.)",
                "Awareness (reach / ₹)",
            ],
            index=0,
        )
        goal_map = {
            "Engagement (eng. / ₹)": "engagement",
            "Balanced (reach + eng.)": "balanced",
            "Awareness (reach / ₹)": "awareness",
        }
        goal = goal_map[goal_label]

    with c2:
        country_choice = st.selectbox("Market / country", options=country_options, index=0)
        if country_choice == "India (excl. TikTok)":
            country_arg = "India"
            exclude_tt = True
            scope_df = catalog[
                (catalog["country"] == "India") & (catalog["platform"] != "tiktok")
            ]
        elif country_choice == "All countries":
            country_arg = "All"
            exclude_tt = False
            scope_df = catalog
        else:
            country_arg = country_choice
            exclude_tt = False
            scope_df = catalog[catalog["country"] == country_choice]

    with c3:
        avail_platforms = sorted(str(p) for p in scope_df["platform"].dropna().unique())
        platform_labels = {p: p.title() for p in avail_platforms}
        selected_platforms = st.multiselect(
            "Platforms (empty = all)",
            options=avail_platforms,
            default=[],
            format_func=lambda p: platform_labels[p],
            placeholder="All platforms",
        )

    with c4:
        avail_niches = sorted(str(n) for n in scope_df["niche"].dropna().unique())
        selected_niches = st.multiselect(
            "Niches (empty = all)",
            options=avail_niches,
            default=[],
            format_func=lambda n: n.replace("_", " ").title(),
            placeholder="All niches",
        )

    cap_col, cpm_col = st.columns([1.15, 1.85])
    with cap_col:
        max_per_niche = st.slider(
            "Max creators per niche",
            min_value=1,
            max_value=8,
            value=2,
            help="Diversification cap to avoid concentrating budget in one niche.",
        )
    with cpm_col:
        cpm_label = st.radio(
            "Simulated CPM pricing scenario (NOT real rates)",
            options=["-50% (0.5×)", "Base (1.0×)", "+50% (1.5×)"],
            index=1,
            horizontal=True,
            help="Scales the illustrative follower-tier CPM table per PS — not real creator pricing.",
        )
        cpm_multiplier = {
            "-50% (0.5×)": 0.5,
            "Base (1.0×)": 1.0,
            "+50% (1.5×)": 1.5,
        }[cpm_label]

    # Upgrade 4: Brand-safety & audience filters (defaults off so current view unchanged).
    all_niche_opts = sorted(str(n) for n in catalog["niche"].dropna().unique())
    active_bs = 0
    with st.expander("Brand-safety & audience filters (optional — defaults off)", expanded=False):
        b1, b2, b3 = st.columns(3)
        with b1:
            exclude_niches = st.multiselect(
                "Exclude niches (brand safety)",
                options=all_niche_opts,
                default=[],
                format_func=lambda n: n.replace("_", " ").title(),
                placeholder="None excluded",
            )
        with b2:
            min_fol_options = [0, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000, 25_000_000]
            min_followers = st.select_slider(
                "Minimum followers",
                options=min_fol_options,
                value=0,
                format_func=lambda x: "No min" if x == 0 else fmt_count(float(x)),
            )
        with b3:
            max_total_choice = st.selectbox(
                "Max creators total",
                options=["No limit", 1, 2, 3, 5, 8, 10, 15, 20],
                index=0,
            )
            max_creators = None if max_total_choice == "No limit" else int(max_total_choice)
        active_bs = int(bool(exclude_niches)) + int(min_followers > 0) + int(max_creators is not None)
        if active_bs > 0:
            st.caption(f"{active_bs} brand-safety / audience filter(s) active — applied to both optimizer and naive baseline.")

    _html(
        f'<div class="sir-note">'
        f'<strong>*Simulated pricing notice:</strong> Ranking uses illustrative '
        f'follower-tier CPM × <strong>{cpm_multiplier:.1f}</strong> '
        f'(base: micro ₹250 · mid ₹200 · macro ₹150 · mega ₹100 per 1K followers) — '
        f'<strong>simulated per problem statement, not real creator rates</strong>. '
        f'Actual ER is never used in cost calculation to prevent ranking leakage.'
        f'</div>'
    )

    # Run recommender & naive baseline live (identical budget/filters/caps/CPM).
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

    # --- Summary header ---
    risk_level = summary["risk_level"]
    _html(
        f"""
        <div class="sir-kpi-grid">
          <div class="sir-kpi">
            <div class="sir-kpi-label">Est. Total Cost*</div>
            <div class="sir-kpi-value">{fmt_inr(summary['total_cost_inr'])}</div>
            <div class="sir-kpi-sub">{summary['budget_used_pct']:.1f}% of {fmt_inr(summary['budget_inr'])} budget</div>
          </div>
          <div class="sir-kpi">
            <div class="sir-kpi-label">Shortlist Size</div>
            <div class="sir-kpi-value">{summary['num_creators']}</div>
            <div class="sir-kpi-sub">{summary['affordable_pool_size']:,} affordable / {summary['candidate_pool_size']:,} in scope</div>
          </div>
          <div class="sir-kpi">
            <div class="sir-kpi-label">Expected Engagements</div>
            <div class="sir-kpi-value">{fmt_count(summary['total_expected_engagements'])}</div>
            <div class="sir-kpi-sub">80% range: {fmt_count(summary['expected_eng_low'])} – {fmt_count(summary['expected_eng_high'])}</div>
          </div>
          <div class="sir-kpi">
            <div class="sir-kpi-label">Uncertainty / Risk</div>
            <div class="sir-kpi-value"><span class="{risk_badge_class(risk_level)}" style="font-size:0.95rem;padding:0.2rem 0.65rem;">{html.escape(risk_level)}</span></div>
            <div class="sir-kpi-sub">Weighted pred ER: {summary['weighted_pred_er']:.2f}%</div>
          </div>
        </div>
        <div class="sir-bar-track" title="Budget used: {summary['budget_used_pct']:.1f}%">
          <div class="sir-bar-fill" style="width:{min(100.0, summary['budget_used_pct']):.1f}%;"></div>
        </div>
        """
    )

    if summary["num_creators"] > 0:
        mix_pills = []
        for plat, cnt in summary["platform_mix"].items():
            mix_pills.append(
                f'<span class="sir-pill sir-pill-teal">{html.escape(plat.title())}: {cnt}</span>'
            )
        for nch, cnt in summary["niche_mix"].items():
            mix_pills.append(
                f'<span class="sir-pill">{html.escape(nch.replace("_", " ").title())}: {cnt}</span>'
            )
        st.markdown(f'<div class="sir-pills">{"".join(mix_pills)}</div>', unsafe_allow_html=True)

    # What-if budget sensitivity strip (updates live)
    low_b = max(1, int(round(budget_lakhs * 0.75)))
    high_b = min(100, int(round(budget_lakhs * 1.5)))
    if high_b == budget_lakhs and budget_lakhs < 100:
        high_b = 100
    if low_b == budget_lakhs and budget_lakhs > 1:
        low_b = 1
    whatif_budgets = []
    for label, b_lakh, is_curr in [
        ("Lower (-25%)", low_b, False),
        ("Current", budget_lakhs, True),
        ("Higher (+50%)", high_b, False),
    ]:
        if is_curr:
            s_w = summary
        else:
            w_kwargs = dict(common_kwargs)
            w_kwargs["budget_inr"] = float(b_lakh) * 100_000.0
            _, s_w = recommend(artifacts, goal=goal, **w_kwargs)
        cls = "sir-whatif sir-whatif-active" if is_curr else "sir-whatif"
        whatif_budgets.append(
            f'<div class="{cls}">'
            f'<div class="sir-m-label">{label} · {fmt_inr(b_lakh * 100_000.0)}</div>'
            f'<div class="sir-m-val">{fmt_count(s_w["total_expected_engagements"])} eng.</div>'
            f'<div class="sir-m-sub">{s_w["num_creators"]} creators · {fmt_inr(s_w["total_cost_inr"])} spend</div>'
            f'</div>'
        )
    _html(f'<div class="sir-whatif-grid">{"".join(whatif_budgets)}</div>')

    if summary.get("cap_relaxed", False):
        _html(
            '<div class="sir-note">'
            '<strong>Niche cap relaxed to use full budget</strong> '
            f'({summary["max_per_niche"]} → {summary["final_niche_cap"]} per niche; '
            f'{summary["pass2_creators_count"]} creator(s) added in pass 2). '
            'Excluded niches, platforms, min followers &amp; max creators stayed intact.'
            '</div>'
        )

    for w in summary["warnings"]:
        if w.startswith("Niche cap relaxed from "):
            continue
        st.markdown(
            f'<div class="sir-warn">⚠ {html.escape(w)}</div>',
            unsafe_allow_html=True,
        )

    # --- Shortlist display (Cards or Table) ---
    if shortlist.empty:
        st.info(
            "No creators fit this exact budget and filter set. "
            "Try increasing the budget slider, removing platform/niche filters, "
            "or switching Market to **All countries**."
        )
    else:
        tab_cards, tab_table = st.tabs(["Shortlist Cards", "Compact Table & Export"])
        show_country = country_arg == "All"

        with tab_cards:
            cards_html = [
                render_card(i + 1, row, show_country=show_country)
                for i, row in shortlist.iterrows()
            ]
            st.markdown("".join(cards_html), unsafe_allow_html=True)

        with tab_table:
            display_df = pd.DataFrame({
                "Creator": shortlist["name"],
                "Platform": shortlist["platform"].str.title(),
                "Country": shortlist["country"].fillna("Unknown"),
                "Niche": shortlist["niche"].str.replace("_", " ").str.title(),
                "Followers": shortlist["followers"].round(0).astype(int),
                "Pred ER (%)": shortlist["pred_er"].round(2),
                "Band Low (%)": shortlist["pred_er_low"].round(2),
                "Band High (%)": shortlist["pred_er_high"].round(2),
                "Tier CPM Est. Cost (₹)*": shortlist["ranking_cost_inr"].round(0).astype(int),
                "CSV est_cost_inr (₹)†": shortlist["est_cost_inr"].round(0).astype(int),
                "Exp. Engagements": shortlist["expected_engagements"].round(0).astype(int),
                "Pass": shortlist["selection_pass"].astype(int),
                "Why": shortlist["explanation"].str.replace("Rs ", "₹", regex=False),
            })
            st.dataframe(display_df, width="stretch", hide_index=True)
            st.caption(
                "*Tier CPM cost is the illustrative non-leaky estimate used for ranking. "
                "†Original CSV `est_cost_inr` depends on actual ER and is shown for reference only — never used to rank."
            )
            csv_bytes = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download shortlist CSV",
                data=csv_bytes,
                file_name=f"spend_it_right_{budget_lakhs}L_{goal}.csv",
                mime="text/csv",
            )

    # --- Upgrade 3: Live CPM sensitivity strip (-50% / Base / +50%) ---
    cpm_cards = []
    base_kw = dict(common_kwargs)
    base_kw["cpm_multiplier"] = 1.0
    _, base_cpm_sum = recommend(artifacts, goal=goal, **base_kw)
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
        active_cls = "sir-whatif sir-whatif-active" if mult == cpm_multiplier else "sir-whatif"
        cpm_cards.append(
            f'<div class="{active_cls}">'
            f'<div class="sir-m-label">{label} · simulated</div>'
            f'<div class="sir-m-val">{fmt_count(s_c["total_expected_engagements"])} eng.</div>'
            f'<div class="sir-m-sub">{s_c["num_creators"]} creators · {delta_txt}</div>'
            f'</div>'
        )
    _html(
        '<div class="sir-m-label" style="margin:0.65rem 0 0.2rem 0;">'
        'CPM sensitivity (simulated pricing, not real rates)'
        '</div>'
        f'<div class="sir-whatif-grid">{"".join(cpm_cards)}</div>'
    )

    # --- Upgrade 2: Optimizer vs Naive Baseline (biggest followers first) ---
    if not shortlist.empty or not naive_shortlist.empty:
        opt_eng = summary["total_expected_engagements"]
        bas_eng = naive_summary["total_expected_engagements"]
        opt_epl = summary["eng_per_lakh"]
        bas_epl = naive_summary["eng_per_lakh"]
        tot_uplift = ((opt_eng - bas_eng) / bas_eng * 100.0) if bas_eng > 0 else 0.0
        epl_uplift = ((opt_epl - bas_epl) / bas_epl * 100.0) if bas_epl > 0 else 0.0
        tot_cls = "sir-uplift-pos" if tot_uplift >= 0 else "sir-uplift-neg"
        epl_cls = "sir-uplift-pos" if epl_uplift >= 0 else "sir-uplift-neg"

        _html(
            '<div class="sir-section-title">Optimizer vs naive baseline (biggest followers first)</div>'
            '<div class="sir-section-sub">'
            'Same budget, filters, niche cap, and simulated CPM; both evaluated using our model\'s '
            'predicted ER for a strict apples-to-apples comparison.'
            '</div>'
            '<div class="sir-cmp-grid">'
            '<div class="sir-cmp-card sir-cmp-opt">'
            f'<div class="sir-m-label">Spend It Right ({html.escape(goal.title())})</div>'
            f'<div class="sir-m-val">{fmt_count(opt_eng)} exp. eng.</div>'
            f'<div class="sir-m-sub">{summary["num_creators"]} creators · {fmt_inr(summary["total_cost_inr"])} spend · {fmt_count(opt_epl)} eng/lakh</div>'
            f'<div class="sir-m-sub" style="margin-top:0.25rem;">vs naive: '
            f'<span class="{tot_cls}">{tot_uplift:+.1f}% total eng.</span> · '
            f'<span class="{epl_cls}">{epl_uplift:+.1f}% eng/lakh</span></div>'
            '</div>'
            '<div class="sir-cmp-card">'
            '<div class="sir-m-label">Naive Baseline (Biggest Followers First)</div>'
            f'<div class="sir-m-val">{fmt_count(bas_eng)} exp. eng.</div>'
            f'<div class="sir-m-sub">{naive_summary["num_creators"]} creators · {fmt_inr(naive_summary["total_cost_inr"])} spend · {fmt_count(bas_epl)} eng/lakh</div>'
            '<div class="sir-m-sub" style="margin-top:0.25rem;">Ignores predicted ER &amp; cost efficiency</div>'
            '</div>'
            '</div>'
        )
        if tot_uplift < 0:
            _html(
                '<div class="sir-warn">Honest note: total expected engagements are lower than the naive '
                f'baseline ({tot_uplift:+.1f}%) under these exact constraints '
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

    # --- Validation, Data Source & Limitations expander ---
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    with st.expander("Model validation, data source & limitations", expanded=False):
        st.markdown("#### Held-out model validation (80/20 split, seed 42)")
        st.dataframe(artifacts.validation_table, width="stretch", hide_index=True)
        st.caption(
            "Target: engagement rate (`er`, %). Trained on `log1p(er)` because ER is heavily skewed. "
            "RandomForest (~1.10 MAE) was worse than Ridge (1.033) on these 4 features, so HistGradientBoosting is used."
        )

        # Upgrade 1: Predicted vs Actual scatter + Residual histogram (seed 42 held-out split)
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
                .properties(height=280, title="Predicted vs Actual ER (dashed = y=x)")
                .configure_view(stroke="#E5E7EB")
            )
            st.altair_chart(scatter_chart, width="stretch")

        with ch2:
            hist = (
                alt.Chart(ev)
                .mark_bar(color="#0F766E", opacity=0.78)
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
                "label": ["q10", "0", "q90"],
                "color": ["#D97706", "#374151", "#D97706"],
            })
            rules = (
                alt.Chart(rules_df)
                .mark_rule(strokeDash=[4, 3], strokeWidth=1.5)
                .encode(x="val:Q", color=alt.Color("color:N", scale=None, legend=None))
            )
            res_chart = (
                (hist + rules)
                .properties(height=280, title="Residual Histogram (amber = q10 / q90)")
                .configure_view(stroke="#E5E7EB")
            )
            st.altair_chart(res_chart, width="stretch")

        st.caption(
            f"Honest error pattern (held-out n={len(ev):,}): **{over_pct:.1f}% over-predicted** vs "
            f"**{under_pct:.1f}% under-predicted** (median residual {med_res:+.3f} ER pts, mean {mean_res:+.3f}). "
            f"Because ER is heavily right-skewed and we only have 4 features, the model compresses high-ER outliers: "
            f"among the {hi_n} held-out creators with actual ER > 5%, mean actual is **{hi_true:.2f}%** vs mean predicted **{hi_pred:.2f}%**."
        )

        st.markdown("#### Empirical 80% held-out residual bands (10th–90th percentile)")
        rb = artifacts.residuals
        band_rows = [
            {
                "Scope": "Global (all platforms)",
                "Held-out n": rb.global_n,
                "q10 error (ER pts)": round(rb.global_low, 3),
                "q90 error (ER pts)": round(rb.global_high, 3),
            }
        ]
        for plat, (qlo, qhi, n_p) in rb.by_platform.items():
            band_rows.append({
                "Scope": plat.title(),
                "Held-out n": n_p,
                "q10 error (ER pts)": round(qlo, 3),
                "q90 error (ER pts)": round(qhi, 3),
            })
        st.dataframe(pd.DataFrame(band_rows), width="stretch", hide_index=True)

        st.markdown("#### Illustrative follower-tier CPM schedule (NOT real pricing)")
        tier_rows = []
        prev = "0"
        for upper, cpm, label in TIER_CPM_INR:
            tier_rows.append({
                "Follower tier": label,
                "CPM estimate (₹ / 1K followers)": f"₹{cpm:.0f}",
                "Range": f"{prev} – {'∞' if upper == float('inf') else fmt_count(upper)}",
            })
            prev = "" if upper == float("inf") else fmt_count(upper)
        st.dataframe(pd.DataFrame(tier_rows), width="stretch", hide_index=True)

        st.markdown(
            """
            #### Data source
            - Public Kaggle dataset: `bhavyadhingra00020/top-100-social-media-influencers-2024-countrywise` (Apache 2.0).
            - Cleaned catalog (`creators_clean.csv`): **9,952** creators across 67 named countries (+ 150 rows with missing country) after dropping duplicate `all-countries` files, deduping, and filtering followers ≥ 50K and 0 < ER ≤ 10%.
            - India subset (excluding TikTok): **203** rows (Instagram 95, Threads 93, YouTube 15).

            #### Honest limitations
            1. **No real pricing data:** `ranking_cost_inr` uses the illustrative follower-tier CPM table above — actual sponsorship fees vary heavily by deliverable, exclusivity, geography, and creator demand.
            2. **CSV `est_cost_inr` circularity avoided:** The original `est_cost_inr` in `creators_clean.csv` uses actual ER (`followers/1000 * 200 * er/2`), which would make `pred_eng / est_cost_inr` collapse to `pred_er / actual_er` and reward overprediction error. We keep it for reference only and rank strictly on follower-tier CPM.
            3. **No `potential_reach` target:** Reach is ~30% of followers in this dataset (leakage), so the model predicts engagement rate only.
            4. **Out-of-fold scoring & global bands:** Creator predictions are 5-fold out-of-fold to avoid in-sample optimism. Error bands come from the global held-out split (`n=1,991`), not India alone. Portfolio low/high sums per-creator bounds (conservative correlated-error range).
            5. **Source data artifacts & India size:** All Indian Instagram (10.8M+) and YouTube (13.0M+) rows in the dataset are mega-tier, so budgets under ₹10L select Threads creators (72.5K–844.7K). Five Indian rows report `ER ≤ 0.05%` in the source CSV and are flagged for manual verification. No live scraping or real-time metrics are used.
            """
        )


if __name__ == "__main__":
    main()
