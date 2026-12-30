# AGENTS.md — Spend It Right Design & Honesty Rules

- **Palette:** White/light theme only (`#FFFFFF` background, `#F4F6F8` / `#F8FAFC` subtle surfaces, `#E5E7EB` hairline borders, `#111827` primary text, `#4B5563` / `#6B7280` secondary text, `#0F766E` teal accent).
- **Typography:** Max **2 font families** (clean sans-serif for UI/headings + monospace only for tabular/formula bits if needed). No decorative display fonts.
- **Headings:** **No pills, badges, or eyebrows above headings.** Keep headings clean and direct.
- **Honest numbers only:** Zero invented metrics, zero fabricated ROI/pricing, zero hardcoded benchmark claims. Show negative uplifts, wide uncertainty bands, and data artifacts transparently.
- **Simulated pricing:** Label follower-tier CPM cost as **simulated / illustrative pricing (not real creator rates)** everywhere cost is displayed. Original CSV `est_cost_inr` is reference-only and never used for ranking (actual-ER circularity).
- **Model discipline:** Predict engagement rate (`er`, %) trained on `log1p(er)`. Never predict `potential_reach` (leakage). Never change model, data, or pricing inside UI-only changes.
- **Responsiveness:** Must remain crisp and overflow-free at both **390px** (mobile) and **1280px** (desktop).
- **HTML rendering:** Never pass indented HTML lines to `st.markdown(..., unsafe_allow_html=True)` — always strip leading whitespace via `_html()` so Markdown never turns markup into code blocks.
