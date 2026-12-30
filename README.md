# Spend It Right — Creator Budget Planner

**EnCode 2027 (IIT Guwahati):** Enter a campaign budget (INR), goal, niche, platform, and market to get a diversified creator shortlist with predicted engagement rate, empirical 80% uncertainty bands, estimated cost, and plain-language selection reasons.

- **Live demo:** `[TBD — add Streamlit Community Cloud URL before submission]`
- **Screenshot:** `[TBD — add docs/screenshot.png after final UI polish]`

---

## Setup

Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
uv venv .venv
.venv\Scripts\activate      # Windows (macOS/Linux: source .venv/bin/activate)
uv pip install -r requirements.txt
streamlit run app.py
```

Or with standard `python`:

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Optional CLI checks:

```bash
python day1.py         # re-downloads raw data, rebuilds creators_clean.csv, prints validation table
python recommender.py  # verifies validation parity, residual bands, and sample budget invariants
```

---

## Data Source

- **Dataset:** [Top 100 Social Media Influencers 2024 Countrywise](https://www.kaggle.com/datasets/bhavyadhingra00020/top-100-social-media-influencers-2024-countrywise) (Kaggle, **Apache 2.0**, no login required via API download URL in `day1.py`).
- **Cleaned catalog (`creators_clean.csv`):** **9,952** creators across **67 named countries** (+ 150 rows with missing country) after dropping duplicate `all-countries` CSVs, deduplicating on `(name, platform, country)`, and filtering `followers >= 50,000` and `0 < ER <= 10%`.
  - Platform totals: Instagram `5,258` · YouTube `1,973` · Threads `1,401` · TikTok `1,320`.
  - **India default scope (TikTok excluded):** **203** rows — Instagram `95` · Threads `93` · YouTube `15`.
- **No scraping:** uses only the static public dataset above.

---

## Model & Recommender Approach

1. **Target (no leakage):** predicts **engagement rate (`er`, in %)** — **never `potential_reach`**, which is ~30% of followers in this dataset (target leakage).
2. **Skew-aware training:** trains on `log1p(er)` and maps predictions back via `expm1(pred).clip(min=0)`. Raw-ER training loses to the median baseline because ER is heavily right-skewed.
3. **Features (4):** `log_followers` (imputed + standardized), `platform`, `niche`, `country` (imputed + one-hot encoded).
4. **Model selection:** `HistGradientBoostingRegressor(random_state=42)` outperformed both the median baseline and `Ridge` (and beat `RandomForest`, which scored ~`1.10` MAE on these 4 features).
5. **Out-of-fold catalog scoring:** creator-level `pred_er` comes from **5-fold out-of-fold** predictions so no creator is scored by a model trained on its own observed ER.
6. **Non-leaky cost estimate (`ranking_cost_inr`):** uses an **illustrative follower-tier CPM only** — **NOT real creator pricing**:
   | Follower Tier | CPM Estimate (INR / 1K followers) |
   |---|---:|
   | micro (`<100K`) | ₹250 |
   | mid (`100K–1M`) | ₹200 *(day1.py base rate)* |
   | macro (`1M–10M`) | ₹150 |
   | mega (`10M+`) | ₹100 |
   
   *Why we do **not** rank on the CSV's original `est_cost_inr`:* `day1.py` defined `est_cost_inr = (followers / 1000 * 200 * (er / 2)).round()`, which depends on **actual `er`**. Ranking by `pred_eng / est_cost_inr` cancels `followers` and collapses to `0.1 * (pred_er / actual_er)`, rewarding model overprediction errors instead of creator value. `est_cost_inr` is preserved in the CSV and table view for reference only — never used for ranking.
7. **Two-pass greedy knapsack optimizer (`recommender.py`):** ranks affordable creators by campaign goal (`engagement` = est. engagements/₹, `awareness` = followers/₹, `balanced` = 50/50 normalized blend). Pass 1 fills greedily while strictly enforcing `max_per_niche` (default `2`). Only if unspent budget remains *and* another eligible creator fits, Pass 2 relaxes **only** `max_per_niche` by `+1` at a time — never exceeding budget and never violating excluded niches, platforms, minimum followers, or `max_creators`. Pass-2 picks are clearly tagged in both explanations and UI badges.
8. **Plain-language explanations:** top 2 feature drivers via leave-one-feature-at-baseline deltas on the fitted `HistGradientBoosting` pipeline, reported against the modal/median training baseline (`Instagram/other`).
9. **Decision & robustness checks in the UI:**
   - **Optimizer vs naive baseline:** compares the greedy shortlist against a naive *biggest followers first* baseline under identical budget, filters, niche cap, and simulated CPM (both evaluated with our model's predicted ER).
   - **CPM sensitivity:** live `-50% / Base / +50%` multiplier over the illustrative follower-tier CPM table (explicitly labelled simulated pricing, not real rates).
   - **Brand-safety & audience filters:** optional excluded niches, minimum followers, and total creator cap (defaults off), applied identically to both optimizer and baseline.

---

## Validation Results

Held-out **80/20 split** (`random_state=42`, `n = 1,991`), predicting engagement rate (`er`, %):

| Model | MAE (ER pts) | Median AE |
|---|---:|---:|
| Baseline (median ER) | 1.090 | 0.500 |
| Ridge | 1.033 | 0.596 |
| HistGradientBoosting | **1.016** | **0.566** |

**Held-out error pattern (`seed=42`, `n = 1,991`):**
- **60.6%** over-predicted (`y_pred > y_true`) vs **39.4%** under-predicted (`y_pred < y_true`).
- Median residual (`actual − predicted`): **`-0.187` ER pts**; mean residual: **`+0.318` ER pts**.
- High-ER tail (`actual ER > 5%`, `n = 111`): mean actual **`6.93%`** vs mean predicted **`1.49%`** (regression-to-mean compression on 4 features).

**Optimizer vs naive baseline (*biggest followers first*, India excl. TikTok, `max_per_niche=2`, engagement goal):**

| Budget | Spent / Unspent | Optimizer | Naive Baseline | Total Eng. Uplift | Eng./Lakh Uplift | Niche Cap Relaxed? |
|---:|---:|---|---|---:|---:|---|
| ₹5L | ₹4.97L / ₹0.03L | 12 creators · 21,404 eng. (4,305/L) | 4 creators · 20,324 eng. (4,108/L) | +5.3% | +4.8% | No (`2`) |
| **₹10L** | **₹9.95L / ₹0.05L** | **22 creators · 40,819 eng. (4,102/L)** | **12 creators · 37,727 eng. (3,817/L)** | **+8.2%** | **+7.5%** | **Yes (`2 → 4`, 7 pass-2)** |
| **₹25L** | **₹24.95L / ₹0.05L** | **7 creators · 482,104 eng. (19,320/L)** | **2 creators · 399,631 eng. (15,986/L)** | **+20.6%** | **+20.9%** | **No (`2`)** |
| ₹50L | ₹49.92L / ₹0.08L | 10 creators · 1,062,011 eng. (21,273/L) | 2 creators · 590,299 eng. (11,817/L) | +79.9% | +80.0% | No (`2`) |
| ₹100L | ₹99.85L / ₹0.15L | 7 creators · 2,226,682 eng. (22,300/L) | 2 creators · 1,142,271 eng. (11,423/L) | +94.9% | +95.2% | No (`2`) |

*Honest note on ₹10L:* before adding Pass 2, the single-pass `max_per_niche=2` cap exhausted mid-tier Threads creators at `₹5.69L` spend (`₹4.31L` unspent, **`-38.4%`** total engagements vs naive, though `+7.1%` eng./lakh). Pass 2 relaxes **only** `max_per_niche` (`2 → 4`, adding 7 Threads creators; brand-safety, platform, follower, and max-creator constraints stay intact), bringing spend to `₹9.95L` (`99.5%`) and lifting total engagements to **`+8.2%`** (`+7.5%` eng./lakh). Note: the naive baseline remains single-pass with the original `max_per_niche=2` cap.

**Empirical 80% held-out residual bands** (10th–90th percentile of `y_true - y_pred`, clipped at `ER >= 0`):

| Scope | Held-out `n` | `q10` (ER pts) | `q90` (ER pts) |
|---|---:|---:|---:|
| Global (all platforms) | 1,991 | -0.957 | +2.377 |
| Instagram | 1,036 | -1.207 | +3.003 |
| YouTube | 392 | -0.709 | +2.248 |
| TikTok | 265 | -0.542 | +1.558 |
| Threads | 298 | -0.509 | +0.681 |

---

## Honest Limitations

- **Pricing is an estimate, not real market pricing:** `ranking_cost_inr` is a simple illustrative follower-tier CPM schedule. Real sponsorship fees depend on deliverable format, exclusivity, usage rights, seasonality, and creator negotiation. Original CSV `est_cost_inr` is also a formula estimate (and circular if used for ranking).
- **Small India pool (`203` rows, excl. TikTok):** India contains Instagram `95`, Threads `93`, and only `15` YouTube creators. All Indian Instagram (`10.8M+`) and YouTube (`13.0M+`) rows in this top-100 dataset are mega-tier, so budgets under ₹10L only fit Threads creators (`72.5K–844.7K`).
- **Source ER outliers / artifacts:** 5 of the 203 Indian rows report `ER <= 0.05%` in the source CSV (e.g., Virat Kohli, Alia Bhatt at `0.02%`). Ranking ignores actual ER completely, and affected rows are flagged in the UI for manual verification.
- **Missing metadata:** `creators_clean.csv` has **3,172** rows with missing `topic` (bucketed to `other`, making `other` the largest niche at `3,494` rows), **150** rows with missing `country`, and **9** rows with missing `name`.
- **Global residual calibration:** Uncertainty bands are calibrated on the global 20% held-out split (`n = 1,991`), not India alone. Portfolio low/high totals sum per-creator 10th–90th percentile bounds (a conservative correlated-error range).
- **Static dataset:** no live scraping, audience authenticity checks, or brand-safety screening.

---

## Repo Structure

```text
app.py                  # Streamlit UI (presets, allocation charts, Plan A compare, detail expanders, polish)
recommender.py          # ER model validation, 5-fold OOF scoring, residual bands, two-pass greedy knapsack
day1.py                 # Raw Kaggle download, cleaning, baseline-vs-model verification
creators_clean.csv      # Cleaned catalog (9,952 rows; est_cost_inr labelled as estimate only)
requirements.txt        # pandas, scikit-learn, numpy, streamlit
AGENTS.md               # Design, typography, honesty, and pricing-label guardrails
.streamlit/config.toml  # Light theme configuration
```
