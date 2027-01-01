# Spend It Right — Creator Budget Planner

**EnCode 2027 (IIT Guwahati):** Enter a campaign budget (INR), goal, niche, platform, and market to get a diversified creator shortlist with predicted engagement rate, empirical 80% uncertainty bands, estimated cost, and plain-language selection reasons.

- **Live demo:** https://spend-it-right-53rjmpmdz5duqmgwc83q9z.streamlit.app
- **Screenshot:**

![Spend It Right — ₹25L default view](docs/screenshot.png)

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

Naive baseline uses the same niche-cap relaxation as the optimizer.

| Budget | Optimizer Spent / Exp. Eng. | Opt Cap Relaxed? | Fair-Naive Spent / Exp. Eng. | Naive Cap Relaxed? | Total Eng. Uplift | Eng./Lakh Uplift |
|---:|---|---|---|---:|---:|---:|
| ₹5L | ₹4.97L / 21,404 (12 cr) | No (`2`) | ₹4.95L / 20,324 (4 cr) | No (`2`) | +5.3% | +4.8% |
| **₹10L** | **₹9.95L / 40,819 (22 cr)** | **Yes (`2 → 4`, 7 pass-2)** | **₹9.88L / 37,727 (12 cr)** | **No (`2`)** | **+8.2%** | **+7.5%** |
| **₹25L** | **₹24.95L / 482,104 (7 cr)** | **No (`2`)** | **₹25.00L / 399,631 (2 cr)** | **No (`2`)** | **+20.6%** | **+20.9%** |
| ₹50L | ₹49.92L / 1,062,011 (10 cr) | No (`2`) | ₹49.95L / 590,299 (2 cr) | No (`2`) | +79.9% | +80.0% |
| ₹100L | ₹99.85L / 2,226,682 (7 cr) | No (`2`) | ₹100.00L / 1,142,271 (2 cr) | No (`2`) | +94.9% | +95.2% |

*Notes:* Both sides call the identical `_greedy_fill_two_pass()` routine (same budget, filters, initial cap, and pass-2 +1 relaxation rule); only sort order differs (optimizer by predicted engagements/₹, naive by followers descending). In the multi-niche default sweep above, the naive baseline already fills 98.8%–100.0% of each budget in Pass 1 and never triggers relaxation.

**Single-niche presets under the same fair baseline (honest results):**

| Preset (India excl. TikTok) | Optimizer Exp. Eng. (Cap) | Fair-Naive Exp. Eng. (Cap) | Total Eng. Uplift |
|---|---|---|---|
| `D2C skincare launch ₹4L` (`beauty_fashion`, engagement) | 14,342 (`2 → 10`) | 14,342 (`2 → 10`) | **+0.0%** *(both select all 10 affordable creators)* |
| `Entertainment push ₹25L` (`entertainment`, balanced) | 437,365 (`2 → 16`) | 399,628 (`2`, not relaxed) | **+9.4%** |
| `Sports awareness ₹50L` (`sports`, awareness) | 633,357 (`2 → 4`) | 632,247 (`2 → 3`) | **+0.2%** |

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
docs/screenshot.png     # Live ₹25L default view screenshot
requirements.txt        # pandas, scikit-learn, numpy, streamlit, altair
AGENTS.md               # Design, typography, honesty, and pricing-label guardrails
.streamlit/config.toml  # Light theme configuration
```
