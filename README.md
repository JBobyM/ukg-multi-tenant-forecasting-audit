# UKG teardown: does the shared model know when it might be wrong?

A reproduction and audit of the multi-customer forecasting setup described
in UKG's engineering blog, built on public grocery data. The point forecasts
reproduce UKG's qualitative results. The contribution is the scoreboard
their posts leave out: prediction intervals, per-tenant coverage, and what
happens to both on a customer the model has never seen.

![Per-tenant coverage of 90% conformal intervals — in-distribution stores (left) and held-out tenants, zero-shot vs after 28-day  recalibration (right)](results/plots/coverage_by_store.png)

Nothing here uses UKG data or UKG models. UKG's numbers below are theirs,
quoted from their posts. Every other number is from the code in this repo.

## What UKG published

Two posts, both published May 28, 2026 and updated October 20, 2026:

1. "Foundation Models for Workforce Management"
   (https://www.ukg.com/company/newsroom/engineering-blog/foundation-models-workforce-management)
   One shared Transformer over employee work-event sequences, pretrained
   once, then adapted per task with LoRA adapters on a frozen base. Trained
   on five retail customers (12.6M rows), it beat a strong traditional ML
   baseline on four of five customers and cut average prediction error by
   2.7%. Zero-shot on one unseen customer, it beat a traditional model
   trained on that customer's own 1.7M rows.

2. "Building Generalizable Labor Intelligence"
   (https://www.ukg.com/company/newsroom/engineering-blog/building-generalizable-labor-intelligence)
   A gradient-boosted model with domain features beat neural approaches on
   one retailer. Seven special-event features (promotions, holidays) cut
   event-day error by 6.3 and 2.1 percentage points at two grocery
   retailers. One unified model across two grocery retailers matched
   per-retailer models within 1 to 2 percentage points.

Both posts report point error only. No prediction intervals, no
calibration, no coverage, and no analysis of the one customer in five
where the shared model lost. A labor forecast drives staffing decisions,
where the cost of being wrong is asymmetric: under-forecast and the store
is understaffed, over-forecast and labor budget is wasted. That is the gap
this project tests.

## What I built

Data: Corporación Favorita grocery sales, the Kaggle "Store Sales - Time
Series Forecasting" dataset (train.csv, stores.csv, holidays_events.csv),
downloaded from a public Hugging Face mirror of the Kaggle files:
https://huggingface.co/datasets/t4tiana/store-sales-time-series-forecasting
Original source: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
Full data: 3,000,888 rows, 54 stores, 33 product families, daily from
2013-01-01 to 2017-08-15. Analysis window 2016-01-01 onward: 1,054,944
rows. Stores play the role of tenants, product families are the forecast
series, promotions and national holidays are the special events. This
mirrors UKG's grocery retailer setup closely.

Models: LightGBM trained on log1p(sales), in two configurations matching
UKG's Layer 1 and Layer 3: one model per store, and one unified model
across stores with store identity, store type and cluster as features.
Features: lags (7, 14, 28 days), rolling means (7, 28 days), calendar
features, promotion counts, national-holiday and event flags.

Protocol:
- Train 2016-01-01 to 2017-03-31. Calibration 2017-04-01 to 2017-05-31.
  Test 2017-06-29 to 2017-08-15.
- Zero-shot test: nine stores (store_nbr divisible by 6) are excluded from
  the unified model's training entirely. For those stores the unified
  model is compared against per-store models trained on each store's own
  history, the same comparison UKG ran on their unseen customer.
- Intervals: split-conformal on the log scale, so intervals are
  multiplicative on the sales scale. Three variants: a pooled quantile
  from calibration data (in-distribution), the same pooled approach
  applied zero-shot to held-out stores, and per-tenant recalibration,
  where only the conformal quantile is re-estimated on the new store's
  first 28 days (2017-06-01 to 2017-06-28) with the model frozen. That
  last variant is the uncertainty analogue of UKG's LoRA adapter: a cheap
  per-tenant layer on a shared frozen base.

Metric: RMSLE, the official Kaggle metric for this dataset. It is
scale-free across stores and families and handles zero-sales days.
Volume-weighted WAPE is reported alongside it in the results.

## What I found

Point error first, because it is UKG's scoreboard. The unified model won
on all 45 in-distribution stores (mean RMSLE 0.372 vs 0.489 for per-store
models, median margin 3.7%) and on 6 of the 9 unseen stores (mean RMSLE
0.380 vs 0.408, median margin 0.3%). On event rows it won in both
settings. On volume-weighted WAPE the zero-shot comparison is a tie
(0.150 vs 0.150): the RMSLE advantage comes from smaller families, not
from the big sellers. Qualitatively this is UKG's story: sharing helps,
including on tenants the model never saw, but not everywhere.

![Unified vs per-store RMSLE by store — negative is unified better; red bars are the held-out tenants](results/plots/point_error_diff_by_store.png)

Coverage is where the pooled average misleads. Pooled zero-shot coverage
looks healthy: 91.4% on nominal 90% intervals, nearly identical to the
in-distribution 91.2%. Per tenant it is a spread, not a number: zero-shot
90% coverage ranges from 86.7% to 95.3% across the nine unseen stores.
One tenant gets intervals that miss almost twice as often as promised,
another gets intervals far wider than needed, and the average hides both.
Recalibrating only the conformal quantile on 28 days of the new tenant's
own data, model frozen, cuts the mean absolute deviation from nominal
coverage roughly in half (2.5 to 1.1 percentage points at the 90% level,
3.7 to 1.8 at the 80% level) and slightly narrows the intervals (median
relative width 1.43 to 1.37). Coverage also splits by row type: zero-shot
intervals covered 95.2% of event and promotion rows but only 88.3% of
ordinary rows, so a single pooled quantile misallocates width across the
rows a scheduler cares about most.

Failure case: store 24, where zero-shot transfer lost to the own-data
model by 2.9% RMSLE. It is the second largest held-out store and the most
stable (lowest daily sales CV, 0.206; holiday lift only 2.8%), its
own-data model is already the best of the nine, and the unified model is
not biased there (mean log residual +0.012). Pooled data has little to
add to a tenant whose own history already suffices, so shared patterns
mostly add variance. The largest transfer gain sits at the opposite
extreme: store 18, the most volatile held-out store (CV 0.599, 34.7%
zero-sales rows, 43.1% holiday lift), where the unified model beat the
own-data model by 35.9%. Transfer gains concentrate where a tenant's own
data is thin or unstable. UKG's four-of-five result likely has the same
structure, and the fifth customer is the interesting one.

Full tables and plots: `results/results_summary.md`, `results/*.csv`,
`results/plots/`.

## Limitations

- Stores in one Ecuadorian grocery chain are not separate companies. They
  share promotions, holidays and supply chains, so transfer here is
  probably easier than across UKG's distinct customers, and the
  zero-shot results should be read as a best case.
- Per-store models use a smaller LightGBM configuration than the unified
  model (250 rounds, 31 leaves vs 600 rounds, 63 leaves) to keep the
  54-model sweep fast on CPU. Some of the unified model's in-distribution
  margin may reflect that asymmetry. The zero-shot margins are small
  enough that the honest summary is "competitive", not "dominant".
- One holdout group, one test window, one dataset. Per-store coverage is
  estimated from 1,584 rows per store, so individual store coverages
  carry roughly plus or minus 1.5 percentage points of sampling noise.
- Conformal intervals are built on the log scale and assume residuals are
  exchangeable between calibration and test. The April-to-August gap and
  the June recalibration window both strain that assumption, which is
  part of what the recalibration variant is measuring.
- The sequence-model (foundation model) half of UKG's first post is not
  replicated. The MVP covers their GBDT and unified-model results, which
  are the parts with published numbers a public dataset can check.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# place train.csv, stores.csv, holidays_events.csv in data/
# (source linked above; data files are not committed, ~122 MB total)
.venv/bin/python src/run_pipeline.py   # about 10 minutes on a small VM
.venv/bin/python src/make_plots.py
```

Outputs land in `results/`: `summary.json`, `point_errors_by_store.csv`,
`coverage_by_store.csv`, `coverage_summary.csv`,
`heldout_store_diagnostics.csv`, `test_predictions.csv`,
`results_summary.md`, and `plots/`.
