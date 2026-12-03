# UKG teardown: does the shared model know when it might be wrong?

UKG wrote two engineering posts about forecasting across customers with one
shared model. The results look good, but both posts only report point error.
Nobody checks the prediction intervals. So I rebuilt their setup on public
grocery data and added the part they left out: per-tenant coverage, including
on a customer the model had never seen.

![Per-tenant coverage of 90% conformal intervals: in-distribution stores (left), held-out tenants before and after recalibration (right)](results/plots/coverage_by_store.png)

No UKG data or models here. Their numbers are quoted from their posts.
Everything else comes from the code in this repo.

## What UKG published

Two posts, both from May 2026:

1. "Foundation Models for Workforce Management"
   (https://www.ukg.com/company/newsroom/engineering-blog/foundation-models-workforce-management)
   A shared Transformer trained on five retail customers beat a traditional
   ML baseline on four of them. On a sixth, unseen customer, it still beat a
   model trained on that customer's own data.
2. "Building Generalizable Labor Intelligence"
   (https://www.ukg.com/company/newsroom/engineering-blog/building-generalizable-labor-intelligence)
   A gradient-boosted model with special-event features, and one unified
   model across two grocery retailers that matched per-retailer models
   within a point or two.

Neither post reports intervals, calibration, or coverage. Neither looks at
the one customer where the shared model lost. That matters if the forecast
drives staffing. Under-forecast and the store is short-staffed. Over-forecast
and you burn labor budget. I wanted to see which one happens, and for whom.

## What I built

I used the Corporación Favorita grocery data from Kaggle (train.csv,
stores.csv, holidays_events.csv), via a public mirror:
https://huggingface.co/datasets/t4tiana/store-sales-time-series-forecasting

54 stores, 33 product families, daily sales from 2016 onward in my window
(about 1.05M rows). Stores are the tenants. Promotions and holidays play
the role of UKG's special events.

Two LightGBM setups, trained on log1p(sales):

- one model per store
- one unified model for all stores, with store identity, type, and cluster
  as features

Features are lags (7, 14, 28 days), rolling means, calendar fields,
promotion counts, and holiday flags. Train to March 2017, calibrate on
April-May, test June 29 to August 15.

For the zero-shot test, I held out nine stores (every sixth one) from the
unified model's training completely. It had never seen them. That's my
stand-in for UKG's unseen customer.

Intervals are split-conformal, built on the log scale. I tried three
versions: one pooled quantile for everyone, the same pooled quantile on the
held-out stores, and a per-tenant version where only the quantile is
re-estimated on the new store's first 28 days. Model frozen. Think of it as
a LoRA-style adapter, except it only adjusts the uncertainty, not the
weights.

Scoring is RMSLE (the Kaggle metric for this data), with volume-weighted
WAPE alongside.

## What I found

On point error, UKG's story holds up. The unified model beat the per-store
models on all 45 in-distribution stores (mean RMSLE 0.372 vs 0.489) and on
6 of the 9 unseen stores (0.380 vs 0.408). Honest caveat: on WAPE the
zero-shot comparison is a tie, 0.150 vs 0.150. The RMSLE win comes from the
smaller product families, not the big sellers.

![Unified vs per-store RMSLE by store: negative means unified is better, red bars are held-out tenants](results/plots/point_error_diff_by_store.png)

Coverage is the interesting part. Pooled, the zero-shot intervals look
fine: 91.4% coverage on 90% intervals, almost the same as in-distribution
(91.2%). Per tenant, it's a spread, not a number: 86.7% to 95.3% across the
nine unseen stores. One tenant misses almost twice as often as promised.
Another gets intervals it doesn't need. The average hides both.

The 28-day recalibration fixes a good chunk of that. Mean coverage error
drops from 2.5 to 1.1 points at the 90% level, and the intervals get
slightly narrower, not wider. Coverage also splits by row type: event and
promotion rows covered at 95.2%, ordinary rows at 88.3%. One pooled quantile
doesn't fit both.

Two stores tell the story:

- Store 24 is where transfer lost, by 2.9%. It's the second-largest held-out
  store and the most stable one. Its own-data model was already the best of
  the nine, so pooled data mostly added variance.
- Store 18 is the opposite. Most volatile held-out store, lots of zero-sales
  days, big holiday lift. There the unified model won by 35.9%.

Sharing helps most where a tenant's own data is thin or messy. UKG's
four-out-of-five result probably has the same shape, and the fifth customer
is the one I'd want to read about.

Full numbers: `results/results_summary.md`, the CSVs in `results/`, and
`results/plots/`.

## Limitations

- These stores belong to one chain. They share promotions, holidays, and
  supply chains, so transfer here is probably easier than across UKG's
  separate customers. Read the zero-shot results as a best case.
- The per-store models got a smaller LightGBM config (250 rounds vs 600) to
  keep the 54-model run fast on CPU. Some of the in-distribution margin may
  come from that, not from sharing. Zero-shot, I'd call the unified model
  competitive, not dominant.
- One holdout group, one test window. Coverage per store is estimated from
  1,584 rows, so give or take about 1.5 points of noise.
- I didn't replicate the Transformer half of UKG's first post. I stuck to
  the GBDT and unified-model results, since those are the ones with numbers
  a public dataset can actually check.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# place train.csv, stores.csv, holidays_events.csv in data/
# (source linked above; data files are not committed, ~122 MB total)
.venv/bin/python src/run_pipeline.py   # about 10 minutes on a small VM
.venv/bin/python src/make_plots.py
```

Outputs land in `results/`: summaries, per-store CSVs, and plots.
