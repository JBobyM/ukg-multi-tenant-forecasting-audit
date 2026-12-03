# UKG teardown: does the shared model know when it might be wrong?

UKG published two engineering posts about forecasting across customers with one shared model. The results look promising, but both focus on point-forecast accuracy. I wanted to investigate another question: how reliable are the prediction intervals, particularly for customers the model has never seen?

I rebuilt a similar setup using public grocery sales data and added an evaluation of per-tenant coverage, including on unseen stores.

![Per-tenant coverage of 90% conformal intervals: in-distribution stores (left), held-out tenants before and after recalibration (right)](results/plots/coverage_by_store.png)

This is an independent experiment. I don't have access to UKG's internal data or models. Their results are quoted from their public posts; everything else comes from this repository.

## What UKG published

Two posts from May 2026 motivated this project:

1. [Foundation Models for Workforce Management](https://www.ukg.com/company/newsroom/engineering-blog/foundation-models-workforce-management): A shared Transformer trained across five retail customers beat a traditional ML baseline on four. It also outperformed a customer-specific model on a sixth, unseen customer.
2. [Building Generalizable Labor Intelligence](https://www.ukg.com/company/newsroom/engineering-blog/building-generalizable-labor-intelligence): UKG describes gradient-boosted forecasting and a unified model across two grocery retailers that performed close to separate retailer-specific models.

Neither post reports prediction-interval coverage or calibration. That matters for staffing: under-forecasting can leave a store short-staffed, while over-forecasting wastes labor budget. I wanted to see whether a shared model's uncertainty estimates are as reliable for individual tenants as they look overall.

## What I built

I used the Corporación Favorita grocery sales dataset from Kaggle, through a [public Hugging Face mirror](https://huggingface.co/datasets/t4tiana/store-sales-time-series-forecasting).

The experiment covers 54 stores, 33 product families, and about 1.05 million daily sales rows. I treat each store as a tenant, with promotions and holidays serving as special-event features.

I compared two LightGBM setups, both trained on `log1p(sales)`:

- One model per store.
- One unified model across all stores, using store identity, type, and cluster as features.

Features include 7-, 14-, and 28-day lags, rolling means, calendar fields, promotion counts, and holiday flags. Training runs through March 2017, calibration uses April–May, and testing covers June 29 to August 15.

For the zero-shot experiment, I excluded nine stores (every sixth store) from unified-model training. The model had never seen their sales data. This is my stand-in for an unseen customer.

I built split-conformal intervals on the log scale and compared pooled calibration with tenant-specific recalibration. For the latter, the forecasting model stays frozen; I re-estimate only the calibration quantile using the new store's first 28 days.

It's a similar idea to UKG's LoRA adapters: keep the shared model frozen, adjust only a small tenant-specific piece. Here that piece is the calibration quantile instead of model weights.

I report RMSLE and volume-weighted WAPE for point forecasts, alongside empirical coverage and interval width for the prediction intervals.

## What I found

The unified model beat the store-specific models on all 45 in-distribution stores: mean RMSLE was 0.372 versus 0.489. On the nine unseen stores, it performed better on six, with RMSLE of 0.380 versus 0.408.

There is a caveat: zero-shot WAPE was tied at 0.150 for both approaches. The RMSLE improvement came mainly from smaller product families, not the biggest sellers.

![Unified vs per-store RMSLE by store: negative means unified is better, red bars are held-out tenants](results/plots/point_error_diff_by_store.png)

Coverage is more interesting. Pooled 90% intervals achieved 91.2% coverage in-distribution and 91.4% on unseen stores. But coverage across those nine stores ranged from 86.7% to 95.3%. The average hides tenants whose intervals miss too often and others whose intervals are wider than necessary.

Using the first 28 days of a new store's data for recalibration reduced mean absolute coverage error from 2.5 to 1.1 percentage points. The intervals also became slightly narrower. Coverage differed by observation type: 95.2% on event and promotion rows, compared with 88.3% on ordinary rows.

Two stores illustrate the difference:

- **Store 24:** The unified model was 2.9% worse. This was the second-largest held-out store and the most stable one. Its own-data model was already strong.
- **Store 18:** The unified model was 35.9% better. It was the most volatile held-out store, with many zero-sales days and a strong holiday effect.

Sharing data helped most where a store's own history was less informative. It didn't help everyone.

Full results are in `results/results_summary.md`, the CSVs in `results/`, and the plots in `results/plots/`.

## Limitations

- All stores belong to one grocery chain and share promotions, holidays, and supply chains. Transfer here is probably easier than across unrelated UKG customers.
- Store-specific models used 250 boosting rounds versus 600 for the unified model, to keep the 54-model run manageable on CPU. Some of the in-distribution improvement may come from this difference. On zero-shot performance, I'd call the unified model competitive, not dominant.
- I used one holdout group and one test window. Store-level coverage is estimated from 1,584 rows, with roughly 1.5 percentage points of sampling noise.
- I didn't reproduce the Transformer experiment. I focused on the gradient-boosted and unified-model results that could be examined with public data.

## Run it

Download `train.csv`, `stores.csv`, and `holidays_events.csv` from the [dataset mirror](https://huggingface.co/datasets/t4tiana/store-sales-time-series-forecasting) and place them in `data/`. The files aren't committed to this repository (about 122 MB).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/run_pipeline.py   # about 10 minutes on a small VM
.venv/bin/python src/make_plots.py
```

Outputs go to `results/`: summaries, per-store CSVs, and plots.
