# Results summary

All numbers below were produced by `src/run_pipeline.py` (seed 42) on the
Corporación Favorita data described in the README. Test window for every
score: 2017-06-29 to 2017-08-15 (85,536 store-family-day rows).

## Point error (RMSLE, lower is better)

| Setting | Unified model | Own-data per-store model | Verdict |
|---|---|---|---|
| In-distribution, 45 stores (mean RMSLE) | 0.372 | 0.489 | unified wins on 45 of 45 stores, median margin 3.7% |
| Zero-shot, 9 held-out stores (mean RMSLE) | 0.380 | 0.408 | unified wins on 6 of 9 stores, median margin 0.3% |
| Event rows only, in-distribution | 0.290 | 0.440 | unified better |
| Event rows only, zero-shot | 0.312 | 0.347 | unified better |
| Zero-shot, volume-weighted WAPE | 0.150 | 0.150 | statistical tie |

Per-store detail: `point_errors_by_store.csv`.

## Coverage of split-conformal intervals (log scale)

| Setting | 80% interval | 90% interval | Median relative width (90%) |
|---|---|---|---|
| In-distribution, pooled quantile | 82.2% | 91.2% | 1.43 |
| Zero-shot on held-out stores, pooled quantile | 81.6% | 91.4% | 1.43 |
| Zero-shot after 28-day per-tenant recalibration | 80.8% | 90.5% | 1.37 |

The pooled numbers look fine. The per-tenant numbers are the finding:

| Per-store 90% coverage, held-out stores | Zero-shot | Recalibrated |
|---|---|---|
| Range across the 9 stores | 86.7% to 95.3% | 88.0% to 93.0% |
| Mean absolute deviation from 90% | 2.5 pp | 1.1 pp |
| Mean absolute deviation from 80% (80% intervals) | 3.7 pp | 1.8 pp |

Coverage also splits by row type: on held-out stores, zero-shot 90% intervals
covered 95.2% of event/promotion rows but only 88.3% of ordinary rows.

Per-store detail: `coverage_by_store.csv`.

## Failure diagnostic: store 24

Store 24 is where zero-shot transfer hurt most: unified RMSLE 0.337 vs
own-data 0.328 (2.9% worse). Its profile explains why. It is the second
largest held-out store (17,799 mean daily sales), with the lowest daily
sales volatility of the group (CV 0.206 vs an in-distribution median of
0.281), a low zero-sales share (11.4%), and almost no holiday lift (2.8%).
Its own-data model is already the best of the nine (RMSLE 0.328), and the
unified model shows no systematic bias there (mean log residual +0.012).
There is little for pooled data to add, so shared patterns mostly add noise.

The mirror image is store 18, where the unified model beat the own-data
model by 35.9%: the most volatile held-out store (CV 0.599), the highest
zero-sales share (34.7%), and a 43.1% holiday lift. Transfer gains
concentrate exactly where a tenant's own data is thin or unstable.

Full diagnostics: `heldout_store_diagnostics.csv`.

## Plots

- `plots/coverage_by_store.png`: per-store 90% coverage, in-distribution
  and held-out (zero-shot vs recalibrated).
- `plots/intervals_store24_grocery1.png`: forecast and 90% intervals for
  the failure store's largest family, before and after recalibration.
- `plots/point_error_diff_by_store.png`: unified vs per-store RMSLE
  difference for all 54 stores.
