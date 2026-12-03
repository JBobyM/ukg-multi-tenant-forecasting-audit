"""
UKG teardown MVP: multi-store grocery forecasting, unified vs per-store models,
zero-shot transfer to held-out stores, and a split-conformal coverage audit.

Mirrors the setup in UKG's engineering blog posts:
  - "Foundation Models for Workforce Management" (shared model, LoRA adapters,
    zero-shot test on an unseen customer)
  - "Building Generalizable Labor Intelligence" (GBDT baseline, special-event
    features, one unified model across retailers)

Our addition: prediction intervals and coverage, which the posts never report.

Data: Corporacion Favorita, Kaggle "Store Sales - Time Series Forecasting"
(train.csv / stores.csv / holidays_events.csv), public Hugging Face mirror
(t4tiana/store-sales-time-series-forecasting).

Protocol
--------
- Analysis window: 2016-01-01 to 2017-08-15 (lags computed on full history).
- Train:      2016-01-01 to 2017-03-31
- Calibrate:  2017-04-01 to 2017-05-31  (split-conformal quantiles, in-dist)
- Recal slice for held-out tenants: 2017-06-01 to 2017-06-28
  (conformal quantile only, base model frozen; the "calibration layer")
- Test:       2017-06-29 to 2017-08-15  (all coverage variants scored here)
- Held-out store group (zero-shot tenants): store_nbr % 6 == 0
  (stores 6, 12, 18, 24, 30, 36, 42, 48, 54). Deterministic, not cherry-picked.

Models: LightGBM on log1p(sales), so the point metric is RMSLE, the official
Kaggle metric for this dataset (scale-free across stores and product families,
well defined with zero-sales days).
"""

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

SEED = 42
TRAIN_END = "2017-03-31"
CAL_END = "2017-05-31"
RECAL_END = "2017-06-28"
WINDOW_START = "2016-01-01"

FEATURES_UNIFIED = [
    "store_nbr", "family", "cluster", "store_type",
    "dow", "day", "month", "dayofyear", "weekofyear", "is_weekend",
    "lag7", "lag14", "lag28", "rmean7", "rmean28",
    "onpromotion", "is_holiday", "is_event",
]
FEATURES_PER_STORE = [c for c in FEATURES_UNIFIED if c != "store_nbr"]

LGB_PARAMS = dict(
    objective="regression",
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=50,
    feature_fraction=0.9,
    bagging_fraction=0.9,
    bagging_freq=1,
    seed=SEED,
    num_threads=4,
    verbose=-1,
)


def conformal_quantile(abs_resid: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile with the standard finite-sample correction."""
    n = len(abs_resid)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(abs_resid, level, method="higher"))


def rmsle(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.log1p(y) - np.log1p(np.clip(p, 0, None))) ** 2)))


def wape(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sum(np.abs(y - p)) / np.sum(y)) if np.sum(y) > 0 else np.nan


def load_and_feature() -> pd.DataFrame:
    t0 = time.time()
    train = pd.read_csv(
        DATA / "train.csv",
        parse_dates=["date"],
        dtype={"store_nbr": "int16", "family": "category",
               "sales": "float32", "onpromotion": "float32"},
    )
    stores = pd.read_csv(DATA / "stores.csv")
    hol = pd.read_csv(DATA / "holidays_events.csv", parse_dates=["date"])

    # National special-event days: holidays, transfers, additional/bridge days, events.
    nat = hol[(hol["locale"] == "National")
              & (hol["type"].isin(["Holiday", "Transfer", "Additional", "Bridge", "Event"]))]
    event_dates = set(nat["date"].dt.normalize())

    df = train.merge(
        stores.rename(columns={"type": "store_type"})[["store_nbr", "store_type", "cluster"]],
        on="store_nbr", how="left",
    )
    df["store_type"] = df["store_type"].astype("category")
    df["cluster"] = df["cluster"].astype("category")
    df["onpromotion"] = df["onpromotion"].fillna(0)

    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    df["sales"] = df["sales"].astype("float64")  # float64 for stable cumsums
    grp = df.groupby(["store_nbr", "family"], observed=True)
    df["lag7"] = grp["sales"].shift(7)
    df["lag14"] = grp["sales"].shift(14)
    df["lag28"] = grp["sales"].shift(28)
    # Rolling means of the 1-day-shifted series via the groupby cumsum trick
    # (vectorised; groupby.transform with rolling lambdas is far too slow here).
    s1 = grp["sales"].shift(1)
    cs = s1.groupby([df["store_nbr"], df["family"]], observed=True).cumsum()
    cs7 = cs.groupby([df["store_nbr"], df["family"]], observed=True).shift(7)
    cs28 = cs.groupby([df["store_nbr"], df["family"]], observed=True).shift(28)
    df["rmean7"] = (cs - cs7) / 7.0
    df["rmean28"] = (cs - cs28) / 28.0

    d = df["date"].dt
    df["dow"] = d.dayofweek.astype("int8")
    df["day"] = d.day.astype("int8")
    df["month"] = d.month.astype("int8")
    df["dayofyear"] = d.dayofyear.astype("int16")
    df["weekofyear"] = d.isocalendar().week.astype("int8")
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["is_holiday"] = df["date"].dt.normalize().isin(event_dates).astype("int8")
    df["is_event"] = ((df["is_holiday"] == 1) | (df["onpromotion"] > 0)).astype("int8")
    df["y_log"] = np.log1p(df["sales"].astype("float64"))

    df = df[df["date"] >= WINDOW_START].dropna(
        subset=["lag7", "lag14", "lag28", "rmean7", "rmean28"]).reset_index(drop=True)
    for c in ["lag7", "lag14", "lag28", "rmean7", "rmean28"]:
        df[c] = df[c].astype("float32")
    df = df.drop(columns=[c for c in ["id"] if c in df.columns])
    print(f"[data] {len(df):,} rows, {df.store_nbr.nunique()} stores, "
          f"{df.family.nunique()} families, {df.date.min().date()} to {df.date.max().date()} "
          f"({time.time() - t0:.0f}s)")
    return df


def fit_model(frame: pd.DataFrame, features: list, rounds: int = 600,
              params: dict | None = None) -> lgb.Booster:
    ds = lgb.Dataset(frame[features], label=frame["y_log"],
                     categorical_feature=["family", "cluster", "store_type"]
                     + (["store_nbr"] if "store_nbr" in features else []))
    return lgb.train(params or LGB_PARAMS, ds, num_boost_round=rounds)


# Per-store models see ~15k rows each; 600 rounds there is wasted compute.
LGB_PARAMS_SMALL = dict(LGB_PARAMS, learning_rate=0.07, num_leaves=31,
                        min_data_in_leaf=30)


def predict(model: lgb.Booster, frame: pd.DataFrame, features: list) -> np.ndarray:
    return np.expm1(model.predict(frame[features])).clip(min=0)


def main() -> None:
    t_start = time.time()
    df = load_and_feature()
    df["group"] = np.where(df["store_nbr"] % 6 == 0, "heldout", "indist")
    heldout_stores = sorted(df.loc[df.group == "heldout", "store_nbr"].unique())
    indist_stores = sorted(df.loc[df.group == "indist", "store_nbr"].unique())
    print(f"[split] held-out tenants: {heldout_stores}")

    train = df[df.date <= TRAIN_END]
    cal = df[(df.date > TRAIN_END) & (df.date <= CAL_END)]
    recal = df[(df.date > CAL_END) & (df.date <= RECAL_END)]
    test = df[df.date > RECAL_END]
    print(f"[split] train {len(train):,} | cal {len(cal):,} | recal {len(recal):,} | test {len(test):,}")

    # ---------------- Models ----------------
    print("[model] unified (all stores) ...")
    m_all = fit_model(train, FEATURES_UNIFIED)
    print("[model] unified (training tenants only, for zero-shot) ...")
    m_zs = fit_model(train[train.group == "indist"], FEATURES_UNIFIED)

    print("[model] per-store models (own-data baselines) ...")
    per_store = {}
    for i, s in enumerate(sorted(df.store_nbr.unique())):
        per_store[int(s)] = fit_model(train[train.store_nbr == s], FEATURES_PER_STORE,
                                      rounds=250, params=LGB_PARAMS_SMALL)
        if (i + 1) % 10 == 0:
            rss = Path("/proc/self/status").read_text().split("VmRSS:")[1].split("\n")[0]
            print(f"  per-store {i + 1}/54 done, RSS{rss}, {time.time() - t_start:.0f}s")

    # ---------------- Predictions on cal / recal / test ----------------
    # Per-store predictions vectorised store by store:
    def add_preds_fast(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[["date", "store_nbr", "family", "group", "sales",
                     "onpromotion", "is_holiday", "is_event"]].copy()
        is_held = (out["group"] == "heldout").to_numpy()
        pred_u = predict(m_all, frame, FEATURES_UNIFIED)
        pred_z = predict(m_zs, frame, FEATURES_UNIFIED)
        out["pred_unified"] = np.where(is_held, pred_z, pred_u)
        own = np.empty(len(frame))
        for s, idx in frame.groupby("store_nbr", observed=True).groups.items():
            pos = frame.index.get_indexer(idx)
            own[pos] = predict(per_store[int(s)], frame.loc[idx], FEATURES_PER_STORE)
        out["pred_own"] = own
        return out

    cal_p = add_preds_fast(cal)
    recal_p = add_preds_fast(recal)
    test_p = add_preds_fast(test)
    test_p.to_csv(RESULTS / "test_predictions.csv", index=False)

    # ---------------- Scoreboard 1: point error ----------------
    rows = []
    for s, sub in test_p.groupby("store_nbr", observed=True):
        ev = sub[sub.is_event == 1]
        rows.append(dict(
            store=int(s), group=sub.group.iloc[0],
            rmsle_unified=rmsle(sub.sales, sub.pred_unified),
            rmsle_own=rmsle(sub.sales, sub.pred_own),
            wape_unified=wape(sub.sales, sub.pred_unified),
            wape_own=wape(sub.sales, sub.pred_own),
            rmsle_unified_event=rmsle(ev.sales, ev.pred_unified) if len(ev) else np.nan,
            rmsle_own_event=rmsle(ev.sales, ev.pred_own) if len(ev) else np.nan,
            n_test=len(sub), n_event=int(sub.is_event.sum()),
        ))
    pe = pd.DataFrame(rows)
    pe["rmsle_diff_pct"] = 100 * (pe.rmsle_unified - pe.rmsle_own) / pe.rmsle_own
    pe.to_csv(RESULTS / "point_errors_by_store.csv", index=False)

    # ---------------- Scoreboard 2: conformal coverage ----------------
    def log_resid(frame: pd.DataFrame) -> np.ndarray:
        return np.abs(np.log1p(frame.sales) - np.log1p(frame.pred_unified))

    q_in = {a: conformal_quantile(log_resid(cal_p[cal_p.group == "indist"]), a)
            for a in (0.20, 0.10)}
    # Zero-shot quantiles: residuals of the training-tenants-only model (m_zs)
    # on the training tenants' calibration rows. Same calibration tenants,
    # but the correct model's residuals.
    cal_ind = cal[cal.group == "indist"]
    zs_cal_resid = np.abs(np.log1p(cal_ind.sales)
                          - np.log1p(predict(m_zs, cal_ind, FEATURES_UNIFIED)))
    q_zs = {a: conformal_quantile(zs_cal_resid, a) for a in (0.20, 0.10)}
    q_recal = {}
    for s, sub in recal_p[recal_p.group == "heldout"].groupby("store_nbr", observed=True):
        q_recal[int(s)] = {a: conformal_quantile(log_resid(sub), a) for a in (0.20, 0.10)}

    def interval(frame: pd.DataFrame, q: float):
        lo = np.expm1(np.log1p(frame.pred_unified) - q).clip(lower=0)
        hi = np.expm1(np.log1p(frame.pred_unified) + q)
        return lo, hi

    cov_rows = []
    for s, sub in test_p.groupby("store_nbr", observed=True):
        rec = dict(store=int(s), group=sub.group.iloc[0], n_test=len(sub))
        if sub.group.iloc[0] == "indist":
            for a, nom in ((0.20, 80), (0.10, 90)):
                lo, hi = interval(sub, q_in[a])
                rec[f"cov{nom}_global"] = float(np.mean((sub.sales >= lo) & (sub.sales <= hi)))
                rec[f"width{nom}_rel"] = float(np.median((hi - lo) / np.maximum(sub.pred_unified, 1)))
        else:
            for a, nom in ((0.20, 80), (0.10, 90)):
                lo, hi = interval(sub, q_zs[a])
                rec[f"cov{nom}_zeroshot"] = float(np.mean((sub.sales >= lo) & (sub.sales <= hi)))
                rec[f"width{nom}_zeroshot_rel"] = float(np.median((hi - lo) / np.maximum(sub.pred_unified, 1)))
                lo, hi = interval(sub, q_recal[int(s)][a])
                rec[f"cov{nom}_recal"] = float(np.mean((sub.sales >= lo) & (sub.sales <= hi)))
                rec[f"width{nom}_recal_rel"] = float(np.median((hi - lo) / np.maximum(sub.pred_unified, 1)))
        cov_rows.append(rec)
    cov = pd.DataFrame(cov_rows)
    cov.to_csv(RESULTS / "coverage_by_store.csv", index=False)

    # Aggregate coverage (row-weighted), the headline numbers
    def agg_cov(frame: pd.DataFrame, qmap, key: str) -> dict:
        out = {}
        for a, nom in ((0.20, 80), (0.10, 90)):
            if callable(qmap):
                q = qmap(frame, a)
            else:
                q = qmap[a]
            lo = np.expm1(np.log1p(frame.pred_unified) - q).clip(lower=0)
            hi = np.expm1(np.log1p(frame.pred_unified) + q)
            out[f"cov{nom}_{key}"] = float(np.mean((frame.sales >= lo) & (frame.sales <= hi)))
            out[f"width{nom}_{key}_rel"] = float(np.median((hi - lo) / np.maximum(frame.pred_unified, 1)))
        return out

    agg = {}
    agg.update(agg_cov(test_p[test_p.group == "indist"], q_in, "indist_global"))
    agg.update(agg_cov(test_p[test_p.group == "heldout"], q_zs, "heldout_zeroshot"))
    recal_rows_list = []
    for s, sub in test_p[test_p.group == "heldout"].groupby("store_nbr", observed=True):
        recal_rows_list.append(agg_cov(sub, lambda f, a, s=int(s): q_recal[s][a], "x"))
    recal_agg = {}
    for k in recal_rows_list[0]:
        vals = [r[k] for r in recal_rows_list]
        ns = [len(test_p[(test_p.group == "heldout") & (test_p.store_nbr == s)])
              for s in heldout_stores]
        recal_agg[k.replace("_x", "_heldout_recal")] = float(np.average(vals, weights=ns))
    agg.update(recal_agg)
    pd.DataFrame([agg]).T.rename(columns={0: "value"}).to_csv(RESULTS / "coverage_summary.csv")

    # ---------------- Scoreboard 3: failure diagnostic ----------------
    diag_rows = []
    daily = (df.groupby(["store_nbr", "date"], observed=True)["sales"].sum()
             .rename("daily_sales").reset_index())
    for s in heldout_stores:
        sub = daily[daily.store_nbr == s]
        tr = df[(df.store_nbr == s) & (df.date <= TRAIN_END)]
        pe_s = pe[pe.store == s].iloc[0]
        diag_rows.append(dict(
            store=int(s),
            rmsle_unified_zs=pe_s.rmsle_unified, rmsle_own=pe_s.rmsle_own,
            rmsle_diff_pct=pe_s.rmsle_diff_pct,
            mean_daily_sales=float(sub.daily_sales.mean()),
            cv_daily_sales=float(sub.daily_sales.std() / sub.daily_sales.mean()),
            zero_share=float((tr.sales == 0).mean()),
            promo_row_share=float((tr.onpromotion > 0).mean()),
            promo_sales_share=float(tr.loc[tr.onpromotion > 0, "sales"].sum() / tr.sales.sum()),
            holiday_sales_lift=float(
                tr[tr.is_holiday == 1].groupby("date").sales.sum().mean()
                / max(tr[tr.is_holiday == 0].groupby("date").sales.sum().mean(), 1e-9) - 1),
        ))
    diag = pd.DataFrame(diag_rows).sort_values("rmsle_diff_pct", ascending=False)
    diag.to_csv(RESULTS / "heldout_store_diagnostics.csv", index=False)

    # In-dist context for the same stats (medians), for the diagnosis
    ctx = {}
    for s in indist_stores:
        tr = df[(df.store_nbr == s) & (df.date <= TRAIN_END)]
        sub = daily[daily.store_nbr == s]
        ctx[s] = dict(cv=float(sub.daily_sales.std() / sub.daily_sales.mean()),
                      zero_share=float((tr.sales == 0).mean()),
                      promo_sales_share=float(
                          tr.loc[tr.onpromotion > 0, "sales"].sum() / max(tr.sales.sum(), 1e-9)))
    ctx_df = pd.DataFrame(ctx).T

    summary = dict(
        heldout_stores=heldout_stores,
        point_indist=dict(
            stores_unified_wins=int((pe[pe.group == "indist"].rmsle_diff_pct < 0).sum()),
            stores_total=int((pe.group == "indist").sum()),
            median_diff_pct=float(pe[pe.group == "indist"].rmsle_diff_pct.median()),
            mean_rmsle_unified=float(pe[pe.group == "indist"].rmsle_unified.mean()),
            mean_rmsle_own=float(pe[pe.group == "indist"].rmsle_own.mean()),
        ),
        point_heldout=dict(
            stores_unified_zs_wins=int((pe[pe.group == "heldout"].rmsle_diff_pct < 0).sum()),
            stores_total=int((pe.group == "heldout").sum()),
            median_diff_pct=float(pe[pe.group == "heldout"].rmsle_diff_pct.median()),
            mean_rmsle_unified_zs=float(pe[pe.group == "heldout"].rmsle_unified.mean()),
            mean_rmsle_own=float(pe[pe.group == "heldout"].rmsle_own.mean()),
        ),
        coverage=agg,
        conformal_quantiles=dict(q_in=q_in, q_zs=q_zs,
                                 q_recal={str(k): v for k, v in q_recal.items()}),
        worst_heldout_store=diag.iloc[0].to_dict(),
        indist_context_medians={c: float(ctx_df[c].median()) for c in ctx_df.columns},
        runtime_sec=time.time() - t_start,
    )
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    print(f"[done] total runtime {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
