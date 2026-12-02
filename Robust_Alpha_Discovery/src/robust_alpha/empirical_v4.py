"""Exploratory, survivorship-aware cohort experiment on real vendor observations.

The 2015 cohort is sampled before fetching its subsequent price paths. Delisted
securities are retained. These are vendor histories, not certified PIT records.
No simulated prices, current constituent lists, or final V2/V3 holdouts are used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

from robust_alpha.data.history_store import Archive, RequestFailed, write_json
from robust_alpha.data.research_contract import digest_file, identity

ROOT = Path(__file__).resolve().parents[2]
FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST"
FACTORS = [
    "reversal_5",
    "reversal_20",
    "low_vol_20",
    "momentum_120_20",
    "low_turn_20",
    "intraday_reversal",
]


def factor_names(cfg: dict) -> list[str]:
    return cfg.get("factors", FACTORS)


def config(path: Path) -> dict:
    result = yaml.safe_load(path.read_text(encoding="utf-8"))
    result["config_sha256"] = digest_file(path)
    if result["data"]["end"] > "2023-12-31":
        raise ValueError("This exploratory protocol cannot access the 2024+ holdout.")
    return result


def cached_bootstrap(archive: Archive, previous: Path, endpoint: str, **params) -> pd.DataFrame:
    """Copy a verified existing raw/Parquet pair; never mutate the original archive."""
    descriptor = {"source": "baostock", "endpoint": endpoint, "params": params, "archive_schema": 1}
    key = identity(descriptor)
    checkpoint = previous / "checkpoint.json"
    state = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else {}
    item = state.get(key)
    if key not in archive.state and item and item["status"] == "complete":
        for kind in ("raw", "parquet"):
            source = previous / item[kind]
            if digest_file(source) != item[kind + "_sha256"]:
                raise ValueError("Bootstrap archive hash mismatch")
            target = archive.root / item[kind]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        archive.record(key, item)
    return archive.get("baostock", endpoint, **params)


def acquire(cfg: dict, *, limit: int | None = None) -> None:
    d = cfg["data"]
    directory = ROOT / d["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    archive = Archive(ROOT / d["archive"], direct=True, pause=d["pause"], timeout=d["timeout"])
    if any("10001011" in item.get("error", "") for item in archive.state.values()):
        raise RequestFailed("Recorded provider denial 10001011; no further BaoStock requests")
    previous = ROOT / d["bootstrap_archive"]
    universe = cached_bootstrap(archive, previous, "universe", day=d["cohort_date"])
    universe = universe[universe.code.str.match(r"^(sh\.60|sz\.00|sz\.30)\d{4}$")].copy()
    universe["sampling_key"] = universe.code.map(
        lambda code: hashlib.sha256(f"{cfg['seed']}:{code}".encode()).hexdigest()
    )
    selected = universe.sort_values("sampling_key").head(d["assets"]).reset_index(drop=True)
    cohort_path = directory / "cohort.csv"
    payload = selected.to_csv(index=False).encode("utf-8")
    if cohort_path.exists() and cohort_path.read_bytes() != payload:
        raise ValueError("Cohort changed; use a new experiment directory")
    cohort_path.write_bytes(payload)
    # Freeze choices before any subsequent quote download or outcome calculation.
    protocol = {
        "config": cfg,
        "cohort_sha256": digest_file(cohort_path),
        "status": "EXPLORATORY_ONLY",
    }
    frozen = directory / "protocol.json"
    if frozen.exists() and json.loads(frozen.read_text("utf-8")) != protocol:
        raise ValueError("Frozen acquisition protocol changed")
    write_json(frozen, protocol)
    calendar = cached_bootstrap(
        archive, previous, "calendar", start_date=d["start"], end_date=d["end"]
    )
    calendar.to_parquet(directory / "calendar.parquet", index=False)
    basic = cached_bootstrap(archive, previous, "basic")
    basic[basic.code.isin(selected.code)].to_parquet(directory / "lifecycle.parquet", index=False)

    def fetch_one(code: str) -> int:
        quotes = archive.get(
            "baostock",
            "quotes",
            code=code,
            fields=FIELDS,
            start_date=d["start"],
            end_date=d["end"],
            frequency="d",
            adjustflag="3",
        )
        if quotes.empty:
            raise RequestFailed("Empty history for a member of the historical cohort")
        archive.get("baostock", "adjustment", code=code, start_date="1990-01-01", end_date=d["end"])
        return len(quotes)

    failures = []
    for i, code in enumerate(selected.code[:limit], start=1):
        try:
            count = fetch_one(code)
            print(f"{i}/{len(selected)} {code}: {count} quotes", flush=True)
        except RequestFailed as exc:
            failures.append({"code": code, "error": str(exc)})
            print(f"{i} {code}: FAILED {exc}", flush=True)
            if "10001011" in str(exc):
                raise
        write_json(
            directory / "acquisition_status.json",
            {
                "requested": len(selected),
                "visited": i,
                "failures": failures,
                "updated_at": datetime.now(UTC).isoformat(),
                "status": "EXPLORATORY_ONLY",
            },
        )
    if failures:
        raise RuntimeError(f"{len(failures)} failed stocks; retained in acquisition_status.json")


def read_partition(cfg: dict, endpoint: str, **params) -> pd.DataFrame:
    """Offline only: missing or corrupted partitions stop research."""
    root = ROOT / cfg["data"]["archive"]
    state = json.loads((root / "checkpoint.json").read_text(encoding="utf-8"))
    key = identity(
        {"source": "baostock", "endpoint": endpoint, "params": params, "archive_schema": 1}
    )
    item = state.get(key, {})
    if item.get("status") != "complete":
        raise ValueError(f"Incomplete acquisition: {endpoint} {params}")
    for kind in ("raw", "parquet"):
        if digest_file(root / item[kind]) != item[kind + "_sha256"]:
            raise ValueError(f"Corrupted {endpoint} partition")
    return pd.read_parquet(root / item["parquet"])


def prepare_panel(cfg: dict) -> pd.DataFrame:
    if cfg["data"].get("source") == "qlib_public":
        from robust_alpha.data.qlib_public import prepare_public_panel

        return prepare_public_panel(cfg)
    d = cfg["data"]
    directory = ROOT / d["directory"]
    cohort = pd.read_csv(directory / "cohort.csv")
    if len(cohort) != d["assets"] or cohort.code.duplicated().any():
        raise ValueError("Invalid cohort")
    calendar = pd.read_parquet(directory / "calendar.parquet")
    dates = pd.DatetimeIndex(
        pd.to_datetime(calendar.loc[calendar.is_trading_day.eq("1"), "calendar_date"])
    )
    dates = dates.sort_values()
    if dates.empty or dates.has_duplicates:
        raise ValueError("Invalid independent calendar")
    pieces = []
    for code in cohort.code:
        q = read_partition(
            cfg,
            "quotes",
            code=code,
            fields=FIELDS,
            start_date=d["start"],
            end_date=d["end"],
            frequency="d",
            adjustflag="3",
        )
        q["date"] = pd.to_datetime(q["date"])
        if q.date.duplicated().any() or not q.date.isin(dates).all():
            raise ValueError(f"Duplicate or out-of-calendar quotes: {code}")
        q = q.set_index("date").reindex(dates).rename_axis("date").reset_index()
        q["asset"] = code
        for col in FIELDS.split(","):
            if col not in {"date", "code"}:
                q[col] = pd.to_numeric(q[col], errors="coerce")
        a = read_partition(cfg, "adjustment", code=code, start_date="1990-01-01", end_date=d["end"])
        if a.empty:
            raise ValueError(f"Missing adjustment history: {code}; do not assume factor=1")
        a["date"] = pd.to_datetime(a.dividOperateDate)
        a["factor"] = pd.to_numeric(a.backAdjustFactor, errors="raise")
        a = a.sort_values("date")
        if a.date.duplicated().any() or not a.factor.gt(0).all():
            raise ValueError(f"Invalid adjustment events: {code}")
        q = pd.merge_asof(q, a[["date", "factor"]], on="date", direction="backward")
        q["observed"] = (
            q.tradestatus.eq(1)
            & q.volume.gt(0)
            & q.amount.gt(0)
            & q[["open", "high", "low", "close"]].gt(0).all(axis=1)
        )
        # Unit audit is independent of subsequent returns and does not repair prices.
        vwap = q.amount / q.volume
        tolerance = 0.02 + q.high * 0.002
        bad_unit = q.observed & ((vwap < q.low - tolerance) | (vwap > q.high + tolerance))
        if bad_unit.any():
            raise ValueError(
                f"OHLC/amount/volume unit inconsistency: {code}, {bad_unit.sum()} rows"
            )
        for col in ("open", "high", "low", "close"):
            q[f"research_{col}"] = (q[col] * q.factor).where(q.observed)
        q["turn_fraction"] = q.turn / 100.0
        pieces.append(q.drop(columns="code"))
    return (
        pd.concat(pieces, ignore_index=True).sort_values(["asset", "date"]).reset_index(drop=True)
    )


def features_and_labels(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Calendar-aligned, trailing-only features; future labels never gate eligibility."""
    p = panel.sort_values(["asset", "date"]).copy()
    r = cfg["research"]
    chunks = []
    for _, q in p.groupby("asset", sort=True):
        q = q.copy()
        close = q.research_close
        segment = q.get("price_segment", pd.Series(0, index=q.index))
        ret = np.log(close / close.shift(1)).where(segment.eq(segment.shift(1)))
        q["reversal_5"] = -np.log(close / close.shift(5))
        q["reversal_20"] = -np.log(close / close.shift(20))
        q["low_vol_20"] = -ret.rolling(20, min_periods=20).std()
        q["momentum_120_20"] = np.log(close.shift(20) / close.shift(120))
        q["low_turn_20"] = -q.turn_fraction.where(q.observed).rolling(20, min_periods=20).mean()
        volume = q.get("volume", pd.Series(np.nan, index=q.index)).where(q.observed)
        q["volume_shock_20"] = -np.log(volume / volume.shift(1).rolling(20, min_periods=20).mean())
        q["intraday_reversal"] = -np.log(q.research_close / q.research_open)
        q["adv_20"] = q.amount.where(q.observed).rolling(20, min_periods=20).mean()
        history = q.observed.rolling(r["min_history"], min_periods=r["min_history"]).sum()
        known_status = q.isST.eq(0) if cfg["data"].get("source") != "qlib_public" else True
        q["eligible"] = (
            history.eq(r["min_history"])
            & segment.eq(segment.shift(120))
            & known_status
            & q.adv_20.ge(r["min_adv_cny"])
            & q[factor_names(cfg)].notna().all(axis=1)
        )
        start, end = 1, r["horizon"] + 1
        q["entry_date"] = q.date.shift(-start)
        q["exit_date"] = q.date.shift(-end)
        # Vendor end-of-day timestamps are not independently certified availability.
        q["label_available_at"] = q.exit_date + pd.Timedelta(hours=18)
        valid = q.observed.shift(-start, fill_value=False) & q.observed.shift(
            -end, fill_value=False
        )
        valid &= segment.shift(-start).eq(segment.shift(-end))
        q["target"] = (q.research_open.shift(-end) / q.research_open.shift(-start) - 1).where(valid)
        chunks.append(q)
    p = pd.concat(chunks).sort_values(["date", "asset"]).reset_index(drop=True)
    for f in factor_names(cfg):
        # Cross-sectional preprocessing uses eligibility at decision time only.
        p[f"x_{f}"] = p[f].where(p.eligible).groupby(p.date).rank(pct=True) * 2 - 1
    current = p.eligible & p.target.notna()
    target_group = p.target.where(current).groupby(p.date)
    p["train_y"] = (
        (p.target - target_group.transform("mean")) / target_group.transform("std")
    ).where(current)
    return p


def block_summary(values: pd.Series, cfg: dict) -> dict:
    """Date-clock HAC and bootstrap keep missing sessions at their original positions."""
    a = np.asarray(values, dtype=float)
    good = np.isfinite(a)
    n = int(good.sum())
    result = {
        "mean": np.nan,
        "n_dates": n,
        "hac_se": np.nan,
        "hac_t": np.nan,
        "hac_p": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "positive_share": np.nan,
    }
    if n < 3:
        return result
    mean = float(a[good].mean())
    residual = np.where(good, a - mean, 0.0)
    lags = min(cfg["research"]["hac_lags"], len(a) - 1)
    variance_sum = float(residual @ residual)
    for lag in range(1, lags + 1):
        variance_sum += 2 * (1 - lag / (lags + 1)) * float(residual[lag:] @ residual[:-lag])
    se = np.sqrt(max(0, variance_sum) * n / (n - 1)) / n
    t = mean / se if se > 0 else np.nan
    rng = np.random.default_rng(cfg["seed"])
    size = cfg["research"]["bootstrap_block"]
    repeats = cfg["research"]["bootstrap_repeats"]
    draws = []
    for _ in range(repeats):
        starts = rng.integers(0, len(a), size=int(np.ceil(len(a) / size)))
        idx = ((starts[:, None] + np.arange(size)) % len(a)).ravel()[: len(a)]
        sampled = a[idx]
        if np.isfinite(sampled).any():
            draws.append(float(np.nanmean(sampled)))
    low, high = np.quantile(draws, [0.025, 0.975])
    result.update(
        mean=mean,
        hac_se=se,
        hac_t=t,
        hac_p=2 * stats.norm.sf(abs(t)),
        ci_low=low,
        ci_high=high,
        positive_share=float((a[good] > 0).mean()),
    )
    return result


def daily_metrics(p: pd.DataFrame, signals: list[str], cfg: dict) -> pd.DataFrame:
    rows = []
    for date, cross in p[p.eligible].groupby("date", sort=True):
        valid_label = cross.target.notna()
        # All available methods share the identical current and valid-label universe.
        for signal in signals:
            valid = valid_label & cross[signal].notna()
            score, target = cross.loc[valid, signal], cross.loc[valid, "target"]
            pearson, rankic = np.nan, np.nan
            if (
                len(score) >= cfg["research"]["min_assets"]
                and score.nunique() > 1
                and target.nunique() > 1
            ):
                pearson = float(score.corr(target))
                rankic = float(score.rank().corr(target.rank()))
            rows.append(
                {
                    "date": date,
                    "signal": signal,
                    "pearson_ic": pearson,
                    "rank_ic": rankic,
                    "n_eligible": len(cross),
                    "n_labels": int(valid.sum()),
                    "label_coverage": float(valid.sum() / len(cross)),
                }
            )
    # Preserve all sessions even when the eligibility cross section is empty.
    grid = pd.MultiIndex.from_product([sorted(p.date.unique()), signals], names=["date", "signal"])
    return pd.DataFrame(rows).set_index(["date", "signal"]).reindex(grid).reset_index()


def metric_summary(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for signal, q in daily.groupby("signal", sort=True):
        row = {"signal": signal, **block_summary(q.rank_ic, cfg)}
        row["pearson_ic"] = q.pearson_ic.mean()
        row["ic_std"] = q.rank_ic.std()
        row["daily_icir"] = row["mean"] / row["ic_std"] if row["ic_std"] > 0 else np.nan
        row["mean_assets"] = q.n_labels.mean()
        row["label_coverage"] = q.label_coverage.mean()
        rows.append(row)
    result = pd.DataFrame(rows)
    # Keep unavailable/empty-selection methods in the declared family at p=1.
    result["holm_p"] = multipletests(result.hac_p.fillna(1), method="holm")[1]
    return result


def training_set(p: pd.DataFrame, test_start: pd.Timestamp, cfg: dict) -> pd.DataFrame:
    days = pd.DatetimeIndex(sorted(p.loc[p.date < test_start, "date"].unique()))
    days = days[-cfg["research"]["train_sessions"] :]
    cutoff = test_start  # midnight before first test day's closing features are known
    result = p[
        p.date.isin(days) & p.eligible & p.train_y.notna() & (p.label_available_at < cutoff)
    ].copy()
    if result.empty or result.label_available_at.max() >= cutoff:
        raise ValueError("No mature historical training labels")
    return result


def validation_set(p: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    r = cfg["research"]
    result = p[p.date.gt(r["development_end"]) & p.date.le(r["validation_end"])].copy()
    mature = result.label_available_at.le(
        pd.Timestamp(r["validation_end"]) + pd.Timedelta(hours=18)
    )
    result.loc[~mature, "target"] = np.nan
    return result


def fit_models(train: pd.DataFrame, cfg: dict) -> dict:
    columns = [f"x_{f}" for f in factor_names(cfg)]
    x, y = train[columns], train.train_y
    weights = 1 / train.groupby("date").date.transform("size")
    weights = weights / weights.mean()
    models = {
        "ridge": Ridge(alpha=cfg["research"]["ridge_alpha"]),
        "hgb": HistGradientBoostingRegressor(
            **cfg["research"]["boosting"], early_stopping=False, random_state=cfg["seed"]
        ),
    }
    with threadpool_limits(limits=2):
        for model in models.values():
            model.fit(x, y, sample_weight=weights)
    return models


def quantile_diagnostics(
    p: pd.DataFrame, signals: list[str], cfg: dict, *, calendar=None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Conditional observed-label diagnostics, never a cash or execution backtest."""
    rows = []
    for date, cross in p[p.eligible].groupby("date", sort=True):
        benchmark = cross.target.mean()
        for signal in signals:
            if cross[signal].notna().sum() < cfg["research"]["min_assets"]:
                continue
            # Sort and assign groups before looking at whether future returns exist.
            ordered = cross.sort_values([signal, "asset"], kind="stable")
            buckets = np.minimum(np.arange(len(ordered)) * 5 // len(ordered), 4) + 1
            for bucket in range(1, 6):
                group = ordered.loc[buckets == bucket]
                rows.append(
                    {
                        "date": date,
                        "signal": signal,
                        "quantile": bucket,
                        "mean_forward_return": group.target.mean(),
                        "benchmark": benchmark,
                        "n_selected": len(group),
                        "n_labels": int(group.target.notna().sum()),
                        "label_coverage": group.target.notna().mean(),
                    }
                )
    daily = pd.DataFrame(rows)
    summary = (
        daily.groupby(["signal", "quantile"])
        .agg(
            mean_forward_return=("mean_forward_return", "mean"),
            benchmark=("benchmark", "mean"),
            label_coverage=("label_coverage", "mean"),
            n_dates=("date", "size"),
            mean_selected=("n_selected", "mean"),
        )
        .reset_index()
    )
    top = daily[daily["quantile"].eq(5)].copy()
    top["active_forward_return"] = top.mean_forward_return - top.benchmark
    cost_rows = []
    for signal, q in top.groupby("signal"):
        clock = sorted(p.date.unique()) if calendar is None else sorted(calendar)
        values = q.set_index("date").active_forward_return.reindex(clock)
        summary_stats = block_summary(values, cfg)
        for cost in cfg["research"]["round_trip_cost_bps"]:
            cost_rows.append(
                {
                    "signal": signal,
                    "round_trip_cost_bps": cost,
                    "gross_active_bps_per_5d": summary_stats["mean"] * 10000,
                    "after_haircut_bps_per_5d": summary_stats["mean"] * 10000 - cost,
                    "ci_low_bps_after_haircut": summary_stats["ci_low"] * 10000 - cost,
                    "ci_high_bps_after_haircut": summary_stats["ci_high"] * 10000 - cost,
                    "label_coverage_top": q.label_coverage.mean(),
                    "interpretation": "conditional forward-return diagnostic; no NAV",
                }
            )
    return daily, summary, pd.DataFrame(cost_rows)


def run(cfg: dict) -> None:
    out = ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "run_status.json", {"status": "running", "config_sha256": cfg["config_sha256"]}
    )
    panel = prepare_panel(cfg)
    panel.to_parquet(ROOT / cfg["data"]["directory"] / "panel.parquet", index=False)
    p = features_and_labels(panel, cfg)
    p.to_parquet(ROOT / cfg["data"]["directory"] / "features.parquet", index=False)
    r = cfg["research"]
    validation = validation_set(p, cfg)
    screening = metric_summary(
        daily_metrics(validation, [f"x_{f}" for f in factor_names(cfg)], cfg), cfg
    )
    screening["selected"] = screening["mean"].gt(0) & screening.holm_p.le(0.05)
    screening.to_csv(out / "validation_screening.csv", index=False)
    selected = screening.loc[screening.selected, "signal"].tolist()
    write_json(
        out / "selection.json",
        {
            "selected": selected,
            "decision": "2019 validation only",
            "config_sha256": cfg["config_sha256"],
        },
    )
    p["ensemble"] = p[selected].mean(axis=1) if selected else np.nan
    fits = []
    test_predictions = []
    columns = [f"x_{f}" for f in factor_names(cfg)]
    for year in r["test_years"]:
        test = p[p.date.dt.year.eq(year) & p.eligible].copy()
        test_start = p.loc[p.date.dt.year.eq(year), "date"].min()
        train = training_set(p, test_start, cfg)
        models = fit_models(train, cfg)
        for name, model in models.items():
            path = out / "models" / f"{year}_{name}.joblib"
            path.parent.mkdir(exist_ok=True)
            joblib.dump(model, path)
            with threadpool_limits(limits=2):
                test[name] = model.predict(test[columns])
            fits.append(
                {
                    "year": year,
                    "model": name,
                    "train_start": train.date.min(),
                    "train_end": train.date.max(),
                    "last_mature_label": train.label_available_at.max(),
                    "fit_cutoff": test_start,
                    "test_start": test_start,
                    "test_end": test.date.max(),
                    "n_train": len(train),
                    "n_predict": len(test),
                    "model_sha256": digest_file(path),
                }
            )
        test["fit_cutoff"] = test_start
        test["fold"] = year
        test["decision_time"] = test.date + pd.Timedelta(hours=18)
        test_predictions.append(test)
        print(
            f"{year}: train={len(train)} predicted={len(test)} "
            f"mature_through={train.label_available_at.max()}",
            flush=True,
        )
    pred = pd.concat(test_predictions).sort_values(["date", "asset"]).reset_index(drop=True)
    signals = columns + ["ensemble", "ridge", "hgb"]
    # Include test calendar sessions even if no asset is currently eligible.
    evaluation_grid = p[p.date.dt.year.isin(r["test_years"])][
        ["date", "asset", "eligible", "target"]
    ]
    evaluation = evaluation_grid.merge(
        pred[["date", "asset", *signals]], on=["date", "asset"], how="left", validate="one_to_one"
    )
    daily = daily_metrics(evaluation, signals, cfg)
    summary = metric_summary(daily, cfg)
    summary.to_csv(out / "ic_summary.csv", index=False)
    daily.to_csv(out / "daily_ic.csv", index=False)
    annual = []
    for (year, signal), group in daily.groupby([daily.date.dt.year, "signal"]):
        annual.append(
            {
                "year": year,
                "signal": signal,
                "rank_ic": group.rank_ic.mean(),
                "pearson_ic": group.pearson_ic.mean(),
                "n_dates": group.rank_ic.notna().sum(),
                "mean_assets": group.n_labels.mean(),
            }
        )
    pd.DataFrame(annual).to_csv(out / "annual_ic.csv", index=False)
    wide = daily.pivot(index="date", columns="signal", values="rank_ic")
    comparisons = []
    for left, right in [
        ("hgb", "ridge"),
        ("ridge", "x_reversal_5"),
        ("hgb", "x_reversal_5"),
        ("ensemble", "x_reversal_5"),
    ]:
        comparisons.append(
            {"comparison": f"{left} - {right}", **block_summary(wide[left] - wide[right], cfg)}
        )
    paired = pd.DataFrame(comparisons)
    paired["holm_p"] = multipletests(paired.hac_p.fillna(1), method="holm")[1]
    paired.to_csv(out / "paired_comparison.csv", index=False)
    qdaily, qsummary, costs = quantile_diagnostics(
        pred, signals, cfg, calendar=evaluation.date.unique()
    )
    qdaily.to_csv(out / "quantile_daily.csv", index=False)
    qsummary.to_csv(out / "quantile_summary.csv", index=False)
    costs.to_csv(out / "cost_diagnostics.csv", index=False)
    pred[
        [
            "date",
            "asset",
            "decision_time",
            "entry_date",
            "exit_date",
            "label_available_at",
            "fit_cutoff",
            "fold",
            "eligible",
            "target",
            *signals,
        ]
    ].to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(fits).to_csv(out / "model_fits.csv", index=False)
    cohort = pd.read_csv(ROOT / cfg["data"]["directory"] / "cohort.csv")
    cohort[["code", "sampling_key"]].to_csv(out / "cohort.csv", index=False)
    lifecycle = pd.read_parquet(ROOT / cfg["data"]["directory"] / "lifecycle.parquet")
    lifecycle[["code", "ipoDate", "outDate", "status"]].to_csv(out / "lifecycle.csv", index=False)
    coverage = p.groupby(p.date.dt.year).agg(
        rows=("asset", "size"),
        observed=("observed", "sum"),
        eligible=("eligible", "sum"),
        available_labels=("target", "count"),
    )
    coverage.to_csv(out / "data_coverage.csv")
    daily_coverage = p.groupby("date").agg(
        observed=("observed", "sum"),
        eligible=("eligible", "sum"),
        available_labels=("target", "count"),
    )
    daily_coverage.to_csv(out / "daily_data_coverage.csv")
    daily_coverage[daily_coverage.observed.lt(r["min_assets"])].to_csv(
        out / "market_wide_quote_gaps.csv"
    )
    # Historical score export deliberately omits future realized labels and the
    # expected-return field required by the cash portfolio engine.
    signal = pred.loc[
        pred.ensemble.notna(),
        ["date", "asset", "decision_time", "entry_date", "exit_date", "ensemble"],
    ].rename(columns={"ensemble": "score"})
    signal.to_parquet(out / "frozen_signal.parquet", index=False)
    write_json(
        out / "signal_contract.json",
        {
            "units": "dimensionless historical ranking score",
            "horizon_sessions": r["horizon"],
            "selected": selected,
            "selection_available_after": "2019-12-31T18:00:00+08:00",
            "score_file": "frozen_signal.parquet",
            "rows": len(signal),
            "expected_return_calibration": (
                "not fitted; cannot directly drive the cash portfolio engine"
            ),
            "data_grade": "EXPLORATORY_ONLY; availability timestamps not certified",
        },
    )
    (out / "cohort_source.csv").write_bytes(
        (ROOT / cfg["data"]["directory"] / "cohort.csv").read_bytes()
    )
    if cfg["data"].get("source") == "qlib_public":
        for filename in ("source_coverage.csv", "normalization_breaks.csv"):
            (out / filename).write_bytes((ROOT / cfg["data"]["directory"] / filename).read_bytes())
    manifest = provenance(cfg)
    manifest["sample"] = {
        "assets": len(cohort),
        "calendar_sessions": int(panel.date.nunique()),
        "panel_rows": len(panel),
        "observed_quotes": int(panel.observed.sum()),
        "predictions": len(pred),
        "oos_sessions": int(pred.date.nunique()),
        "delisted_by_end": int(
            (
                pd.to_datetime(lifecycle.outDate, errors="coerce")
                <= pd.Timestamp(cfg["data"]["end"])
            ).sum()
        ),
    }
    figures(cfg, daily, qsummary)
    manifest["outputs"] = {
        str(f.relative_to(ROOT)): digest_file(f)
        for f in out.rglob("*")
        if f.is_file() and f.name not in {"manifest.json", "run_status.json", "verification.json"}
    }
    write_json(out / "manifest.json", manifest)
    write_json(out / "run_status.json", {"status": "complete", "grade": "EXPLORATORY_ONLY"})


def provenance(cfg: dict) -> dict:
    directory = ROOT / cfg["data"]["directory"]
    state = json.loads((ROOT / cfg["data"]["archive"] / "checkpoint.json").read_text("utf-8"))
    files = [
        directory / name
        for name in (
            "cohort.csv",
            "calendar.parquet",
            "lifecycle.parquet",
            "protocol.json",
            "panel.parquet",
            "features.parquet",
        )
    ]
    for item in state.values():
        if item["status"] == "complete":
            files.extend(ROOT / cfg["data"]["archive"] / item[k] for k in ("raw", "parquet"))
    code = [
        Path(__file__),
        ROOT / "src/robust_alpha/data/history_api.py",
        ROOT / "src/robust_alpha/data/history_store.py",
        ROOT / "src/robust_alpha/data/research_contract.py",
    ]
    if cfg["data"].get("source") == "qlib_public":
        public = ROOT / cfg["data"]["public_directory"]
        subset = json.loads((public / "subset_manifest.json").read_text("utf-8"))
        files.extend(public / name for name in subset["files"])
        files.extend([public / "subset_manifest.json", directory / "source_coverage.csv"])
        code.append(ROOT / "src/robust_alpha/data/qlib_public.py")
    import importlib.metadata

    return {
        "grade": "EXPLORATORY_ONLY",
        "config": cfg,
        "inputs": {str(f.relative_to(ROOT)): digest_file(f) for f in files},
        "code": {str(f.relative_to(ROOT)): digest_file(f) for f in code},
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scikit-learn", "scipy", "baostock", "pyarrow")
        },
        "created_at": datetime.now(UTC).isoformat(),
    }


def figures(cfg: dict, daily: pd.DataFrame, quantiles: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / cfg["output"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for signal in ("x_reversal_5", "ensemble", "ridge", "hgb"):
        q = daily[daily.signal.eq(signal)].set_index("date").rank_ic
        axes[0].plot(q.index, q.rolling(60, min_periods=40).mean(), label=signal)
        z = quantiles[quantiles.signal.eq(signal)]
        axes[1].plot(z["quantile"], z.mean_forward_return * 10000, marker="o", label=signal)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set(title="60-session rolling OOS RankIC", ylabel="RankIC")
    axes[1].set(
        title="Observed-label forward returns (5 sessions)",
        xlabel="Score quintile",
        ylabel="Mean basis points",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(out / "oos_diagnostics.png", dpi=180)
    plt.close(fig)


def verify(cfg: dict) -> None:
    out = ROOT / cfg["output"]
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    if manifest["config"] != cfg:
        raise ValueError("Configuration identity changed")
    for category in ("inputs", "code", "outputs"):
        for path, sha in manifest[category].items():
            if digest_file(ROOT / path) != sha:
                raise ValueError(f"Stale or corrupted {category}: {path}")
    p = pd.read_parquet(ROOT / cfg["data"]["directory"] / "features.parquet")
    pred = pd.read_parquet(out / "predictions.parquet")
    fits = pd.read_csv(out / "model_fits.csv")
    if pred.duplicated(["date", "asset"]).any():
        raise ValueError("Duplicate predictions")
    if not (pd.to_datetime(fits.last_mature_label) < pd.to_datetime(fits.fit_cutoff)).all():
        raise ValueError("Label maturity leak")
    columns = [f"x_{f}" for f in factor_names(cfg)]
    replay_errors = {}
    for year in cfg["research"]["test_years"]:
        sample = pred[pred.fold.eq(year)].iloc[::31]
        x = sample[["date", "asset"]].merge(
            p[["date", "asset", *columns]], on=["date", "asset"], validate="one_to_one"
        )
        for name in ("ridge", "hgb"):
            model = joblib.load(out / "models" / f"{year}_{name}.joblib")
            with threadpool_limits(limits=2):
                values = model.predict(x[columns])
            error = float(np.max(np.abs(values - sample[name].to_numpy())))
            if error > 1e-12:
                raise ValueError(f"Model replay failed {year} {name}")
            replay_errors[f"{year}_{name}"] = error
    cutoff = pd.Timestamp("2021-06-30")
    panel = pd.read_parquet(ROOT / cfg["data"]["directory"] / "panel.parquet")
    altered = panel.copy()
    future = altered.date.gt(cutoff)
    for col in (
        "research_open",
        "research_high",
        "research_low",
        "research_close",
        "amount",
        "turn_fraction",
    ):
        altered.loc[future, col] *= 1.7
    altered.loc[future, "isST"] = 1
    changed = features_and_labels(altered, cfg)
    before = p[p.date.le(cutoff)][["date", "asset", "eligible", *columns]].reset_index(drop=True)
    after = changed[changed.date.le(cutoff)][["date", "asset", "eligible", *columns]].reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    # Refit a full first-fold estimator after corrupting every not-yet-mature target.
    first = pred.fit_cutoff.min()
    altered_p = p.copy()
    immature = altered_p.label_available_at.ge(first)
    altered_p.loc[immature, ["target", "train_y"]] = 999.0
    train_before = training_set(p, first, cfg)
    train_after = training_set(altered_p, first, cfg)
    pd.testing.assert_frame_equal(train_before, train_after, check_exact=True)
    models = fit_models(train_after, cfg)
    sample = pred[pred.fold.eq(cfg["research"]["test_years"][0])].iloc[::31]
    x = sample[["date", "asset"]].merge(
        p[["date", "asset", *columns]], on=["date", "asset"], validate="one_to_one"
    )
    with threadpool_limits(limits=2):
        for name, model in models.items():
            np.testing.assert_allclose(model.predict(x[columns]), sample[name], atol=1e-12, rtol=0)
    result = {
        "status": "passed",
        "identity": "all raw, parquet, code, config and output hashes",
        "model_replay_max_errors": replay_errors,
        "future_feature_perturbation": "exactly unchanged through 2021-06-30",
        "immature_label_refit": "identical training and first-fold predictions",
        "grade": "EXPLORATORY_ONLY; engineering validation is not a PIT certificate",
    }
    write_json(out / "verification.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fetch", "run", "verify"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/empirical_v4.yaml")
    parser.add_argument(
        "--limit", type=int, help="Acquisition smoke test only; run requires the full cohort"
    )
    args = parser.parse_args()
    cfg = config(args.config)
    if args.stage == "fetch":
        if cfg["data"].get("source") == "qlib_public":
            from robust_alpha.data.qlib_public import acquire_subset

            acquire_subset(ROOT / cfg["data"]["public_directory"], ROOT / cfg["data"]["cohort"])
        else:
            acquire(cfg, limit=args.limit)
    elif args.stage == "run":
        try:
            run(cfg)
        except Exception as exc:
            write_json(
                ROOT / cfg["output"] / "run_status.json",
                {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            raise
    else:
        verify(cfg)
