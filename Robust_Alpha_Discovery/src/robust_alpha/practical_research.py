"""Independent real data, mechanism-based factors and validation-chosen allocation.

All candidate outcomes are numerical artifacts. No versioned prose is generated.
Interrupted price support creates independent accounting segments, never a fake NAV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from statsmodels.stats.multitest import multipletests

from robust_alpha.data.history_store import write_json
from robust_alpha.empirical_v4 import block_summary, daily_metrics, metric_summary

ROOT = Path(__file__).resolve().parents[2]
RISK_SRC = ROOT.parent / "risk_aware_portfolio/src"
sys.path.insert(0, str(RISK_SRC))
from risk_aware_portfolio.backtest.accounting import account_period  # noqa: E402
from risk_aware_portfolio.costs.transaction_cost import TransactionCost  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def research_signals(r: dict) -> list[str]:
    return [*r["factors"], *r.get("incremental", {}).get("benchmarks", {})]


def load_panel(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    directory = ROOT / d["directory"]
    state = json.loads((directory / "checkpoint.json").read_text("utf-8"))
    members = pd.read_csv(directory / "cohort.csv").code.tolist()
    if set(members) != set(state):
        raise ValueError("Acquisition has not visited every frozen member")
    calendar = pd.read_parquet(directory / "calendar.parquet")
    days = pd.DatetimeIndex(pd.to_datetime(calendar.date))
    days = days[(days >= d["start"]) & (days <= d["end"])]
    pieces = []
    coverage = []
    for asset in members:
        item = state[asset]
        if item["status"] == "ok":
            path = directory / "quotes" / f"{asset}.parquet"
            if sha(path) != item["sha256"]:
                raise ValueError(f"Source identity changed: {asset}")
            q = pd.read_parquet(path)
            q.date = pd.to_datetime(q.date)
            if q.date.duplicated().any() or not q.date.isin(days).all():
                raise ValueError("Duplicate/non-market observations")
            q = q.set_index("date").reindex(days)
        else:
            q = pd.DataFrame(
                index=days,
                columns=["open", "close", "high", "low", "volume", "amount", "turnover"],
                dtype=float,
            )
        q.index.name = "date"
        q = q.reset_index()
        q["asset"] = asset
        q["observed"] = q[["open", "high", "low", "close", "volume", "amount"]].gt(0).all(axis=1)
        q["provider"] = item.get("provider", "unavailable")
        for field in ("open", "high", "low", "close", "volume", "amount"):
            q[field] = q[field].where(q.observed)
        coverage.append(
            {"asset": asset, "provider": q.provider.iloc[0], "observed": int(q.observed.sum())}
        )
        pieces.append(q)
    out = ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coverage).to_csv(out / "source_coverage.csv", index=False)
    return (
        pd.concat(pieces, ignore_index=True).sort_values(["asset", "date"]).reset_index(drop=True)
    )


def features(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    r = cfg["research"]
    blends = r.get("incremental", {}).get("blends", {})
    raw_signals = [name for name in research_signals(r) if name not in blends]
    chunks = []
    for _, q in panel.groupby("asset", sort=True):
        q = q.sort_values("date").copy()
        returns = np.log(q.close / q.close.shift(1))
        q["reversal_5"] = -np.log(q.close / q.close.shift(5))
        q["low_vol_20"] = -returns.rolling(20, min_periods=20).std()
        shock = np.log(q.volume / q.volume.shift(1).rolling(20, min_periods=20).mean())
        q["pressure_reversal_5"] = q.reversal_5 * (1 + shock.clip(lower=0))
        if "momentum_60_5" in raw_signals:
            q["momentum_60_5"] = np.log(q.close.shift(5) / q.close.shift(60))
        if "momentum_120_20" in raw_signals:
            q["momentum_120_20"] = np.log(q.close.shift(20) / q.close.shift(120))
        q["adv_20"] = q.amount.rolling(20, min_periods=20).mean()
        q["eligible"] = (
            q.observed.rolling(r["min_history"], min_periods=r["min_history"])
            .sum()
            .eq(r["min_history"])
            & q.adv_20.ge(r["min_adv_cny"])
            & q[raw_signals].notna().all(axis=1)
        )
        stop = r["horizon"] + 1
        q["entry_date"] = q.date.shift(-1)
        q["exit_date"] = q.date.shift(-stop)
        q["label_available_at"] = q.exit_date + pd.Timedelta(hours=18)
        q["target"] = (q.open.shift(-stop) / q.open.shift(-1) - 1).where(
            q.observed.shift(-1, fill_value=False) & q.observed.shift(-stop, fill_value=False)
        )
        chunks.append(q)
    p = pd.concat(chunks).sort_values(["date", "asset"]).reset_index(drop=True)
    for name in raw_signals:
        p[f"score_{name}"] = p[name].where(p.eligible).groupby(p.date).rank(pct=True)
    for name, components in blends.items():
        first, second = (p[f"score_{component}"] for component in components)
        p[f"score_{name}"] = (first + second) / 2
    return p


def policy_weights(scores: pd.Series, policy: str) -> pd.Series:
    scores = scores.sort_index()
    ranks = scores.rank(method="first", pct=True)
    if policy == "top_20":
        w = ranks.gt(0.8).astype(float)
    elif policy == "exclude_bottom_20":
        w = ranks.gt(0.2).astype(float)
    elif policy == "bounded_tilt":
        w = 1 + 0.5 * (2 * ranks - 1)
    else:
        raise ValueError(f"Unknown policy: {policy}")
    if not w.sum() > 0:
        raise ValueError("Empty allocation")
    return w / w.sum()


def evaluate_policies(p: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    r = cfg["research"]
    days = pd.DatetimeIndex(sorted(p.date.unique()))
    decisions = days[:: r["horizon"]]
    members = sorted(p.asset.unique())
    clock = {date: i for i, date in enumerate(decisions)}
    fee = TransactionCost(linear_bps=r["cost_bps_per_l1"], impact_coefficient=0)
    eligible_decisions = p[p.date.isin(decisions) & p.eligible].groupby("date", sort=True)
    rows = []
    for factor in research_signals(r):
        policies = r["policies"] if factor in r["factors"] else [r["incremental"]["policy"]]
        for policy in policies:
            previous = None
            segment = 0
            for date, current in eligible_decisions:
                current = (
                    current.sort_values(["adv_20", "asset"], ascending=[False, True])
                    .head(r["portfolio_max_assets"])
                    .set_index("asset")
                )
                if len(current) < r["min_assets"]:
                    previous = None
                    continue
                target = policy_weights(current[f"score_{factor}"], policy).reindex(
                    members, fill_value=0
                )
                benchmark = pd.Series(1 / len(current), index=current.index).reindex(
                    members, fill_value=0
                )
                missing = current.target.isna()
                row = {
                    "date": date,
                    "factor": factor,
                    "policy": policy,
                    "label_available_at": current.label_available_at.iloc[0],
                    "n_assets": len(current),
                    "label_coverage": float((~missing).mean()),
                    "complete_period": not bool(missing.any()),
                    "segment": segment,
                    "gross_active": np.nan,
                    "net_active": np.nan,
                    "turnover": np.nan,
                    "benchmark_turnover": np.nan,
                }
                if missing.any():
                    # No future-complete asset filtering and no zero-return fill.
                    previous = None
                    rows.append(row)
                    continue
                realized = current.target.reindex(members, fill_value=0).to_numpy()
                if previous is not None and previous[0] + 1 == clock[date]:
                    pretrade, bench_pretrade = previous[1:]
                else:
                    pretrade = bench_pretrade = np.zeros(len(members))
                    segment += 1
                result = account_period(target.to_numpy(), pretrade, realized, fee)
                base = account_period(benchmark.to_numpy(), bench_pretrade, realized, fee)
                previous = (clock[date], result.end_weights, base.end_weights)
                row.update(
                    segment=segment,
                    gross_active=result.gross_return - base.gross_return,
                    net_active=result.net_return - base.net_return,
                    turnover=result.turnover,
                    benchmark_turnover=base.turnover,
                )
                rows.append(row)
    return pd.DataFrame(rows)


def validation_cutoff(r: dict) -> pd.Timestamp:
    return pd.Timestamp(f"{max(r['validation_years'])}-12-31 18:00")


def validation_periods(periods: pd.DataFrame, r: dict) -> pd.DataFrame:
    result = periods[periods.date.dt.year.isin(r["validation_years"])].copy()
    immature = ~result.label_available_at.le(validation_cutoff(r))
    result.loc[immature, ["net_active", "gross_active"]] = np.nan
    return result


def validation_gates(values: pd.Series, r: dict) -> dict:
    yearly = values.groupby(values.index.year).mean().reindex(r["validation_years"])
    n = int(values.notna().sum())
    coverage = n / len(values) if len(values) else 0.0
    return {
        "n_periods": n,
        "valid_period_coverage": coverage,
        "positive_validation_years": int(yearly.gt(0).sum()),
        "accepted": (
            n >= r["min_validation_periods"]
            and coverage >= r["min_validation_coverage"]
            and bool(yearly.gt(0).all())
        ),
    }


def net_by_factor(periods: pd.DataFrame, policy: str) -> pd.DataFrame:
    return periods.loc[periods.policy.eq(policy)].pivot(
        index="date", columns="factor", values="net_active"
    )


def select_on_validation(periods: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    r = cfg["research"]
    valid = validation_periods(periods, r)
    incremental = r.get("incremental")
    paired = net_by_factor(valid, incremental["policy"]) if incremental else None
    rows = []
    for (factor, policy), q in valid.groupby(["factor", "policy"]):
        row = {
            "factor": factor,
            "policy": policy,
            "mean_net_active": q.net_active.mean(),
            **validation_gates(q.set_index("date").net_active, r),
        }
        if incremental and factor in incremental["benchmarks"]:
            baseline = incremental["benchmarks"][factor]
            delta = paired[factor] - paired[baseline]
            extra = validation_gates(delta, r)
            row.update(
                incremental_baseline=baseline,
                mean_paired_net_increment=delta.mean(),
                positive_paired_validation_years=extra["positive_validation_years"],
                incremental_validation_pass=extra["accepted"],
                accepted=row["accepted"] and extra["accepted"],
            )
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("mean_net_active", ascending=False, na_position="last")
    accepted = table[table.accepted]
    selected = {} if accepted.empty else accepted.iloc[0][["factor", "policy"]].to_dict()
    return table, {
        "selected": selected,
        "selection_cutoff": str(validation_cutoff(r)),
        "criterion": (
            "positive net active in each validation year; coverage gates; highest validation mean"
        ),
        "validation_years": r["validation_years"],
        "test_years": r["test_years"],
        **(
            {
                "incremental_criterion": (
                    "challenger also requires positive paired net increment in each "
                    "validation year and sufficient matched periods"
                )
            }
            if incremental
            else {}
        ),
    }


def summarize_incremental(p: pd.DataFrame, periods: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    r = cfg["research"]
    incremental = r["incremental"]
    policy = incremental["policy"]
    valid = net_by_factor(validation_periods(periods, r), policy)
    test = net_by_factor(periods[periods.date.dt.year.isin(r["test_years"])], policy)
    splits = {"validation": valid, "test": test}
    splits.update({str(year): valid[valid.index.year == year] for year in r["validation_years"]})
    stat_cfg = {"seed": cfg["seed"], "research": {**r, "hac_lags": 2, "bootstrap_block": 4}}
    scores = p[p.eligible & p.date.dt.year.isin(r["test_years"])]
    rows = []
    for challenger, baseline in incremental["benchmarks"].items():
        correlations = []
        for _, cross in scores.groupby("date", sort=True):
            if len(cross) >= r["min_assets"]:
                ranks = cross[[f"score_{challenger}", f"score_{baseline}"]].rank()
                if ranks.nunique().gt(1).all():
                    correlations.append(ranks.iloc[:, 0].corr(ranks.iloc[:, 1]))
        for split, paired in splits.items():
            delta = paired[challenger] - paired[baseline]
            common = delta.notna()
            stats = block_summary(delta, stat_cfg)
            rows.append(
                {
                    "split": split,
                    "challenger": challenger,
                    "baseline": baseline,
                    "policy": policy,
                    "paired_periods": stats["n_dates"],
                    "paired_period_coverage": common.mean(),
                    "challenger_net_active_bps": paired.loc[common, challenger].mean() * 10_000,
                    "baseline_net_active_bps": paired.loc[common, baseline].mean() * 10_000,
                    "net_increment_bps": stats["mean"] * 10_000,
                    "ci_low_bps": stats["ci_low"] * 10_000,
                    "ci_high_bps": stats["ci_high"] * 10_000,
                    "hac_p": stats["hac_p"],
                    "test_mean_rank_correlation": (
                        np.mean(correlations) if split == "test" and correlations else np.nan
                    ),
                }
            )
    result = pd.DataFrame(rows)
    result["holm_p"] = result.groupby("split").hac_p.transform(
        lambda p: multipletests(p.fillna(1), method="holm")[1]
    )
    return result


def summarize_periods(periods: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    r = cfg["research"]
    rows = []
    stat_cfg = {"seed": cfg["seed"], "research": {**r, "hac_lags": 2, "bootstrap_block": 4}}
    clock = sorted(periods.date.unique())
    for (factor, policy), q in periods.groupby(["factor", "policy"]):
        values = q.set_index("date").net_active.reindex(clock)
        stats = block_summary(values, stat_cfg)
        rows.append(
            {
                "factor": factor,
                "policy": policy,
                **stats,
                "gross_active_bps_per_period": q.gross_active.mean() * 10000,
                "net_active_bps_per_period": stats["mean"] * 10000,
                "complete_period_coverage": q.complete_period.mean(),
                "mean_turnover": q.turnover.mean(),
                "mean_benchmark_turnover": q.benchmark_turnover.mean(),
            }
        )
    return pd.DataFrame(rows)


def run(config_path: Path) -> None:
    cfg = yaml.safe_load(config_path.read_text("utf-8"))
    if cfg["data"]["end"] > "2023-12-31":
        raise ValueError("The separate final holdout is not enabled")
    directory, out = ROOT / cfg["data"]["directory"], ROOT / cfg["output"]
    r = cfg["research"]
    cache = out if "incremental" in r else directory
    out.mkdir(parents=True, exist_ok=True)
    plan = {
        "config": cfg,
        "config_sha256": sha(config_path),
        "selection_data": "2021-2022 labels mature before 2023",
        "test_data": "2023; excluded from factor/policy selection",
    }
    plan_path = out / "experiment.json"
    if plan_path.exists() and json.loads(plan_path.read_text("utf-8")) != plan:
        raise ValueError("Registered research plan changed; use a new output directory")
    write_json(plan_path, plan)
    write_json(out / "run_status.json", {"status": "running", "config_sha256": sha(config_path)})
    panel = load_panel(cfg)
    panel.to_parquet(cache / "panel.parquet", index=False)
    p = features(panel, cfg)
    p.to_parquet(cache / "features.parquet", index=False)
    periods = evaluate_policies(p, cfg)
    screening, selection = select_on_validation(periods, cfg)
    screening.to_csv(out / "validation_selection.csv", index=False)
    write_json(out / "selection.json", selection)
    test = p[p.date.dt.year.isin(r["test_years"])]
    signals = [f"score_{name}" for name in research_signals(r)]
    ic = daily_metrics(test, signals, cfg)
    ic.to_csv(out / "daily_ic.csv", index=False)
    summary = metric_summary(ic, cfg)
    summary.to_csv(out / "ic_summary.csv", index=False)
    periods.to_csv(out / "all_policy_periods.csv", index=False)
    test_periods = periods[periods.date.dt.year.isin(r["test_years"])]
    policies = summarize_periods(test_periods, cfg)
    policies["validation_selected"] = [
        {"factor": row.factor, "policy": row.policy} == selection["selected"]
        for row in policies.itertuples()
    ]
    policies.to_csv(out / "policy_summary.csv", index=False)
    if "incremental" in r:
        incremental_summary = summarize_incremental(p, periods, cfg)
        incremental_summary.to_csv(out / "incremental_summary.csv", index=False)
    p.groupby("date").agg(
        observed=("observed", "sum"), eligible=("eligible", "sum"), labels=("target", "count")
    ).to_csv(out / "daily_coverage.csv")
    contract = {
        "data": "independent adjusted daily observations",
        "cohort_assets": p.asset.nunique(),
        "target": "next open to open five market sessions later",
        "score_units": "dimensionless",
        "policy_statistics": (
            "complete-period paired research accounting, no NAV across interruptions"
        ),
        "fees": "self-financing L1 fees on drifted weights, both policy and benchmark",
        "missing_labels": (
            "keep full decision universe; invalidate paired period and restart accounting segment"
        ),
        "status_and_corporate_cash": "not certified; adjusted-price research only",
    }
    write_json(out / "contract.json", contract)
    selected = selection["selected"]
    if selected:
        export = test[test.eligible][
            ["date", "asset", "entry_date", "exit_date", f"score_{selected['factor']}"]
        ].rename(columns={f"score_{selected['factor']}": "score"})
        export.to_parquet(out / "signal.parquet", index=False)
    else:
        (out / "signal.parquet").unlink(missing_ok=True)
    manifest = {
        "config": cfg,
        "config_sha256": sha(config_path),
        "inputs": {
            str(path.relative_to(ROOT)): sha(path)
            for path in [
                directory / "cohort.csv",
                directory / "calendar.parquet",
                directory / "checkpoint.json",
                directory / "protocol.json",
                *sorted((directory / "quotes").glob("*.parquet")),
            ]
        },
        "code": {
            str(path.relative_to(ROOT.parent)): sha(path)
            for path in [
                Path(__file__),
                ROOT / "src/robust_alpha/empirical_v4.py",
                ROOT / "scripts/collect_independent_daily.py",
                RISK_SRC / "risk_aware_portfolio/backtest/accounting.py",
                RISK_SRC / "risk_aware_portfolio/costs/transaction_cost.py",
            ]
        },
    }
    write_json(out / "run_status.json", {"status": "complete"})
    manifest["outputs"] = {
        str(path.relative_to(ROOT)): sha(path)
        for path in out.iterdir()
        if path.is_file() and path.name not in {"manifest.json", "verification.json"}
    }
    write_json(out / "manifest.json", manifest)
    print(
        summary[["signal", "mean", "ci_low", "ci_high", "holm_p"]].to_string(index=False),
        flush=True,
    )
    print(json.dumps(selection, ensure_ascii=False), flush=True)
    print(
        policies[
            [
                "factor",
                "policy",
                "net_active_bps_per_period",
                "complete_period_coverage",
                "validation_selected",
            ]
        ].to_string(index=False),
        flush=True,
    )


def verify(config_path: Path) -> None:
    cfg = yaml.safe_load(config_path.read_text("utf-8"))
    directory, out = ROOT / cfg["data"]["directory"], ROOT / cfg["output"]
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    if sha(config_path) != manifest["config_sha256"]:
        raise ValueError("Config changed")
    for category in ("inputs", "outputs", "code"):
        base = ROOT.parent if category == "code" else ROOT
        for relative, expected in manifest[category].items():
            if sha(base / relative) != expected:
                raise ValueError(f"Changed {category}: {relative}")
    r = cfg["research"]
    cache = out if "incremental" in r else directory
    panel = pd.read_parquet(cache / "panel.parquet")
    before = features(panel, cfg)
    cutoff = pd.Timestamp("2022-06-30")
    altered = panel.copy()
    future = altered.date.gt(cutoff)
    altered.loc[future, ["open", "high", "low", "close", "amount", "volume"]] *= 1.73
    after = features(altered, cfg)
    cols = ["date", "asset", "eligible", *[f"score_{name}" for name in research_signals(r)]]
    pd.testing.assert_frame_equal(
        before.loc[before.date.le(cutoff), cols],
        after.loc[after.date.le(cutoff), cols],
        check_exact=True,
    )
    periods = pd.read_csv(
        out / "all_policy_periods.csv", parse_dates=["date", "label_available_at"]
    )
    baseline, selected = select_on_validation(periods, cfg)
    mutated = periods.copy()
    mutated.loc[
        mutated.date.dt.year.isin(cfg["research"]["test_years"]), ["net_active", "gross_active"]
    ] = 999
    repeat, selected_again = select_on_validation(mutated, cfg)
    pd.testing.assert_frame_equal(
        baseline.reset_index(drop=True), repeat.reset_index(drop=True), check_exact=True
    )
    if selected != selected_again:
        raise ValueError("Test outcomes changed validation selection")
    recorded = json.loads((out / "selection.json").read_text("utf-8"))
    if selected != recorded:
        raise ValueError("Recorded selection differs from validation")
    write_json(
        out / "verification.json",
        {
            "status": "passed",
            "hashes": "passed",
            "future_features": "exactly unchanged",
            "test_outcome_selection": "exactly unchanged",
        },
    )
    print("verification passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["run", "verify"])
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/real_research_incremental.yaml"
    )
    args = parser.parse_args()
    (run if args.stage == "run" else verify)(args.config)
