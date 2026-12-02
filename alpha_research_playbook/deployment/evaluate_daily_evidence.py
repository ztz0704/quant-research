"""Reproducible follow-up diagnostics on three existing daily research runs."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ALPHA = ROOT / "Robust_Alpha_Discovery/reports/independent_daily_incremental"
ML = ROOT / "nonstationary_financial_ml/outputs/research_v3/historical_integration"
RISK = ROOT / "risk_aware_portfolio/outputs/ashare"


def interval(values, block=10):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or len(values) < block:
        raise ValueError("Need complete paired dates for block inference")
    rng = np.random.default_rng(202605)
    blocks = rng.integers(len(values), size=(5000, (len(values) + block - 1) // block, 1))
    indices = ((blocks + np.arange(block)) % len(values)).reshape(5000, -1)[:, :len(values)]
    lo, hi = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return dict(mean=values.mean(), ci_low=lo, ci_high=hi, dates=len(values))


def factor_universe():
    cols = ["asset", "date", "eligible", "target", "adv_20", "score_low_vol_20"]
    panel = pd.read_parquet(ALPHA / "features.parquet", columns=cols)
    test = panel.loc[panel.eligible & panel.date.dt.year.eq(2023)].sort_values(
        ["date", "adv_20", "asset"], ascending=[True, False, True])
    rows = []
    for date, whole in test.groupby("date"):
        for name, basket in [("eligible", whole), ("liquid_100", whole.head(100))]:
            valid = basket.dropna(subset=["target", "score_low_vol_20"])
            if len(valid) >= 50:
                rows.append(dict(date=date, basket=name, members=len(basket), labels=len(valid),
                                 rank_ic=valid.score_low_vol_20.corr(valid.target, method="spearman")))
    daily = pd.DataFrame(rows)
    wide = daily.pivot(index="date", columns="basket", values="rank_ic").sort_index()
    wide["liquid_minus_eligible"] = wide.liquid_100 - wide.eligible
    canonical = pd.read_csv(ALPHA / "daily_ic.csv", parse_dates=["date"])
    reference = canonical.query("signal == 'score_low_vol_20'").set_index("date").rank_ic.dropna()
    pd.testing.assert_series_equal(wide.eligible, reference, check_names=False)
    out = ALPHA.parent / "liquidity_universe_check"
    out.mkdir(exist_ok=True)
    daily.to_csv(out / "daily.csv", index=False)
    wide.groupby(wide.index.to_period("Q")).mean().to_csv(out / "quarters.csv")
    pd.DataFrame([dict(series=k, **interval(v)) for k, v in wide.items()]).to_csv(
        out / "summary.csv", index=False)


def model_blend():
    cols = ["date", "asset", "oos_fold", "model", "score", "target", "target_valid"]
    pred = pd.read_parquet(ML / "oos_predictions.parquet", columns=cols)
    key = ["date", "asset", "oos_fold"]
    ridge = pred.query("model == 'ridge'").set_index(key).sort_index()
    tree = pred.query("model == 'boosting'").set_index(key).sort_index()
    pd.testing.assert_frame_equal(ridge[["target", "target_valid"]], tree[["target", "target_valid"]])
    scores = pd.DataFrame({"ridge": ridge.score, "tree": tree.score})
    if scores.isna().any().any() or not scores.index.is_unique:
        raise ValueError("Unmatched or duplicate predictions")
    # Rank all tradable scores before inspecting label availability.
    scores["blend"] = scores.groupby(level="date").rank(pct=True).mean(axis=1)
    scores["target"] = ridge.target.where(ridge.target_valid)
    rows = []
    for (date, fold), subset in scores.groupby(level=["date", "oos_fold"]):
        ranks = subset.dropna().rank()
        rows.append(dict(date=date, fold=fold, labels=len(ranks),
                         **ranks.drop(columns="target").corrwith(ranks.target).to_dict()))
    daily = pd.DataFrame(rows).sort_values("date")
    daily["blend_minus_ridge"] = daily.blend - daily.ridge
    archived = pd.read_csv(ML / "oos_model_daily_ic.csv", parse_dates=["date"])
    for key, name in [("ridge", "ridge"), ("boosting", "tree")]:
        check = archived.loc[(archived.model == key) & (archived.prediction == "score")]
        pd.testing.assert_series_equal(daily.set_index("date")[name],
                                       check.set_index("date").rank_ic.sort_index(), check_names=False)
    out = ML.parents[1] / "oos_rank_blend"
    out.mkdir(exist_ok=True)
    daily.to_csv(out / "daily.csv", index=False)
    daily.groupby("fold")[["ridge", "tree", "blend", "blend_minus_ridge"]].mean().to_csv(out / "folds.csv")
    pd.DataFrame([dict(series=k, **interval(daily[k])) for k in
                  ["ridge", "tree", "blend", "blend_minus_ridge"]]).to_csv(out / "summary.csv", index=False)


def portfolio_evidence():
    variants = RISK / "backtests/experiments"
    base, cost = [pd.read_parquet(variants / f"cost_penalty_{strength}/returns.parquet").sort_index()
                  for strength in ("0.0", "1.0")]
    pd.testing.assert_index_equal(base.index, cost.index)
    if not np.array_equal(base.rebalance, cost.rebalance):
        raise ValueError("Rebalance dates differ")
    daily = pd.DataFrame({"gross_delta_bp": (cost.gross_return - base.gross_return) * 1e4,
                          "fee_saving_bp": (base.transaction_cost - cost.transaction_cost) * 1e4,
                          "net_delta_bp": (cost.net_return - base.net_return) * 1e4})
    # The cash used for fees also forfeits that period's gross investment return.
    daily["fee_capital_effect_bp"] = (
        base.transaction_cost * base.gross_return - cost.transaction_cost * cost.gross_return) * 1e4
    np.testing.assert_allclose(daily.gross_delta_bp + daily.fee_saving_bp +
                               daily.fee_capital_effect_bp, daily.net_delta_bp, atol=1e-8)
    out = RISK / "paired_cost_check"
    out.mkdir(exist_ok=True)
    daily.to_csv(out / "daily.csv")
    pd.DataFrame([dict(series=k, **interval(v)) for k, v in daily.items()]).to_csv(
        out / "summary.csv", index=False)
    # Trace actual impaired holdings; repeated quarantines are not new actions.
    orders = pd.read_parquet(ML / "portfolio/portfolio_orders.parquet")
    issues = orders[orders.event.isin(["corporate_action_unknown", "action_indicator_unavailable_at_open"])]
    keys = ["strategy", "cost_bps_per_full_l1", "asset"]
    first = issues.sort_values("date").drop_duplicates(keys)
    first[keys + ["date", "event", "quantity"]].to_csv(out / "first_unresolved_by_asset.csv", index=False)


if __name__ == "__main__":
    factor_universe()
    model_blend()
    portfolio_evidence()
