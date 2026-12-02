"""Test-only inputs verify causal features, allocation and frozen selection."""

import numpy as np
import pandas as pd
import pytest
import yaml

from robust_alpha.practical_research import (
    ROOT,
    evaluate_policies,
    features,
    policy_weights,
    select_on_validation,
)


@pytest.fixture
def cfg():
    config = yaml.safe_load((ROOT / "configs/real_research.yaml").read_text("utf-8"))
    config["research"].update(min_assets=3, portfolio_max_assets=4, min_validation_periods=2)
    return config


@pytest.fixture
def panel():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2019-01-01", periods=400)
    pieces = []
    for asset in range(4):
        close = 20 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        pieces.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "asset": f"test_{asset}",
                    "open": close * 0.999,
                    "close": close,
                    "high": close * 1.02,
                    "low": close * 0.98,
                    "volume": rng.uniform(1e6, 2e6, len(dates)),
                    "amount": 2e8,
                    "observed": True,
                }
            )
        )
    return pd.concat(pieces, ignore_index=True)


def test_causal_features_and_market_day_target(panel, cfg):
    p = features(panel, cfg)
    cutoff = sorted(panel.date.unique())[250]
    changed = panel.copy()
    changed.loc[changed.date.gt(cutoff), ["open", "close", "amount", "volume"]] *= 2
    q = features(changed, cfg)
    columns = [
        "date",
        "asset",
        "eligible",
        *[f"score_{name}" for name in cfg["research"]["factors"]],
    ]
    pd.testing.assert_frame_equal(
        p.loc[p.date.le(cutoff), columns], q.loc[q.date.le(cutoff), columns], check_exact=True
    )
    asset = p[p.asset.eq("test_0")].reset_index(drop=True)
    assert asset.target.iloc[200] == pytest.approx(asset.open.iloc[206] / asset.open.iloc[201] - 1)
    assert asset.label_available_at.iloc[200] == asset.date.iloc[206] + pd.Timedelta(hours=18)


def test_allocation_weights_are_bounded_and_do_not_need_labels():
    score = pd.Series(np.arange(100), index=[f"asset_{i:03d}" for i in range(100)])
    tilt = policy_weights(score, "bounded_tilt")
    assert tilt.sum() == pytest.approx(1)
    assert tilt.min() >= 0.005
    assert tilt.max() <= 0.015
    assert policy_weights(score, "top_20").gt(0).sum() == 20
    assert policy_weights(score, "exclude_bottom_20").gt(0).sum() == 80


def test_missing_label_invalidates_period_without_replacing_member(panel, cfg):
    p = features(panel, cfg)
    baseline = evaluate_policies(p, cfg)
    date = baseline.date.unique()[5]
    p.loc[p.date.eq(date) & p.asset.eq("test_0"), "target"] = np.nan
    changed = evaluate_policies(p, cfg)
    q = changed[changed.date.eq(date)]
    assert len(q) == 9
    assert q.n_assets.eq(4).all()
    assert q.net_active.isna().all()
    assert not q.complete_period.any()


def selection_fixture():
    rows = []
    for factor, value in [("reversal_5", 0.001), ("low_vol_20", 0.002)]:
        for year in (2021, 2022, 2023):
            for month in (1, 3, 5):
                day = pd.Timestamp(year, month, 5)
                rows.append(
                    {
                        "date": day,
                        "factor": factor,
                        "policy": "bounded_tilt",
                        "label_available_at": day + pd.Timedelta(days=10),
                        "gross_active": value,
                        "net_active": value,
                    }
                )
    return pd.DataFrame(rows)


def test_test_outcomes_and_immature_labels_cannot_change_selection(cfg):
    p = selection_fixture()
    before, chosen = select_on_validation(p, cfg)
    changed = p.copy()
    changed.loc[changed.date.dt.year.eq(2023), ["gross_active", "net_active"]] = 100
    row = p.iloc[0].copy()
    row["date"], row["label_available_at"] = pd.Timestamp("2022-12-30"), pd.Timestamp("2023-01-10")
    row["net_active"] = 999
    with_immature = pd.concat([changed, row.to_frame().T], ignore_index=True)
    with_immature["date"] = pd.to_datetime(with_immature.date)
    with_immature["label_available_at"] = pd.to_datetime(with_immature.label_available_at)
    _, again = select_on_validation(with_immature, cfg)
    assert (
        again["selected"]
        == chosen["selected"]
        == {"factor": "low_vol_20", "policy": "bounded_tilt"}
    )
    after, repeated = select_on_validation(changed, cfg)
    pd.testing.assert_frame_equal(before, after)
    assert chosen == repeated


def test_no_validated_candidate_means_no_selection(cfg):
    p = selection_fixture()
    p["net_active"] = -0.001
    table, result = select_on_validation(p, cfg)
    assert not table.accepted.any()
    assert result["selected"] == {}


def test_momentum_uses_lagged_prices_and_blends_daily_ranks(panel):
    config = yaml.safe_load((ROOT / "configs/real_research_incremental.yaml").read_text("utf-8"))
    signals = features(panel, config)
    asset = signals[signals.asset.eq("test_0")].reset_index(drop=True)
    assert not asset.eligible.iloc[119]
    assert asset.eligible.iloc[120]
    for horizon, skip in [(60, 5), (120, 20)]:
        name = f"momentum_{horizon}_{skip}"
        assert asset[name].iloc[200] == pytest.approx(
            np.log(asset.close.iloc[200 - skip] / asset.close.iloc[200 - horizon])
        )
        expected = (signals.score_low_vol_20 + signals[f"score_{name}"]) / 2
        pd.testing.assert_series_equal(
            signals[f"score_low_vol_with_{name}"], expected, check_names=False
        )


def test_challenger_must_beat_its_baseline_in_each_validation_year(cfg):
    cfg["research"]["incremental"] = {
        "policy": "bounded_tilt",
        "benchmarks": {"pressure_reversal_5": "reversal_5"},
    }
    ordinary = selection_fixture()
    pressure = ordinary[ordinary.factor.eq("reversal_5")].copy()
    pressure["factor"] = "pressure_reversal_5"
    pressure["net_active"] = pressure.date.dt.year.map({2021: 0.0009, 2022: 0.005, 2023: 100})
    table, selection = select_on_validation(pd.concat([ordinary, pressure]), cfg)
    candidate = table[table.factor.eq("pressure_reversal_5")].iloc[0]
    assert candidate.positive_validation_years == 2
    assert candidate.mean_paired_net_increment > 0
    assert candidate.positive_paired_validation_years == 1
    assert not candidate.accepted
    assert selection["selected"]["factor"] == "low_vol_20"

    pressure.loc[pressure.date.dt.year.eq(2021), "net_active"] = 0.0011
    table, selection = select_on_validation(pd.concat([ordinary, pressure]), cfg)
    assert table[table.factor.eq("pressure_reversal_5")].accepted.item()
    assert selection["selected"]["factor"] == "pressure_reversal_5"


def collector_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "independent_collector", ROOT / "scripts/collect_independent_daily.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_partial_api_result_is_not_accepted_as_complete():
    collector = collector_module()

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "query_execution_status": "Error",
                "rows": [{"close": "10"}],
                "query_execution_message": "context deadline exceeded",
            }

    class Session:
        def get(self, *args, **kwargs):
            return Response()

    with pytest.raises(ValueError, match="incomplete"):
        collector.fetch_dolt_pages(Session(), "fixture", "SH600000", "2015-01-01", "2023-12-31")


def test_dolt_native_units_and_adjusted_ohlc(monkeypatch, tmp_path):
    import re

    import requests

    collector = collector_module()

    class Response:
        def __init__(self, first):
            self.first = first

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "query_execution_status": "Success",
                "rows": [
                    {
                        "tradedate": self.first,
                        "symbol": "SH600000",
                        "open": "10",
                        "high": "11",
                        "low": "9",
                        "close": "10",
                        "adjclose": "20",
                        "volume": "100",
                        "amount": "100",
                    }
                ],
            }

    class Session:
        def get(self, base, params, **kwargs):
            first = re.search(r"BETWEEN '([^']+)'", params["q"]).group(1)
            return Response(first)

    monkeypatch.setattr(requests, "Session", Session)
    monkeypatch.setattr(collector.time, "sleep", lambda _: None)
    target = tmp_path / "quote.parquet"
    collector.worker("dolt_yearly", "sh.600000", "2021-01-01", "2022-12-31", target)
    q = pd.read_parquet(target)
    assert len(q) == 2
    assert q.volume.eq(10000).all()
    assert q.amount.eq(100000).all()
    assert q.open.eq(20).all()
