"""Test-only generated inputs exercise financial time boundaries, not empirical alpha."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from robust_alpha.data.history_store import Archive, RequestFailed, write_json
from robust_alpha.empirical_v4 import (
    FACTORS,
    ROOT,
    block_summary,
    config,
    daily_metrics,
    features_and_labels,
    fit_models,
    quantile_diagnostics,
    training_set,
    validation_set,
)


@pytest.fixture
def cfg():
    result = config(ROOT / "configs/empirical_v4.yaml")
    result["research"].update(min_assets=5, bootstrap_repeats=100)
    return result


@pytest.fixture
def panel():
    rng = np.random.default_rng(21)
    dates = pd.bdate_range("2017-01-02", periods=550)
    pieces = []
    for asset in range(12):
        close = 20 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        pieces.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "asset": f"test_{asset:02d}",
                    "research_close": close,
                    "research_open": close * np.exp(rng.normal(0, 0.005, len(dates))),
                    "research_high": close * 1.02,
                    "research_low": close * 0.98,
                    "observed": True,
                    "isST": 0,
                    "amount": 2e8,
                    "turn_fraction": rng.uniform(0.001, 0.1, len(dates)),
                }
            )
        )
    return pd.concat(pieces, ignore_index=True)


def test_next_open_five_session_target_and_maturity(panel, cfg):
    p = features_and_labels(panel, cfg)
    asset = p[p.asset.eq("test_00")].reset_index(drop=True)
    row = asset.iloc[200]
    expected = asset.research_open.iloc[206] / asset.research_open.iloc[201] - 1
    assert row.target == pytest.approx(expected)
    assert row.entry_date == asset.date.iloc[201]
    assert row.exit_date == asset.date.iloc[206]
    assert row.label_available_at == row.exit_date + pd.Timedelta(hours=18)
    assert asset.target.iloc[-6:].isna().all()


def test_suspension_never_skips_a_market_day(panel, cfg):
    changed = panel.copy()
    asset_rows = changed.index[changed.asset.eq("test_00")]
    changed.loc[asset_rows[201], "observed"] = False
    changed.loc[asset_rows[201], ["research_open", "research_close"]] = np.nan
    p = features_and_labels(changed, cfg)
    q = p[p.asset.eq("test_00")].reset_index(drop=True)
    assert pd.isna(q.target.iloc[200])
    assert not q.eligible.iloc[201:321].any()
    assert q.entry_date.iloc[200] == q.date.iloc[201]


def test_future_prices_and_labels_do_not_change_current_features(panel, cfg):
    before = features_and_labels(panel, cfg)
    cutoff = before.date.sort_values().unique()[300]
    altered = panel.copy()
    future = altered.date.gt(cutoff)
    altered.loc[future, ["research_close", "research_open", "amount", "turn_fraction"]] *= 3
    altered.loc[future, "isST"] = 1
    after = features_and_labels(altered, cfg)
    columns = ["date", "asset", "eligible", *[f"x_{f}" for f in FACTORS]]
    pd.testing.assert_frame_equal(
        before.loc[before.date.le(cutoff), columns],
        after.loc[after.date.le(cutoff), columns],
        check_exact=True,
    )


def test_train_and_validation_purge_immature_labels(panel, cfg):
    p = features_and_labels(panel, cfg)
    first = pd.Timestamp("2019-01-02")
    train = training_set(p, first, cfg)
    assert train.label_available_at.max() < first
    changed = p.copy()
    changed.loc[changed.label_available_at.ge(first), ["target", "train_y"]] = 999
    pd.testing.assert_frame_equal(train, training_set(changed, first, cfg))
    local = deepcopy(cfg)
    local["research"].update(development_end="2017-12-31", validation_end="2018-12-31")
    validation = validation_set(p, local)
    valid = validation[validation.target.notna()]
    assert valid.label_available_at.max() <= pd.Timestamp("2018-12-31 18:00")


def test_model_fit_is_invariant_to_unavailable_training_labels(panel, cfg):
    p = features_and_labels(panel, cfg)
    start = pd.Timestamp("2019-01-02")
    original = fit_models(training_set(p, start, cfg), cfg)
    p.loc[p.label_available_at.ge(start), "train_y"] = -1000
    changed = fit_models(training_set(p, start, cfg), cfg)
    x = p.loc[p.eligible].iloc[-20:][[f"x_{f}" for f in FACTORS]]
    for name in original:
        np.testing.assert_array_equal(original[name].predict(x), changed[name].predict(x))


def test_forward_missingness_does_not_change_quantile_assignment(cfg):
    p = pd.DataFrame(
        {
            "date": [pd.Timestamp("2020-01-02")] * 10,
            "asset": [str(i) for i in range(10)],
            "eligible": True,
            "score": np.arange(10),
            "target": np.arange(10) / 100,
        }
    )
    before, _, _ = quantile_diagnostics(p, ["score"], cfg)
    p.loc[9, "target"] = np.nan
    after, _, _ = quantile_diagnostics(p, ["score"], cfg)
    np.testing.assert_array_equal(before.n_selected, after.n_selected)
    assert after.loc[after["quantile"].eq(5), "label_coverage"].iloc[0] == 0.5


def test_ic_uses_dates_and_preserves_missing_clock(cfg):
    p = pd.DataFrame(
        {
            "date": np.repeat(pd.bdate_range("2020-01-02", periods=3), 6),
            "eligible": [True] * 6 + [False] * 6 + [True] * 6,
            "target": list(range(6)) * 3,
            "score": list(range(6)) * 3,
        }
    )
    daily = daily_metrics(p, ["score"], cfg)
    assert len(daily) == 3
    assert pd.isna(daily.rank_ic.iloc[1])
    result = block_summary(pd.Series([0.1, np.nan, -0.2, 0.1, 0.2, 0.3]), cfg)
    assert result["n_dates"] == 5
    assert result["mean"] == pytest.approx(0.1)


def test_provider_denial_stops_without_retry(monkeypatch, tmp_path):
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        write_json(
            __import__("pathlib").Path(command[-1]),
            {
                "status": "failed",
                "error_type": "RuntimeError",
                "error": "BaoStock login 10001011",
                "downloaded_at": "2026-10-29",
            },
        )
        return type("Completed", (), {"returncode": 0})()

    monkeypatch.setattr("robust_alpha.data.history_store.subprocess.run", execute)
    archive = Archive(tmp_path, retries=3, pause=0)
    with pytest.raises(RequestFailed, match="stop without retry"):
        archive.get("baostock", "quotes", code="fixture")
    assert len(calls) == 1


def test_frozen_holdout_cannot_be_opened_by_config(tmp_path):
    import yaml

    source = yaml.safe_load((ROOT / "configs/empirical_v4.yaml").read_text("utf-8"))
    source["data"]["end"] = "2025-12-31"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")
    with pytest.raises(ValueError, match="holdout"):
        config(path)


def test_normalization_seam_cannot_create_bridge_returns(panel, cfg):
    changed = panel.copy()
    dates = sorted(changed.date.unique())
    seam = dates[300]
    changed["price_segment"] = changed.date.ge(seam).astype(int)
    future = changed.date.ge(seam)
    changed.loc[future, ["research_open", "research_close"]] /= 7
    p = features_and_labels(changed, cfg)
    q = p[p.asset.eq("test_00")].reset_index(drop=True)
    # t+1 and t+6 fall on opposite normalization segments.
    assert q.target.iloc[294:299].isna().all()
    assert not q.eligible.iloc[300:420].any()
    assert q.eligible.iloc[420]
    expected = q.research_open.iloc[427] / q.research_open.iloc[422] - 1
    assert q.target.iloc[421] == pytest.approx(expected)


def test_public_calendar_holes_are_restored_without_prices(tmp_path, monkeypatch, cfg):
    import json

    from robust_alpha.data import qlib_public
    from robust_alpha.data.research_contract import digest_file

    monkeypatch.setattr(qlib_public, "ROOT", tmp_path)
    dates = pd.bdate_range("2015-01-05", periods=300)
    source_dates = dates.delete(180)
    original = tmp_path / "data/empirical_v4"
    original.mkdir(parents=True)
    cohort = original / "cohort.csv"
    pd.DataFrame({"code": ["sh.600000"], "sampling_key": ["fixed"]}).to_csv(cohort, index=False)
    pd.DataFrame({"calendar_date": dates.strftime("%Y-%m-%d"), "is_trading_day": "1"}).to_parquet(
        original / "calendar.parquet", index=False
    )
    pd.DataFrame({"code": ["sh.600000"], "outDate": [""]}).to_parquet(
        original / "lifecycle.parquet", index=False
    )
    public = tmp_path / "data/qlib_public"
    calendar = public / "subset/calendars/day.txt"
    calendar.parent.mkdir(parents=True)
    calendar.write_text("\n".join(source_dates.strftime("%Y-%m-%d")), encoding="utf-8")
    folder = public / "subset/features/sh600000"
    folder.mkdir(parents=True)
    values = {"open": 20, "close": 20, "high": 21, "low": 19, "volume": 2e6, "factor": 1}
    for name, value in values.items():
        np.concatenate(([0.0], np.full(len(source_dates), value))).astype("<f4").tofile(
            folder / f"{name}.day.bin"
        )
    paths = [path for path in (public / "subset").rglob("*") if path.is_file()]
    manifest = {
        "cohort_sha256": digest_file(cohort),
        "missing_members_retained": [],
        "files": {str(path.relative_to(public)): digest_file(path) for path in paths},
    }
    (public / "subset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    local = deepcopy(cfg)
    local["data"].update(
        source="qlib_public",
        cohort="data/empirical_v4/cohort.csv",
        directory="data/empirical_v4_qlib",
        public_directory="data/qlib_public",
        assets=1,
        end=str(dates[-1].date()),
    )
    result = qlib_public.prepare_public_panel(local)
    assert len(result) == 300
    gap = result[result.date.eq(dates[180])].iloc[0]
    assert not gap.observed and pd.isna(gap.research_close)
    assert result.isST.isna().all()  # Unknown never becomes a clean-ST certificate.
    gaps = pd.read_csv(tmp_path / "data/empirical_v4_qlib/public_calendar_gaps.csv")
    assert len(gaps) == 1
    # A corrupt cached input cannot silently be accepted on the next run.
    (folder / "close.day.bin").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Corrupted public input"):
        qlib_public.prepare_public_panel(local)


def test_public_zip_resume_checks_crc(tmp_path):
    import zipfile
    import zlib

    from robust_alpha.data.qlib_public import PublicZip

    archive = PublicZip.__new__(PublicZip)
    archive.root = tmp_path
    entry = zipfile.ZipInfo("features/test/close.day.bin")
    entry.file_size = 4
    entry.CRC = zlib.crc32(b"real")
    archive.entries = {entry.filename: entry}
    target = tmp_path / "subset" / entry.filename
    target.parent.mkdir(parents=True)
    target.write_bytes(b"fake")
    with pytest.raises(ValueError, match="CRC mismatch"):
        archive.save_group([entry.filename])
