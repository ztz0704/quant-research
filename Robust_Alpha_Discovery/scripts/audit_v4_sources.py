"""Offline audit of two independent calendars and overlapping adjusted-price paths."""

import json

import numpy as np
import pandas as pd

from robust_alpha.data.research_contract import identity
from robust_alpha.empirical_v4 import FIELDS, ROOT, config, read_partition


def main():
    cfg = config(ROOT / "configs/empirical_v4_qlib.yaml")
    panel = pd.read_parquet(ROOT / cfg["data"]["directory"] / "panel.parquet")
    archive = ROOT / cfg["data"]["archive"]
    state = json.loads((archive / "checkpoint.json").read_text("utf-8"))
    rows = []
    for item in state.values():
        params = item.get("params", {})
        if (
            item["endpoint"] != "quotes"
            or item["status"] != "complete"
            or params.get("fields") != FIELDS
        ):
            continue
        code = params["code"]
        public = panel[panel.asset.eq(code) & panel.source.eq("qlib_public_v3")].copy()
        if public.empty:
            continue
        q = read_partition(cfg, "quotes", **params)
        aparams = {"code": code, "start_date": "1990-01-01", "end_date": "2023-12-31"}
        key = identity(
            {"source": "baostock", "endpoint": "adjustment", "params": aparams, "archive_schema": 1}
        )
        if state.get(key, {}).get("status") != "complete":
            continue
        adj = read_partition(cfg, "adjustment", **aparams)
        q["date"] = pd.to_datetime(q.date)
        adj["date"] = pd.to_datetime(adj.dividOperateDate)
        adj["factor"] = pd.to_numeric(adj.backAdjustFactor)
        q = pd.merge_asof(
            q.sort_values("date"), adj[["date", "factor"]].sort_values("date"), on="date"
        )
        for name in ("open", "close", "volume", "amount"):
            q[name] = pd.to_numeric(q[name], errors="coerce")
        q["bao_close"] = (q.close * q.factor).where(q.tradestatus.eq("1") & q.volume.gt(0))
        combined = public[["date", "research_close", "amount"]].merge(
            q[["date", "bao_close", "amount"]],
            on="date",
            how="left",
            suffixes=("_proxy", "_actual"),
        )
        difference = (
            (
                combined.research_close.pct_change(fill_method=None)
                - combined.bao_close.pct_change(fill_method=None)
            )
            .abs()
            .dropna()
        )
        ratio = (
            (combined.amount_proxy / combined.amount_actual)
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        rows.append(
            {
                "asset": code,
                "paired_daily_returns": len(difference),
                "median_abs_return_difference": difference.median(),
                "p99_abs_return_difference": difference.quantile(0.99),
                "max_abs_return_difference": difference.max(),
                "return_differences_over_10bp": int(difference.gt(0.001).sum()),
                "median_close_volume_to_actual_amount": ratio.median(),
            }
        )
    out = ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "source_crosscheck.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    gaps = pd.read_csv(ROOT / cfg["data"]["directory"] / "public_calendar_gaps.csv")
    gaps.to_csv(out / "public_calendar_gaps.csv", index=False)
    print(f"Calendar gaps retained: {len(gaps)}")


if __name__ == "__main__":
    main()
