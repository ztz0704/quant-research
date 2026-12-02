"""Serial real-data acquisition from independent providers, with bounded workers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_dolt_pages(session, base, code, start, end):
    rows, cursor, relation = [], start, ">="
    for _ in range(12):
        query = (
            "SELECT tradedate,symbol,open,high,low,close,adjclose,volume,amount "
            f"FROM final_a_stock_eod_price WHERE symbol='{code}' "
            f"AND tradedate {relation} '{cursor}' "
            f"AND tradedate <= '{end}' ORDER BY tradedate LIMIT 400"
        )
        response = session.get(base, params={"q": query}, timeout=(15, 25))
        response.raise_for_status()
        body = response.json()
        if body.get("query_execution_status") != "Success":
            raise ValueError(f"Dolt query incomplete: {body.get('query_execution_message')}")
        part = body.get("rows", [])
        rows.extend(part)
        if len(part) < 400:
            return rows
        cursor, relation = part[-1]["tradedate"], ">"
        time.sleep(1)
    raise ValueError("Dolt pagination did not finish")


def worker(provider, symbol, start, end, output):
    if provider == "calendar":
        import akshare as ak

        frame = ak.tool_trade_date_hist_sina().rename(columns={"trade_date": "date"})
        frame["date"] = pd.to_datetime(frame.date)
        frame = frame[frame.date.between(start, end)].sort_values("date")
        if frame.empty or frame.date.duplicated().any():
            raise ValueError("Invalid independent trading calendar")
        frame.to_parquet(output, index=False)
        print(json.dumps({"provider": "sina_calendar", "rows": len(frame)}), flush=True)
        return
    if provider in {"dolt", "dolt_yearly"}:
        import re

        import requests

        code = symbol.replace(".", "").upper()
        if not re.fullmatch(r"(?:SH|SZ)\d{6}", code):
            raise ValueError("Invalid source symbol")
        session = requests.Session()
        session.trust_env = False
        base = "https://www.dolthub.com/api/v1alpha1/chenditc/investment_data/master"
        rows = []
        if provider == "dolt_yearly":
            for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
                first, last = max(start, f"{year}-01-01"), min(end, f"{year}-12-31")
                query = (
                    "SELECT tradedate,symbol,open,high,low,close,adjclose,volume,amount "
                    f"FROM final_a_stock_eod_price WHERE symbol='{code}' "
                    f"AND tradedate BETWEEN '{first}' AND '{last}' LIMIT 400"
                )
                response = session.get(base, params={"q": query}, timeout=(15, 30))
                response.raise_for_status()
                body = response.json()
                if body.get("query_execution_status") != "Success":
                    raise ValueError("Dolt annual partition incomplete")
                rows.extend(body.get("rows", []))
                time.sleep(1)
        else:
            rows = fetch_dolt_pages(session, base, code, start, end)
        raw = pd.DataFrame(rows)
        if raw.empty:
            raise ValueError("empty Dolt history")
        for column in ("open", "high", "low", "close", "adjclose", "volume", "amount"):
            raw[column] = pd.to_numeric(raw[column], errors="raise")
        factor = raw.adjclose / raw.close
        frame = pd.DataFrame(
            {
                "date": raw.tradedate,
                "volume": raw.volume * 100,
                "amount": raw.amount * 1000,
                "turnover": float("nan"),
            }
        )
        for column in ("open", "high", "low", "close"):
            frame[column] = raw[column] * factor
        raw.to_parquet(Path(output).with_suffix(".raw.parquet"), index=False)
    else:
        import akshare as ak

    if provider == "eastmoney":
        frame = ak.stock_zh_a_hist(
            symbol=symbol[-6:],
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            adjust="hfq",
        )
        frame = frame.rename(
            columns={
                "日期": "date",
                "开盘": "open",
                "最高": "high",
                "最低": "low",
                "收盘": "close",
                "成交量": "volume",
                "成交额": "amount",
                "换手率": "turnover",
            }
        )
        if not frame.empty:
            frame["volume"] *= 100  # Eastmoney lots -> shares.
            frame["turnover"] /= 100
    elif provider == "sina":
        frame = ak.stock_zh_a_daily(
            symbol=symbol.replace(".", ""),
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            adjust="hfq",
        )
    if frame.empty:
        raise ValueError("empty provider history")
    frame["date"] = pd.to_datetime(frame.date).dt.normalize()
    frame = frame.loc[frame.date.between(start, end)].copy()
    if frame.empty or frame.date.duplicated().any():
        raise ValueError("empty/duplicate dated history")
    fields = ["date", "open", "high", "low", "close", "volume", "amount", "turnover"]
    frame = frame[fields].sort_values("date")
    for column in fields[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not frame[["open", "high", "low", "close"]].gt(0).all(axis=None):
        raise ValueError("nonpositive price")
    if not (
        (frame.high >= frame[["open", "close", "low"]].max(axis=1))
        & (frame.low <= frame[["open", "close", "high"]].min(axis=1))
    ).all():
        raise ValueError("inconsistent OHLC range")
    frame.to_parquet(output, index=False)
    print(
        json.dumps(
            {
                "rows": len(frame),
                "start": str(frame.date.min().date()),
                "end": str(frame.date.max().date()),
                "provider": provider,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/real_research.yaml")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--worker", nargs=6)
    args = parser.parse_args()
    if args.worker:
        provider, symbol, start, end, output, _ = args.worker
        worker(provider, symbol, start, end, output)
        return
    cfg = yaml.safe_load(args.config.read_text("utf-8"))
    directory = ROOT / cfg["data"]["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    protocol = {"data": cfg["data"], "cohort_sha256": sha(ROOT / cfg["data"]["cohort"])}
    frozen = directory / "protocol.json"
    if frozen.exists():
        previous = json.loads(frozen.read_text("utf-8"))
        old_data = previous.get("data", previous.get("config", {}).get("data"))
        if old_data != cfg["data"] or previous["cohort_sha256"] != protocol["cohort_sha256"]:
            raise ValueError("Acquisition choices changed; create a different directory")
    else:
        frozen.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    members = pd.read_csv(ROOT / cfg["data"]["cohort"]).code.tolist()
    (directory / "cohort.csv").write_bytes((ROOT / cfg["data"]["cohort"]).read_bytes())
    checkpoint_path = directory / "checkpoint.json"
    state = json.loads(checkpoint_path.read_text("utf-8")) if checkpoint_path.exists() else {}
    env = os.environ.copy()
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        env.pop(name, None)
    env["NO_PROXY"] = "*"
    calendar = directory / "calendar.parquet"
    if not calendar.exists():
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "calendar",
                "calendar",
                cfg["data"]["start"],
                cfg["data"]["end"],
                str(calendar),
                "serial",
            ],
            env=env,
            check=True,
            timeout=cfg["data"]["timeout_seconds"],
        )
    primary_errors = sum(
        any(e.get("provider") == cfg["data"]["primary"] for e in x.get("errors", []))
        for x in state.values()
    )
    # Operational circuit breaker based on connection failures, never on returns.
    providers = (
        [cfg["data"]["fallback"]]
        if primary_errors >= 10
        else [cfg["data"]["primary"], cfg["data"]["fallback"]]
    )
    providers.append("dolt")
    for i, symbol in enumerate(members[: args.limit], 1):
        if primary_errors >= 10:
            providers = [cfg["data"]["fallback"], "dolt"]
        path = directory / "quotes" / f"{symbol}.parquet"
        path.parent.mkdir(exist_ok=True)
        item = state.get(symbol)
        if item and item.get("status") == "ok":
            if not path.exists() or sha(path) != item["sha256"]:
                raise ValueError(f"Corrupt cached source file: {symbol}")
            print(f"{i}/{len(members)} {symbol}: cached", flush=True)
            continue
        errors = []
        for provider in providers:
            try:
                task = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        provider,
                        symbol,
                        cfg["data"]["start"],
                        cfg["data"]["end"],
                        str(path),
                        "serial",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=240 if provider == "dolt" else cfg["data"]["timeout_seconds"],
                )
                if task.returncode:
                    raise ValueError(task.stderr[-700:])
                item = {
                    "status": "ok",
                    **json.loads(task.stdout.strip().splitlines()[-1]),
                    "sha256": sha(path),
                    "errors": errors,
                }
                break
            except (ValueError, subprocess.TimeoutExpired) as exc:
                errors.append({"provider": provider, "error": str(exc)[-700:]})
                item = {"status": "unavailable", "errors": errors}
            time.sleep(cfg["data"]["pause_seconds"])
        item["fetched_at"] = datetime.now(UTC).isoformat()
        primary_errors += int(any(e["provider"] == cfg["data"]["primary"] for e in errors))
        state[symbol] = item
        checkpoint_path.write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"{i}/{len(members)} {symbol}: {item['status']} {item.get('rows', 0)}", flush=True)
        time.sleep(cfg["data"]["pause_seconds"])
    print(
        json.dumps(
            {
                "ok": sum(x.get("status") == "ok" for x in state.values()),
                "visited": len(state),
                "requested": len(members),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
