"""Bounded, serial probes; no BaoStock request and no credential use."""

import json
import os
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "data/source_probes"
    output.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        import akshare as ak

        socket.setdefaulttimeout(25)
        mode = sys.argv[1]
        symbol = sys.argv[2]
        if mode == "sina":
            frame = ak.stock_zh_a_daily(
                symbol=symbol, start_date="20180101", end_date="20231231", adjust="hfq"
            )
        else:
            frame = ak.stock_zh_a_hist(
                symbol=symbol, start_date="20180101", end_date="20231231", adjust="hfq"
            )
        path = output / f"{mode}_{symbol}.parquet"
        frame.to_parquet(path, index=False)
        print(
            json.dumps(
                {"source": mode, "symbol": symbol, "rows": len(frame), "columns": list(frame)},
                ensure_ascii=True,
            ),
            flush=True,
        )
        return
    import requests

    session = requests.Session()
    session.trust_env = False
    results = []
    for source, url, params in [
        (
            "community_release",
            "https://api.github.com/repos/chenditc/investment_data/releases/latest",
            None,
        ),
        (
            "dolt",
            "https://www.dolthub.com/api/v1alpha1/chenditc/investment_data/master",
            {"q": "SHOW TABLES"},
        ),
    ]:
        try:
            response = session.get(url, params=params, timeout=(15, 30))
            response.raise_for_status()
            value = response.json()
            (output / f"{source}.json").write_text(
                json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            results.append({"source": source, "status": "ok", "keys": list(value)})
            print(source, results[-1], flush=True)
        except Exception as exc:
            results.append({"source": source, "status": "failed", "error": str(exc)[:300]})
            print(source, results[-1], flush=True)
    env = os.environ.copy()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    env["NO_PROXY"] = "*"
    for source, symbol in [("sina", "sh600000"), ("sina", "sz000027"), ("eastmoney", "600000")]:
        try:
            run = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), source, symbol],
                env=env,
                capture_output=True,
                text=True,
                timeout=75,
                encoding="utf-8",
                errors="replace",
            )
            results.append(
                {
                    "source": source,
                    "symbol": symbol,
                    "returncode": run.returncode,
                    "output": run.stdout[-1000:],
                    "error": run.stderr[-500:],
                }
            )
        except subprocess.TimeoutExpired:
            results.append({"source": source, "symbol": symbol, "status": "timeout"})
        print(results[-1], flush=True)
        time.sleep(2)
    (output / "summary.json").write_text(
        json.dumps(
            {"created_at": datetime.now(UTC).isoformat(), "results": results},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
