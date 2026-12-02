"""Read-only schema/coverage inspection on the public consolidated database."""

import json
from pathlib import Path

import requests

root = Path(__file__).resolve().parents[1] / "data/source_probes"
root.mkdir(parents=True, exist_ok=True)
session = requests.Session()
session.trust_env = False
queries = {
    "commit": "SELECT DOLT_HASHOF('HEAD') AS revision",
    "schema_prices": "SELECT * FROM final_a_stock_eod_price LIMIT 1",
    "schema_limits": "SELECT * FROM final_a_stock_limit LIMIT 1",
    "schema_info": "SELECT * FROM bao_a_stock_eod_info LIMIT 1",
    "price_sample": (
        "SELECT * FROM final_a_stock_eod_price WHERE symbol='SH600000' "
        "AND tradedate BETWEEN '2023-01-01' AND '2023-01-09' ORDER BY tradedate"
    ),
    "calendar": (
        "SELECT * FROM ts_trade_day_calendar WHERE exchange='SSE' "
        "AND date BETWEEN '2023-01-01' AND '2023-01-09' ORDER BY date"
    ),
    "page_test": (
        "SELECT tradedate,symbol,open,high,low,close,adjclose,volume,amount "
        "FROM final_a_stock_eod_price WHERE symbol='SH600000' "
        "AND tradedate BETWEEN '2018-01-01' AND '2023-12-31' ORDER BY tradedate LIMIT 5000"
    ),
}
base = "https://www.dolthub.com/api/v1alpha1/chenditc/investment_data/"
ref = "master"
for name, query in queries.items():
    response = session.get(base + ref, params={"q": query}, timeout=(15, 60))
    response.raise_for_status()
    body = response.json()
    (root / f"dolt_{name}.json").write_text(
        json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        name,
        body.get("query_execution_status"),
        "rows",
        len(body.get("rows", [])),
        body.get("rows", [])[:1] if name == "page_test" else body.get("rows", []),
        flush=True,
    )
