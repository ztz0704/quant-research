"""Paired small-parent execution study on the pinned Mirro-Ex quote days."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from market_microstructure.costs.market_impact import temporary_impact
from market_microstructure.execution.taker import execute_taker

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "outputs/parent_execution"
PARENT = 1000
HORIZON = 300
LOT = 100
STARTS = [*range(9 * 3600 + 35 * 60, 11 * 3600 + 30 * 60, HORIZON),
          *range(13 * 3600 + 5 * 60, 14 * 3600 + 55 * 60, HORIZON)]


def replay(times, quotes, start, reference, terminal, side, slices, cap, parent=PARENT):
    """Release children at slot midpoints; retry IOC backlog with 1s latency."""
    step = HORIZON // slices
    pos = filled = trades = 0
    price_cost = commission = base_fee = 0.0
    for release in range(start + step // 2, start + HORIZON, step):
        target = ((release - start) // step + 1) * (parent // slices)
        pos = max(pos, times.searchsorted(release + 1))
        next_release = min(release + step, start + HORIZON)
        while filled < target and pos < len(times) and times[pos] < next_release:
            bid, ask, bid_size, ask_size = quotes[pos]
            next_pos = times.searchsorted(times[pos] + 1)
            depth = ask_size if side == 1 else bid_size
            quantity = min(target - filled, int(cap * depth // LOT) * LOT)
            if quantity:
                price = ask if side == 1 else bid
                impact = temporary_impact(price, quantity, depth, 1, 0.5)
                fill = execute_taker(side * quantity, bid, ask, bid_size, ask_size,
                                     fixed_slippage_bps=0.1, depth_slippage_bps=1,
                                     max_participation=cap, impact_per_share=impact)
                assert abs(fill.quantity) == quantity
                filled += quantity
                trades += 1
                notional = quantity * fill.price
                price_cost += side * quantity * (fill.price - reference)
                commission += max(5, notional * 0.0003)
                base_fee += notional * 0.0003
                # 0.1 bp transfer fee and 5 bp sell tax, scenario assumptions.
                price_cost += notional * (0.1 + 5 * (side < 0)) / 10000
            pos = next_pos
    scale = 10000 / (parent * reference)
    opportunity = side * (parent - filled) * (terminal - reference)
    return {"filled": filled, "children_filled": trades, "commission_yuan": commission,
            "shortfall_bp": (price_cost + commission + opportunity) * scale,
            "zero_floor_bp": (price_cost + base_fee + opportunity) * scale,
            "opportunity_bp": opportunity * scale}


def evaluate(path):
    book = pd.read_parquet(path)
    code, date = path.stem, path.parent.name
    clock = pd.to_datetime(book.ts, unit="ms", utc=True).dt.tz_convert("Asia/Shanghai")
    if not (book.code.eq(code).all() and clock.dt.strftime("%Y-%m-%d").eq(date).all()):
        raise ValueError(f"Unexpected quote identity: {path}")
    # Stable sequence order resolves simultaneous vendor publications.
    book = book.assign(seconds=(book.ts % 86400000) / 1000 + 8 * 3600)
    book = book.sort_values(["seconds", "source_seq"]).drop_duplicates("seconds", keep="last")
    cols = ["bid1_price", "ask1_price", "bid1_size", "ask1_size"]
    finite = np.isfinite(book[cols]).all(axis=1)
    good = finite & (book.bid1_price > 0) & (book.ask1_price > book.bid1_price)
    good &= (book.bid1_size > 0) & (book.ask1_size > 0)
    times = book.seconds.to_numpy()
    quotes = book[cols].to_numpy()
    usable_times, usable_quotes = times[good], quotes[good]
    rows = []
    eligible_slots = 0
    for start in STARTS:
        bounds = np.array([start, start + HORIZON])
        idx = times.searchsorted(bounds, "right") - 1
        if min(idx) < 0 or not good.iloc[idx].all() or max(bounds - times[idx]) > 6:
            continue
        reference, terminal = quotes[idx, :2].mean(axis=1)
        eligible_slots += 1
        for side in (1, -1):
            for slices in (2, 10):
                for parent, cap in [(PARENT, 0.10), (PARENT, 0.05), (5000, 0.10), (10000, 0.10)]:
                    result = replay(usable_times, usable_quotes, start, reference, terminal,
                                    side, slices, cap, parent)
                    rows.append(dict(date=date, asset=code, start_sec=start, side=side,
                                     parent=parent, slices=slices, cap=cap, **result))
    return rows, dict(date=date, asset=code, raw_rows=len(clock), slots=len(STARTS),
                      eligible_slots=eligible_slots)


def summarize(pairs):
    rows = []
    for (parent, cap), part in pairs.groupby(["parent", "cap"]):
        for metric in ("shortfall_bp", "zero_floor_bp", "filled", "commission_yuan"):
            wide = part.pivot(index=["date", "asset", "start_sec", "side"],
                              columns="slices", values=metric)
            if wide.isna().any().any():
                raise ValueError("Unmatched parent orders")
            diff = wide[10] - wide[2]
            daily = diff.groupby(level="date").mean().to_numpy()
            # Circular moving blocks preserve neighboring dates and whole cross-sections.
            rng = np.random.default_rng(202605)
            idx = rng.integers(len(daily), size=(5000, (len(daily) + 2) // 3, 1))
            draws = daily[((idx + np.arange(3)) % len(daily)).reshape(5000, -1)[:, :len(daily)]]
            lo, hi = np.quantile(draws.mean(axis=1), [0.025, 0.975])
            rows.append(dict(parent=parent, cap=cap, metric=metric, parents=len(diff), days=len(daily),
                             ten=wide[10].groupby(level="date").mean().mean(),
                             two=wide[2].groupby(level="date").mean().mean(),
                             ten_minus_two=daily.mean(), ci_low=lo, ci_high=hi,
                             positive_days=(daily > 0).sum()))
    return pd.DataFrame(rows)


def plot_costs(summary):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.4, 3.8), layout="constrained")
    ax = fig.subplots()
    group = summary[summary.cap == 0.10]
    for metric, shift, label, color in [
        ("shortfall_bp", -0.12, "CNY 5 minimum commission", "#166b75"),
        ("zero_floor_bp", 0.12, "No minimum commission", "#a44a25"),
    ]:
        data = group[group.metric == metric].sort_values("parent")
        y = data.ten_minus_two
        ax.bar(np.arange(len(y)) + shift, y, width=0.24, color=color, label=label)
        ax.errorbar(np.arange(len(y)) + shift, y, yerr=[y - data.ci_low, data.ci_high - y],
                    fmt="none", ecolor="#303030", capsize=3)
    ax.axhline(0, color="#444444", linewidth=0.7)
    ax.set_xticks(range(3), ["1,000", "5,000", "10,000"])
    ax.set(xlabel="Parent order size (shares)", ylabel="Savings from 2 vs 10 slices (bp)",
           title="Paired execution cost on 18 trading days")
    ax.legend(frameon=False)
    fig.savefig(OUTPUT / "schedule_cost.png", dpi=160)


def main():
    sources = json.loads((OUTPUT / "sources.json").read_text("utf-8"))
    rows, coverage = [], []
    for entry in sources["files"]:
        path = ROOT / "data/raw/mirro_ex" / entry["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Changed quote file: {path}")
        results, audit = evaluate(path)
        rows.extend(results)
        coverage.append(audit)
    pairs = pd.DataFrame(rows)
    summary = summarize(pairs)
    primary = pairs[(pairs.cap == 0.10) & (pairs.parent == PARENT)]
    wide = primary.pivot(index=["date", "asset", "start_sec", "side"],
                         columns="slices", values="shortfall_bp")
    saving = (wide[10] - wide[2]).rename("saving_bp").reset_index()
    saving.groupby(["asset", "side"]).saving_bp.agg(
        parents="size", mean_bp="mean", median_bp="median",
        p10_bp=lambda x: x.quantile(0.10), positive_share=lambda x: (x > 0).mean()
    ).to_csv(OUTPUT / "by_asset_side.csv")
    saving.groupby("date").saving_bp.agg(["count", "mean", "median"]).to_csv(OUTPUT / "daily.csv")
    pairs.to_parquet(OUTPUT / "parent_orders.parquet", index=False)
    pd.DataFrame(coverage).to_csv(OUTPUT / "coverage.csv", index=False)
    summary.to_csv(OUTPUT / "comparison.csv", index=False)
    plot_costs(summary)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
