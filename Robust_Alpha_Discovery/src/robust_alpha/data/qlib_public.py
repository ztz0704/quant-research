"""Download only fixed-cohort entries from the public Qlib v3 ZIP, with CRC/SHA.

Uses HTTP byte ranges on the public GitHub release asset; does not query BaoStock.
No Qlib runtime dependency or arbitrary archive extraction is required.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import time
import zipfile
import zlib
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import requests

from robust_alpha.data.history_store import write_json
from robust_alpha.data.research_contract import digest_file

API = "https://api.github.com/repos/SunsetWolf/qlib_dataset/releases/tags/v3"
NAME = "qlib_data_cn_1d_latest.zip"
ROOT = Path(__file__).resolve().parents[3]


class PublicZip:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.trust_env = False
        response = self.session.get(API, timeout=(20, 60))
        response.raise_for_status()
        release = response.json()
        self.asset = next(a for a in release["assets"] if a["name"] == NAME)
        write_json(root / "release.json", release)
        response = self.session.get(
            self.asset["url"] + "?download=1",
            stream=True,
            headers={"Accept": "application/octet-stream"},
            timeout=(20, 60),
        )
        response.raise_for_status()
        self.url = response.url
        response.close()
        central_path, end_path = root / "zip_central.bin", root / "zip_end.bin"
        if central_path.exists() and end_path.exists():
            central, end = central_path.read_bytes(), end_path.read_bytes()
        else:
            tail = self.range(self.asset["size"] - 65536, self.asset["size"] - 1)
            offset = tail.rfind(b"PK\x05\x06")
            if offset < 0:
                raise ValueError("ZIP end record missing")
            fields = list(struct.unpack("<4s4H2LH", tail[offset : offset + 22]))
            size, start = fields[5:7]
            central = self.range(start, start + size - 1)
            fields[6] = 0
            end = struct.pack("<4s4H2LH", *fields)
            central_path.write_bytes(central)
            end_path.write_bytes(end)
        directory = zipfile.ZipFile(io.BytesIO(central + end))
        self.entries = {item.filename: item for item in directory.infolist()}

    def range(self, start: int, end: int) -> bytes:
        for attempt in range(3):
            try:
                response = self.session.get(
                    self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=(20, 90)
                )
                response.raise_for_status()
                if response.status_code != 206 or len(response.content) != end - start + 1:
                    raise ValueError("Server did not return the requested exact byte range")
                if not response.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-{end}/"
                ):
                    raise ValueError("Unexpected Content-Range")
                return response.content
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("Unreachable")

    def save_group(self, names: list[str]) -> None:
        for name in names:
            target = self.root / "subset" / name
            if target.exists():
                raw = target.read_bytes()
                expected = self.entries[name]
                if len(raw) != expected.file_size or zlib.crc32(raw) != expected.CRC:
                    raise ValueError(f"Cached ZIP entry CRC mismatch: {name}")
        missing = [name for name in names if not (self.root / "subset" / name).exists()]
        if not missing:
            return
        infos = [self.entries[name] for name in missing]
        start = min(item.header_offset for item in infos)
        end = max(
            item.header_offset + 30 + len(item.filename.encode()) + 256 + item.compress_size
            for item in infos
        )
        payload = self.range(start, min(end, self.asset["size"] - 1))
        for item in infos:
            pos = item.header_offset - start
            header = payload[pos : pos + 30]
            if header[:4] != b"PK\x03\x04":
                raise ValueError("Invalid ZIP local header")
            name_length, extra_length = struct.unpack("<HH", header[26:30])
            data_start = pos + 30 + name_length + extra_length
            compressed = payload[data_start : data_start + item.compress_size]
            raw = (
                zlib.decompress(compressed, -15)
                if item.compress_type == zipfile.ZIP_DEFLATED
                else compressed
            )
            if len(raw) != item.file_size or zlib.crc32(raw) != item.CRC:
                raise ValueError(f"CRC/length mismatch for {item.filename}")
            relative = PurePosixPath(item.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe ZIP path")
            target = self.root / "subset" / item.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)


def acquire_subset(root: Path, cohort: Path) -> None:
    archive = PublicZip(root)
    codes = pd.read_csv(cohort).code.str.replace(".", "", regex=False).str.lower()
    names = list(archive.entries)
    metadata = [n for n in names if n.endswith(("calendars/day.txt", "instruments/all.txt"))]
    for name in metadata:
        archive.save_group([name])
    if len(metadata) != 2:
        raise ValueError("Expected calendar and instrument metadata")
    missing = []
    for i, code in enumerate(codes, 1):
        wanted = [
            n
            for n in names
            if f"features/{code}/" in n
            and n.endswith(".day.bin")
            and PurePosixPath(n).name.split(".")[0]
            in {"open", "close", "high", "low", "volume", "factor", "money", "turn"}
        ]
        required = {"open", "close", "high", "low", "volume", "factor"}
        found = {PurePosixPath(n).name.split(".")[0] for n in wanted}
        if not required.issubset(found):
            missing.append({"code": code, "missing_fields": sorted(required - found)})
        else:
            archive.save_group(wanted)
        print(f"{i}/{len(codes)} {code}: {len(wanted)} fields", flush=True)
    files = [p for p in (root / "subset").rglob("*") if p.is_file()]
    write_json(
        root / "subset_manifest.json",
        {
            "source": API,
            "release_asset_id": archive.asset["id"],
            "release_asset_bytes": archive.asset["size"],
            "cohort_sha256": digest_file(cohort),
            "missing_members_retained": missing,
            "files": {str(p.relative_to(root)): digest_file(p) for p in files},
            "grade": "public adjusted-price research; not certified PIT or executable quotes",
        },
    )


def prepare_public_panel(cfg: dict) -> pd.DataFrame:
    """Keep all fixed members, including entirely missing ones; never substitute."""
    from robust_alpha.empirical_v4 import FIELDS, read_partition

    d = cfg["data"]
    directory = ROOT / d["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(ROOT / d["cohort"])
    if len(cohort) != d["assets"] or cohort.code.duplicated().any():
        raise ValueError("Invalid fixed cohort")
    cohort.to_csv(directory / "cohort.csv", index=False)
    public = ROOT / d["public_directory"]
    manifest = json.loads((public / "subset_manifest.json").read_text("utf-8"))
    if manifest["cohort_sha256"] != digest_file(ROOT / d["cohort"]):
        raise ValueError("Public subset is for a different cohort")
    for name, sha in manifest["files"].items():
        if digest_file(public / name) != sha:
            raise ValueError(f"Corrupted public input: {name}")
    subset = public / "subset"
    calendar = pd.DatetimeIndex(
        pd.to_datetime((subset / "calendars/day.txt").read_text().splitlines())
    )
    dates = calendar[(calendar >= d["start"]) & (calendar <= d["end"])]
    if dates.empty or calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError("Invalid public calendar")
    original = ROOT / "data/empirical_v4"
    independent = pd.read_parquet(original / "calendar.parquet")
    expected = pd.DatetimeIndex(
        pd.to_datetime(independent.loc[independent.is_trading_day.eq("1"), "calendar_date"])
    )
    expected = expected[(expected >= d["start"]) & (expected <= d["end"])]
    if len(dates.difference(expected)):
        raise ValueError("Public quotes contain a non-market date")
    # The public snapshot omits 32 real sessions in 2015/2016. Calendar positions
    # in the BIN files still use the public calendar; market labels use expected.
    pd.DataFrame({"date": expected.difference(dates)}).to_csv(
        directory / "public_calendar_gaps.csv", index=False
    )
    dates = expected
    independent[independent.calendar_date.between(d["start"], d["end"])].to_parquet(
        directory / "calendar.parquet", index=False
    )
    pd.read_parquet(original / "lifecycle.parquet").to_parquet(
        directory / "lifecycle.parquet", index=False
    )
    protocol = {
        "config": cfg,
        "cohort_sha256": digest_file(ROOT / d["cohort"]),
        "grade": "EXPLORATORY_ONLY",
        "public_subset_sha256": digest_file(public / "subset_manifest.json"),
    }
    frozen = directory / "protocol.json"
    if frozen.exists() and json.loads(frozen.read_text("utf-8")) != protocol:
        raise ValueError("Public-data research choices changed; create a new experiment")
    write_json(frozen, protocol)
    pieces, source_rows = [], []
    missing_codes = {item["code"] for item in manifest["missing_members_retained"]}
    for code in cohort.code:
        compact = code.replace(".", "")
        q = pd.DataFrame({"date": dates, "asset": code, "isST": np.nan, "turn_fraction": np.nan})
        if compact not in missing_codes:
            for name in ("open", "high", "low", "close", "volume", "factor"):
                values = np.fromfile(subset / "features" / compact / f"{name}.day.bin", dtype="<f4")
                start = int(values[0])
                if start < 0 or values[0] != start or start + len(values) - 1 > len(calendar):
                    raise ValueError(f"Invalid calendar offset: {compact} {name}")
                series = pd.Series(
                    values[1:].astype(float), index=calendar[start : start + len(values) - 1]
                )
                q[name] = series.reindex(dates).to_numpy()
            q["observed"] = (
                q[["open", "high", "low", "close", "volume", "factor"]].gt(0).all(axis=1)
            )
            for name in ("open", "high", "low", "close"):
                q[f"research_{name}"] = q[name].where(q.observed)
            q["amount"] = (q.close * q.volume).where(q.observed)
            q["source"] = "qlib_public_v3"
        elif compact in {"sz002018", "sz000693"}:
            raw = read_partition(
                cfg,
                "quotes",
                code=code,
                fields=FIELDS,
                start_date="2015-01-01",
                end_date="2023-12-31",
                frequency="d",
                adjustflag="3",
            )
            raw["date"] = pd.to_datetime(raw.date)
            raw = raw.set_index("date").reindex(dates)
            for name in ("open", "high", "low", "close", "volume", "amount", "tradestatus", "isST"):
                q[name] = pd.to_numeric(raw[name], errors="coerce").to_numpy()
            a = read_partition(
                cfg, "adjustment", code=code, start_date="1990-01-01", end_date="2023-12-31"
            )
            a["date"] = pd.to_datetime(a.dividOperateDate)
            a["factor"] = pd.to_numeric(a.backAdjustFactor, errors="raise")
            q = pd.merge_asof(
                q, a[["date", "factor"]].sort_values("date"), on="date", direction="backward"
            )
            q["observed"] = q.tradestatus.eq(1) & q.volume.gt(0) & q.amount.gt(0) & q.factor.gt(0)
            for name in ("open", "high", "low", "close"):
                q[f"research_{name}"] = (q[name] * q.factor).where(q.observed)
            q["volume"] = (q.volume / q.factor).where(q.observed)
            q["source"] = "baostock_cached_fallback"
        else:
            for name in (
                "research_open",
                "research_high",
                "research_low",
                "research_close",
                "volume",
                "amount",
            ):
                q[name] = np.nan
            q["observed"] = False
            q["source"] = "missing_retained"
        source_rows.append(
            {"code": code, "source": q.source.iloc[0], "observed": int(q.observed.sum())}
        )
        pieces.append(q)
    pd.DataFrame(source_rows).to_csv(directory / "source_coverage.csv", index=False)
    result = (
        pd.concat(pieces, ignore_index=True).sort_values(["asset", "date"]).reset_index(drop=True)
    )
    visible = result[result.source.eq("qlib_public_v3") & result.observed]
    reset = (
        visible.assign(reset=visible.research_close.eq(1))
        .groupby("date")
        .agg(reset_share=("reset", "mean"), n_assets=("asset", "size"))
    )
    breaks = reset[reset.reset_share.ge(0.8) & reset.n_assets.ge(50)].reset_index()
    breaks.to_csv(directory / "normalization_breaks.csv", index=False)
    # A common reset to exactly 1 is a vendor normalization seam, not a return.
    # Do not invent bridge returns: break label/feature intervals at that point.
    result["price_segment"] = 0
    for date in breaks.date:
        result.loc[result.source.eq("qlib_public_v3") & result.date.ge(date), "price_segment"] += 1
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "data/qlib_public")
    parser.add_argument("--cohort", type=Path, default=ROOT / "data/empirical_v4/cohort.csv")
    args = parser.parse_args()
    acquire_subset(args.directory, args.cohort)


if __name__ == "__main__":
    main()
