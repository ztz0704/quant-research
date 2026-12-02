"""Download the pinned public Mirro-Ex L1 sample, verifying upstream LFS hashes."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.request import urlopen

REPO = "cooronxon/AShareTickData"
REVISION = "cf50faff46a1118524c83b386f32e47d710441f4"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/raw/mirro_ex"


def read_url(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=25) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            sleep(1 + attempt)


def fetch(endpoint):
    metadata = json.loads(read_url(f"{endpoint}/api/datasets/{REPO}/revision/{REVISION}?blobs=true"))
    if metadata["sha"] != REVISION:
        raise ValueError("Unexpected dataset revision")
    files = [r for r in metadata["siblings"] if r["rfilename"].startswith("L1_snapshot/")
             and r["rfilename"].endswith(".parquet")]
    if not files:
        raise ValueError("No quote files at pinned revision")

    def download(info):
        relative = info["rfilename"]
        path = CACHE / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = path.read_bytes() if path.exists() else b""
        expected = info.get("lfs", {}).get("sha256")

        def matches(data):
            if len(data) != info["size"]:
                return False
            if expected:
                return hashlib.sha256(data).hexdigest() == expected
            blob = f"blob {len(data)}\0".encode() + data
            return hashlib.sha1(blob).hexdigest() == info["blobId"]

        if not matches(payload):
            payload = read_url(f"{endpoint}/datasets/{REPO}/resolve/{REVISION}/{relative}")
            if not matches(payload):
                raise ValueError(f"Content mismatch: {relative}")
            temporary = path.with_suffix(".partial")
            temporary.write_bytes(payload)
            temporary.replace(path)
        return {"path": relative, "sha256": hashlib.sha256(payload).hexdigest()}

    with ThreadPoolExecutor(4) as pool:
        manifest = list(pool.map(download, files))
    output = ROOT / "outputs/parent_execution"
    output.mkdir(parents=True, exist_ok=True)
    (output / "sources.json").write_text(json.dumps(
        {"repository": REPO, "revision": REVISION, "files": manifest}, indent=2), encoding="utf-8")
    print(f"Verified {len(manifest)} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="https://huggingface.co")
    fetch(parser.parse_args().endpoint.rstrip("/"))
