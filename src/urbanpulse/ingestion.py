"""Download official TLC files once, atomically, and record provenance in a manifest."""

import hashlib
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from .config import RAW, load_config, month_range

ATTEMPTS = 5
MANIFEST = RAW / "manifest.json"


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, dest: Path, known: dict | None) -> dict:
    """Return the manifest entry for ``url``; download only when absent or altered."""
    if dest.exists() and known and dest.stat().st_size == known["bytes"]:
        return known
    for attempt in range(ATTEMPTS):
        try:
            return _download(url, dest)
        except OSError as e:  # URLError, timeouts and truncation are all OSError
            if attempt == ATTEMPTS - 1:
                raise
            print(f"retry {dest.name}: {e}", flush=True)
            time.sleep(5 * 2**attempt)
    raise AssertionError("unreachable")


def _download(url: str, dest: Path) -> dict:
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r:
        expected = int(r.headers["Content-Length"])
        modified = r.headers.get("Last-Modified")
        # A complete file left by an interrupted run is adopted instead of re-downloaded.
        if not (dest.exists() and dest.stat().st_size == expected):
            with part.open("wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            if part.stat().st_size != expected:
                part.unlink()
                raise OSError(f"Truncated download: {url}")
            part.replace(dest)
    return {
        "url": url,
        "bytes": expected,
        "sha256": _sha256(dest),
        "last_modified": modified,
        "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def download(months: list[str] | None = None) -> dict:
    cfg = load_config()["data"]
    months = months or month_range(cfg["yellow_start"], cfg["yellow_end"])
    names = {
        "taxi_zone_lookup.csv": "misc/taxi_zone_lookup.csv",
        "taxi_zones.zip": "misc/taxi_zones.zip",
        **{
            f"yellow_tripdata_{m}.parquet": f"trip-data/yellow_tripdata_{m}.parquet" for m in months
        },
    }
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    with ThreadPoolExecutor(4) as pool:
        jobs = {
            n: pool.submit(fetch, f"{cfg['base_url']}/{p}", RAW / n, manifest.get(n))
            for n, p in names.items()
        }
    # Record what succeeded even when another file failed, so a rerun resumes.
    manifest.update({n: j.result() for n, j in jobs.items() if not j.exception()})
    MANIFEST.write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n")
    failed = {n: j.exception() for n, j in jobs.items() if j.exception()}
    if failed:
        raise OSError(f"Downloads failed, rerun to resume: {failed}")
    return manifest
