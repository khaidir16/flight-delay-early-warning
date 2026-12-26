"""Download original BTS and NOAA records. Run one acquisition phase at a time."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import requests
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
META = RAW / "metadata"
MANIFEST = ROOT / "DATASET_MANIFEST.csv"
NOAA = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/"
YEARS = range(2018, 2026)
SOURCES = {
    "ourairports.csv": "https://ourairports.com/data/airports.csv",
    "airportsdata.csv": "https://raw.githubusercontent.com/mborsetti/airportsdata/main/airportsdata/airports.csv",
    "ghcnh-station-list.csv": NOAA + "doc/ghcnh-station-list.csv",
    "isd-history.csv": "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv",
    "stations.cache.json.gz": "https://aviationweather.gov/data/cache/stations.cache.json.gz",
    **{
        name: NOAA + "doc/" + name
        for name in (
            "ghcnh_DOCUMENTATION.pdf",
            "ghcnh-sky-cover-elements.pdf",
            "ghcnh-present-weather-elements.pdf",
            "ghcnh-version-updates.pdf",
            "ghcnh-inventory.txt",
        )
    },
}
LOCAL = threading.local()
FIELDS = [
    "path",
    "source",
    "period",
    "station",
    "url",
    "downloaded_utc",
    "last_modified",
    "etag",
    "bytes",
    "uncompressed_bytes",
    "sha256",
    "source_sha256",
    "status",
    "error",
]


def load_manifest(file=MANIFEST):
    if not file.exists():
        return {}
    with file.open(encoding="utf-8") as f:
        return {r["path"]: r for r in csv.DictReader(f)}


def write_csv(path, rows, fields=None):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def tasks(phase):
    if phase == "supplement":
        sites = [("724754-23186", year) for year in YEARS]
        sites.extend([("725710-94025", 2025), ("999999-94099", 2019)])
        for site, year in sites:
            name = f"{site}-{year}.gz"
            yield RAW / "isd" / name, "ISD", str(year), site, [
                f"https://www.ncei.noaa.gov/pub/data/noaa/{year}/{name}"
            ]
        with (ROOT / "AIRPORT_WEATHER_STATION_MAPPING.csv").open() as f:
            codes = sorted(
                {
                    r["icao"]
                    for r in csv.DictReader(f)
                    if r["year"] == "2025" and int(r["departures"]) and int(r["in_scope"])
                }
            )
        batches = [
            (f"20250829_20250902_{i//25:02}", codes[i : i + 25], "2025-08-29", "2025-09-03")
            for i in range(0, len(codes), 25)
        ]
        batches.extend(
            [
                ("XWA", ["KXWA"], "2019-11-01", "2019-12-01"),
                ("HDN", ["KHDN"], "2025-04-01", "2025-08-01"),
                ("PBI", ["KDJT"], "2025-08-29", "2025-09-03"),
            ]
        )
        for name, chunk, start, end in batches:
            a, b = datetime.fromisoformat(start), datetime.fromisoformat(end)
            params = dict(
                station=chunk,
                data="all",
                year1=a.year,
                month1=a.month,
                day1=a.day,
                year2=b.year,
                month2=b.month,
                day2=b.day,
                tz="Etc/UTC",
                format="onlycomma",
                latlon="yes",
                elev="yes",
                missing="M",
                trace="T",
                direct="no",
                report_type=[3, 4],
            )
            url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + urlencode(
                params, doseq=True
            )
            yield RAW / "iem" / f"{name}.csv", "IEM", start + "/" + end, ";".join(chunk), [url]
    if phase in ("base", "metadata"):
        for name, url in SOURCES.items():
            yield META / name, "metadata", "", "", [url]
    if phase in ("base", "flights"):
        for year in YEARS:
            for month in range(1, 13):
                name = (
                    f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
                )
                urls = [
                    f"https://{host}/PREZIP/{name}"
                    for host in ("www.transtats.bts.gov", "transtats.bts.gov")
                ]
                yield RAW / "bts" / f"{year}-{month:02}.zip", "BTS", f"{year}-{month:02}", "", urls
    if phase in ("weather", "buffers"):
        with (ROOT / "AIRPORT_WEATHER_STATION_MAPPING.csv").open() as f:
            stations = {r["station"] for r in csv.DictReader(f) if r["station"]}
        if not stations:
            raise ValueError("Empty station selection")
        coverage = inventory(stations)
        for year in YEARS if phase == "weather" else [2017, 2026]:
            for station in sorted(stations):
                if not sum(coverage.get((station, year), [])):
                    continue
                name = f"GHCNh_{station}_{year}.parquet"
                yield (
                    RAW / "ghcnh" / str(year) / name,
                    "GHCNh",
                    str(year),
                    station,
                    [NOAA + f"access/by-year/{year}/parquet/{name}"],
                )


def inventory(stations):
    data = {}
    with (META / "ghcnh-inventory.txt").open() as f:
        if not f.readline().startswith("GHCNh_ID"):
            raise ValueError("Unexpected NOAA inventory")
        for line in f:
            if line[:11] in stations:
                code, year, *counts = line.split()
                if len(counts) != 12:
                    raise ValueError(line)
                data[code, int(year)] = list(map(int, counts))
    if stations and not data:
        raise ValueError("No stations found in inventory")
    return data


def verify(part, path, source, period, station):
    if source == "ISD":
        with gzip.open(part) as f:
            data = f.read()
        if not data or any(
            line[4:19].decode() != station.replace("-", "") + period for line in data.splitlines()
        ):
            raise ValueError("Invalid ISD station-year")
        return len(data)
    if source == "IEM":
        start, end = period.split("/")
        expected = set(station.split(";"))
        if expected == {"KDJT"}:
            expected = {"KPBI"}
        with part.open() as f:
            reader = csv.DictReader(f)
            n = 0
            for row in reader:
                if not (start <= row.get("valid", "")[:10] < end) or not row.get("metar"):
                    raise ValueError("Invalid IEM date or METAR")
                if row["metar"].partition(" ")[0] not in expected:
                    raise ValueError("Unexpected ICAO in METAR")
                n += 1
            if not n:
                raise ValueError("Empty IEM response")
        return part.stat().st_size
    if path.name == "stations.cache.json.gz":
        with gzip.open(part) as f:
            data = f.read()
        if not any(r.get("icaoId") == "KATL" for r in json.loads(data)):
            raise ValueError("Unexpected Aviation Weather Center catalog")
        return len(data)
    if source == "BTS":
        year, month = map(int, period.split("-"))
        with zipfile.ZipFile(part) as archive:
            files = [z for z in archive.infolist() if z.filename.lower().endswith(".csv")]
            if len(files) != 1 or not files[0].filename.endswith(f"_{year}_{month}.csv"):
                raise ValueError("Unexpected monthly archive")
            if archive.testzip() is not None:
                raise ValueError("CRC mismatch")
            with archive.open(files[0]) as f:
                if b"DepDel15" not in f.readline() or not f.readline().strip():
                    raise ValueError("Missing BTS columns or data")
            return files[0].file_size
    if source == "GHCNh":
        with pq.ParquetFile(part) as p:
            if not p.metadata.num_rows or "temperature_Report_Type" not in p.schema_arrow.names:
                raise ValueError("Invalid NOAA schema")
            keys = p.read(columns=["STATION", "Year"], use_threads=False)
            if keys[0].unique().to_pylist() != [station] or keys[1].unique().to_pylist() != [
                period
            ]:
                raise ValueError("Unexpected NOAA station or year")
            return sum(p.metadata.row_group(i).total_byte_size for i in range(p.num_row_groups))
    else:
        with part.open("rb") as f:
            start = f.read(512)
        if (
            (path.suffix == ".txt" and not start.startswith(b"GHCNh_ID"))
            or len(start) < 512
            or (path.suffix == ".pdf" and not start.startswith(b"%PDF"))
            or (path.suffix == ".csv" and (start.count(b",") < 6 or b"<html" in start.lower()))
        ):
            raise ValueError("Invalid metadata response")
    return part.stat().st_size


def transfer(url, part):
    if not hasattr(LOCAL, "client"):
        LOCAL.client = requests.Session()
    tag = part.with_suffix(".etag")
    headers = {"Accept-Encoding": "identity"}
    offset = part.stat().st_size if part.exists() and tag.exists() else 0
    if offset:
        with LOCAL.client.head(
            url, headers=headers, timeout=(18, 45), allow_redirects=True
        ) as head:
            if (
                head.status_code == 200
                and int(head.headers.get("Content-Length", 0)) == offset
                and head.headers.get("ETag") == tag.read_text()
            ):
                return head.url, head.headers
        headers.update({"Range": f"bytes={offset}-", "If-Range": tag.read_text()})
    with LOCAL.client.get(url, stream=True, headers=headers, timeout=(18, 100)) as resp:
        if resp.status_code == 416:
            part.unlink(missing_ok=True)
        resp.raise_for_status()
        if resp.status_code == 206:
            span = resp.headers["Content-Range"]
            if not span.startswith(f"bytes {offset}-"):
                raise ValueError("Wrong range")
            expected = int(span.split("/")[-1])
        else:
            offset = 0
            expected = int(resp.headers.get("Content-Length", 0))
        if resp.headers.get("Content-Encoding", "identity") != "identity":
            raise ValueError("Unexpected transfer encoding")
        validator = resp.headers.get("ETag") or resp.headers.get("Last-Modified")
        if validator:
            tag.write_text(validator)
        else:
            tag.unlink(missing_ok=True)
        with part.open("ab" if offset else "wb") as out:
            for b in resp.iter_content(512 * 1024):
                out.write(b)
        if not part.stat().st_size or (expected and part.stat().st_size != expected):
            raise IOError("Incomplete transfer")
        return resp.url, resp.headers


def fetch(job, previous):
    path, src, period, station, urls = job
    key = path.relative_to(ROOT).as_posix()
    old = previous.get(key)
    if (
        old
        and old["status"] == "verified"
        and path.exists()
        and int(old["bytes"]) == path.stat().st_size
        and checksum(path) == old["sha256"]
    ):
        if src == "IEM":
            if old["url"] not in urls:
                raise ValueError(f"Changed IEM query for archived file: {path}")
            verify(path, path, src, period, station)
        return old
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    row = dict(path=key, source=src, period=period, station=station)
    for attempt in range(5):
        url = urls[attempt % len(urls)]
        try:
            if shutil.disk_usage(path.parent).free < 5 * 1024**3:
                raise RuntimeError("Less than 5 GiB free")
            actual, headers = transfer(url, part)
            try:
                size = verify(part, path, src, period, station)
            except (zipfile.BadZipFile, ValueError):
                part.unlink(missing_ok=True)
                raise
            digest = checksum(part)
            part.replace(path)
            part.with_suffix(".etag").unlink(missing_ok=True)
            return dict(
                row,
                url=actual,
                downloaded_utc=datetime.fromtimestamp(
                    path.stat().st_mtime, timezone.utc
                ).isoformat(),
                last_modified=headers.get("Last-Modified", ""),
                etag=headers.get("ETag", ""),
                bytes=path.stat().st_size,
                uncompressed_bytes=size,
                sha256=digest,
                source_sha256=digest,
                status="verified",
                error="",
            )
        except (requests.RequestException, OSError, ValueError, zipfile.BadZipFile) as exc:
            status = exc.response.status_code if isinstance(exc, requests.HTTPError) else 0
            row.update(status="not_found" if status == 404 else "error", url=url, error=str(exc))
            if status == 404 and attempt >= len(urls):
                break
            if attempt < 4:
                delay = 2**attempt
                if status == 429:
                    retry = exc.response.headers.get("Retry-After", "")
                    delay = max(60 * 2**attempt, int(retry) if retry.isdigit() else 0)
                time.sleep(delay + random.random())
    return row


def run(phase, workers):
    target = ROOT / "data" / f"{phase}.csv"
    previous = {**load_manifest(), **load_manifest(target)}
    jobs = list(tasks(phase))
    if not jobs:
        raise ValueError(f"No jobs for {phase}")
    keys = {j[0].relative_to(ROOT).as_posix() for j in jobs}
    records = {k: v for k, v in previous.items() if k in keys}
    bad = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = [pool.submit(fetch, job, previous) for job in jobs]
        for n, future in enumerate(as_completed(queue), 1):
            row = future.result()
            records[row["path"]] = row
            if row["status"] != "verified":
                bad += 1
                if bad < 10:
                    print(row["path"], row["error"], flush=True)
            if n % 10 == 0 or n == len(jobs) or n == 1:
                write_csv(target, [records[k] for k in sorted(records)], FIELDS)
            if n % 50 == 0 or n == len(jobs) or n == 1:
                print(f"{phase}: {n}/{len(jobs)}, {bad} unavailable", flush=True)
    return int(bad > 0)


def merge():
    records = load_manifest()
    for phase in (
        "base",
        "metadata",
        "flights",
        "inventory",
        "extra",
        "weather",
        "buffers",
        "supplement",
    ):
        for k, row in load_manifest(ROOT / "data" / f"{phase}.csv").items():
            if k not in records or row["downloaded_utc"] >= records[k]["downloaded_utc"]:
                records[k] = row
    write_csv(MANIFEST, [records[k] for k in sorted(records)], FIELDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=["base", "metadata", "flights", "weather", "buffers", "supplement", "merge"],
    )
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    if args.phase != "merge":
        raise SystemExit(run(args.phase, args.workers))
    merge()
