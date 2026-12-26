"""Validate NOAA files against monthly inventory and profile every column."""

import csv
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("POLARS_MAX_THREADS", "5")
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from acquire import ROOT, checksum, inventory, load_manifest, write_csv
from flights import CACHE
from mapping import MAPPING

OBS = CACHE / "observations"
CORE = [
    "temperature",
    "dew_point_temperature",
    "wind_speed",
    "wind_gust",
    "visibility",
    "ceiling_height",
]
RANGES = [(-90, 60), (-100, 60), (0, 115), (0, 150), (0, 200), (0, 22000)]
AVIATE = ["FM15", "FM16"]
LEGACY = ["313", "314", "315", "322", "335", "343", "344", "346"]
OTHER = ["220", "221", "222", "223", "347", "348"]
PILOT_QC = {
    "wind_speed": r"^([NCHV]|)$",
    "visibility": r"^([NPV]|)$",
    "ceiling_height": r"^[ABCDEMPRSUWV]?;[NY]?$",
}


def accepted(name, bounds, allowed):
    col = pl.col
    x = col(name).cast(pl.Float64, strict=False)
    src, qc, method, report = [
        col(name + "_" + s)
        for s in ("Source_Code", "Quality_Code", "Measurement_Code", "Report_Type")
    ]
    good = (src.is_in(LEGACY) & qc.is_in(["0", "1", "4", "5", "9"])) | (
        src.is_in(OTHER) & (qc == "1")
    )
    measure = method.fill_null("").str.contains(PILOT_QC.get(name, "^$"))
    same_site = col(name + "_Source_Station_ID").is_in(allowed)
    return (
        pl.when(report.is_in(AVIATE) & good & measure & same_site & x.is_between(*bounds))
        .then(x)
        .alias(name)
    )


def analyze(job):
    path, expected, digest, allowed, refresh = job
    _, station, yy = path.stem.split("_")
    out = OBS / path.name
    summary = out.with_suffix(".json")
    if checksum(path) != digest:
        raise ValueError(f"Checksum mismatch: {path}")
    if not refresh and summary.exists() and out.exists():
        old = json.loads(summary.read_text())
        if old["sha256"] == digest and old.get("allowed") == allowed:
            return
    with pq.ParquetFile(path) as f:
        arrow = f.read(use_threads=False)
    schema = hashlib.sha256(str(arrow.schema.remove_metadata()).encode()).hexdigest()[:16]
    missing = {}
    for k, arr in zip(arrow.column_names, arrow.columns):
        count = arr.null_count
        if pa.types.is_string(arr.type) and count < len(arr):
            count += pc.sum(pc.equal(arr, "")).as_py() or 0
        missing[k] = count
    fields = ["STATION", "DATE", "Year", "Month", "Day", "Hour", "Minute", "LATITUDE", "LONGITUDE"]
    fields += [
        k for k in arrow.column_names if k in CORE or any(k.startswith(c + "_") for c in CORE)
    ]
    x = pl.from_arrow(arrow.select(fields))
    t = pl.col("DATE").str.strptime(pl.Datetime, "%Y-%m-%dT%H:%M:%S")
    x = x.with_columns(t.alias("utc"))
    mismatch = x.select(
        pl.any_horizontal(
            [
                pl.col("STATION") != station,
                pl.col("Year") != yy,
                pl.col("DATE")
                != pl.concat_str(
                    [
                        "Year",
                        pl.lit("-"),
                        "Month",
                        pl.lit("-"),
                        "Day",
                        pl.lit("T"),
                        "Hour",
                        pl.lit(":"),
                        "Minute",
                        pl.lit(":00"),
                    ]
                ),
            ]
        )
        .fill_null(True)
        .sum()
    ).item()
    if mismatch or x["utc"].null_count():
        raise ValueError(f"Invalid time or station: {path}")
    counts = Counter(x["Month"].to_list())
    months = [counts[f"{m:02}"] for m in range(1, 13)]
    dup = x["utc"].is_duplicated()
    duplicates = x.height - x["utc"].n_unique()
    exact = 0
    if duplicates:
        repeated = pl.from_arrow(arrow.filter(pa.array(dup.to_arrow())))
        exact = repeated.height - repeated.unique().height
    raw_aviation = x.select(
        pl.any_horizontal([pl.col(k + "_Report_Type").is_in(AVIATE) for k in CORE]).sum()
    ).item()
    clean = x.select("utc", *[accepted(n, b, allowed) for n, b in zip(CORE, RANGES)])
    if duplicates:
        clean = clean.group_by("utc").agg(
            [
                pl.when(pl.col(c).drop_nulls().n_unique() == 1)
                .then(pl.col(c).drop_nulls().first())
                .alias(c)
                for c in CORE
            ]
        )
    clean = clean.filter(pl.any_horizontal(pl.col(CORE).is_not_null())).sort("utc")
    good = {k: clean.height - clean[k].null_count() for k in CORE}
    times = clean["utc"]
    report_months = Counter(times.dt.month().to_list())
    aviation = [report_months[m] for m in range(1, 13)]
    coords = x.select("LATITUDE", "LONGITUDE").unique().rows()
    ids = sorted(set(v for k in CORE for v in x[k + "_Source_Station_ID"].unique() if v))
    record = dict(
        station=station,
        year=int(yy),
        rows=x.height,
        sha256=digest,
        schema=schema,
        columns=len(missing),
        first=str(x["utc"].min()),
        last=str(x["utc"].max()),
        coordinates=coords,
        source_ids=ids,
        allowed=allowed,
        missing=missing,
        monthly=months,
        inventory=expected,
        duplicate_extra=duplicates,
        exact_extra=exact,
        aviation=raw_aviation,
        usable=clean.height,
        usable_months=aviation,
        good=good,
        first_usable=str(times.min() or ""),
        last_usable=str(times.max() or ""),
    )
    clean.select("utc", *[pl.col(k).is_not_null().alias(k) for k in CORE]).write_parquet(out)
    summary.write_text(json.dumps(record))


def profiles():
    return [json.loads(p.read_text()) for p in sorted(OBS.glob("GHCNh_*.json"))]


def run(refresh=False):
    OBS.mkdir(exist_ok=True, parents=True)
    entries = {
        **load_manifest(),
        **load_manifest(ROOT / "data/weather.csv"),
        **load_manifest(ROOT / "data/buffers.csv"),
    }
    files = [r for r in entries.values() if r["source"] == "GHCNh" and r["status"] == "verified"]
    inv = inventory({r["station"] for r in files})
    with MAPPING.open() as f:
        sites = {
            r["station"]: sorted({"ICAO-" + r["icao"], *r["isd_ids"].split(";")} - {""})
            for r in csv.DictReader(f)
            if r["station"]
        }
    # WBAN 94099 is the GHCNh site suffix. ISD 726720-24061 links KRIW to WMO 72672.
    if "ICAO-KXWA" in sites.get("USW00094099", []):
        sites["USW00094099"].append("999999-94099")
    if "726720-24061" in sites.get("USW00024061", []):
        sites["USW00024061"].append("WMO-72672")
    jobs = [
        (
            ROOT / r["path"],
            inv.get((r["station"], int(r["period"])), [0] * 12),
            r["sha256"],
            sites[r["station"]],
            refresh,
        )
        for r in files
    ]
    if not jobs:
        raise ValueError("Weather acquisition not started")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, _ in enumerate(pool.map(analyze, jobs), 1):
            if n % 400 == 0 or n == len(jobs):
                print(n, "of", len(jobs), "station-years validated", flush=True)


def annotate(data):
    lookup = {(r["station"], r["year"]): r for r in data}
    with MAPPING.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        w = lookup.get((r["station"], int(r["year"])))
        if not w:
            if r["station"]:
                r["status"] = "absent_file"
            continue
        for k in ("rows", "first", "last", "first_usable", "last_usable", "usable"):
            r[k] = w[k]
        r["usable_months"] = sum(v > 0 for v in w["usable_months"])
        r["monthly_qc"] = ";".join(map(str, w["usable_months"]))
        r["station_coordinates"] = len(w["coordinates"])
        ids = set(w["source_ids"])
        evidence = set(w["allowed"])
        r["id_evidence"] = ";".join(sorted(ids & evidence))
        if float(r["km"]) > 4 or len(w["coordinates"]) != 1:
            r["status"] = "location_review"
            continue
        if not w["usable"]:
            r["status"] = "no_aviation_qc"
        elif r["station_icao"] and r["station_icao"] != r["icao"] and not r["id_evidence"]:
            r["status"] = "alias_review"
        else:
            r["status"] = "matched"
    write_csv(MAPPING, rows, list(dict.fromkeys(k for r in rows for k in r)))
    return rows


if __name__ == "__main__":
    run()
    print(Counter(r["status"] for r in annotate(profiles())))
