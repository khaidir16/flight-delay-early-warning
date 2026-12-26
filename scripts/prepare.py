"""Freeze the protocol, reconcile all BTS clocks, and extract eligible GHCNh values."""

import csv
import json
import math
import os
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from email.utils import parsedate_to_datetime

os.environ.setdefault("POLARS_MAX_THREADS", "5")
import numpy as np
import polars as pl

from acquire import ROOT, RAW, MANIFEST, YEARS, checksum, write_csv
from flights import KEY, PILOT, STATES
from mapping import MAPPING
from report import verify_sources
from weather import CORE, OBS, RANGES, accepted

C = pl.col
WORK = ROOT / "data/preprocessing"
OUTPUT = ROOT / "data/processed"
HOLD = ROOT / "AIRPORT_HOLDOUT_MANIFEST.csv"
CONFIG = ROOT / "EXPERIMENT_CONFIGURATION.json"
SPLITS = ROOT / "DATASET_SPLIT_MANIFEST.csv"
MONTHS = [f"{y}-{m:02}" for y in YEARS for m in range(1, 13)]
HOURS = (6, 3, 1)
LAGS = (30, 15, 60)
SEED = 2718
F = [
    "carrier",
    "distance_mi",
    *[f"{k}_{v}" for k in ("minute", "weekday", "month") for v in ("sin", "cos")],
]
MASKS = [k + "_missing" for k in [*CORE, "age_min"]]
W = [*CORE, "age_min", *MASKS]
ID = ["service_date", "carrier", "flight_no", "origin", "dest", "minute"]
DEV = ["train", "refit_bridge", "tune", "calibration", "validation"]
REFIT = DEV[:3]
TEST = ["test_seen", "test_unseen"]
PERIODS = [
    ("2018-01", "2021-09", "train"),
    ("2021-10", "2021-12", "refit_bridge"),
    ("2022-01", "2022-09", "tune"),
    ("2022-10", "2022-12", "embargo"),
    ("2023-01", "2023-06", "calibration"),
    ("2023-07", "2023-09", "embargo"),
    ("2023-10", "2024-09", "validation"),
    ("2024-10", "2024-12", "embargo"),
    ("2025-01", "2025-12", "test"),
]


def phase(month):
    return next(name for start, end, name in PERIODS if start <= month <= end)


def read_bts(month, columns):
    with zipfile.ZipFile(RAW / "bts" / f"{month}.zip") as z:
        (name,) = [n for n in z.namelist() if n.lower().endswith(".csv")]
        return pl.read_csv(z.read(name), columns=columns, infer_schema=False, null_values="")


def in_scope():
    return C("OriginState").is_in(STATES) & C("DestState").is_in(STATES)


def allocation(counts):
    rng = np.random.Generator(np.random.PCG64(SEED))
    ids = sorted(counts, key=lambda k: (counts[k], k))
    result = {}
    for tier, group in enumerate(np.array_split(ids, 3), 1):
        for rank, aid in enumerate(rng.permutation(sorted(group)), 1):
            result[int(aid)] = (tier, rank, int(rank <= math.ceil(len(group) / 5)))
    return result


def lock_airports(mapping):
    counts = Counter()
    for month in MONTHS[:12]:
        x = read_bts(month, ["OriginAirportID", "OriginState", "DestState"])
        for aid, n in x.filter(in_scope()).group_by("OriginAirportID").len().rows():
            counts[int(aid)] += n
    assignment = allocation(counts)
    rows = []
    for r in mapping:
        if r["year"] != "2018" or r["in_scope"] != "1":
            continue
        aid = int(r["airport_id"])
        tier, rank, u = assignment.get(aid, (0, 0, 0))
        rows.append(
            dict(
                airport_id=aid,
                iata=r["iata"],
                scheduled_2018=counts[aid],
                tertile=tier,
                permutation_rank=rank,
                holdout=u,
                seed=SEED,
            )
        )
    if len(rows) != 381 or sum(r["scheduled_2018"] for r in rows) != sum(counts.values()):
        raise ValueError("Airport census mismatch")
    if HOLD.exists():
        with HOLD.open() as f:
            if list(csv.DictReader(f)) != [{k: str(v) for k, v in row.items()} for row in rows]:
                raise ValueError("Airport assignment differs from lock")
    else:
        write_csv(HOLD, rows)
    return [r["airport_id"] for r in rows if r["holdout"]]


def lock_protocol(held, sources):
    release = []
    for r in sources:
        if r["source"] != "BTS":
            continue
        m = r["period"]
        for stage, start, end, boundary in [
            ("train", "2018-01", "2021-09", "2022-01-01"),
            ("refit", "2018-01", "2022-09", "2023-01-01"),
            ("calibration", "2023-01", "2023-06", "2023-10-01"),
            ("validation", "2023-10", "2024-09", "2025-01-01"),
        ]:
            if start <= m <= end:
                mod = parsedate_to_datetime(r["last_modified"]).date().isoformat()
                release.append(
                    dict(
                        stage=stage,
                        month=m,
                        modified=mod,
                        boundary=boundary,
                        later_snapshot=mod >= boundary,
                    )
                )
    write_csv(WORK / "release.csv", release)
    config = dict(
        design="retrospective replay; final archived schedule assumed known by H-6; corrected archives, not live vintages",
        inputs={
            p.name: checksum(p) for p in [HOLD, MANIFEST, MAPPING, ROOT / "scripts/weather.py"]
        },
        versions=dict(polars=pl.__version__, numpy=np.__version__),
        seed=SEED,
        airport_draw="PCG64; 2018 in-scope scheduled departures incl cancellations, ID tie break, array_split, sorted-ID permutation, ceiling 20% per tertile",
        holdout=sorted(held),
        service_months=PERIODS,
        refit_union=REFIT,
        embargo="no evaluation or fitting; refit_bridge is used only at refit",
        development="exclude either endpoint in U before any fit",
        test="U origin reserved, any destination; K both endpoints present as refit origins; other routes descriptive only",
        target="DepDelay >= 15 agrees with DepDel15; operated, including valid diversions; DepDelay > -60",
        horizons=HOURS,
        lag_minutes=LAGS,
        primary_lag=30,
        max_age_min=120,
        source="GHCNh only; latest eligible FM15/FM16; no fallback to IEM or ISD",
        features={"A": F, "B": F + W, "coverage_only": F + ["age_min"] + MASKS},
        fit_only="learn on train, reset on refit_union; median, drop all-null continuous fields, retain masks; standardize LR/GAM/MLP; one-hot carrier with unknown, categorical for CatBoost",
        class_weight=None,
        resampling=False,
        models={
            "baseline": {
                "group": ["carrier", "month", "minute//360"],
                "prior_weight": 100,
                "fallback": "fit prevalence",
            },
            "LogisticRegression": {"C": [0.01, 0.1, 1, 10], "penalty": "l2"},
            "GAM": {
                "basis_size": [6, 10],
                "penalty": [0.1, 1, 10],
                "basis": "cubic, second differences",
            },
            "RandomForest": {
                "max_depth": [8, 14],
                "min_samples_leaf": [25, 100, 400],
                "n_estimators": 300,
                "max_features": "sqrt",
                "bootstrap": True,
            },
            "LightGBM": {
                "num_leaves": [15, 31, 63],
                "learning_rate": [0.03, 0.08],
                "n_estimators": 400,
                "min_child_samples": 100,
            },
            "CatBoost": {
                "depth": [4, 6, 8],
                "learning_rate": [0.03, 0.08],
                "iterations": 400,
                "grow_policy": "SymmetricTree",
            },
            "MLP": {
                "hidden_units": [32, 64, 128],
                "dropout": [0, 0.2],
                "activation": "relu",
                "optimizer": "Adam",
                "learning_rate": 0.001,
                "epochs": 20,
                "batch_size": 1024,
            },
        },
        selection="Cartesian grid in listed order, first minimum tune log loss, clip [1e-6,1-1e-6]; one A, B mean across leads with shared settings, separate fits",
        calibration="unweighted logit slope/intercept per score including baseline; stop on failure or nonpositive slope",
        threshold=dict(
            split="validation",
            fpr_max=0.10,
            policy="p >= t; distinct scores and >1 sentinel; max recall, then min FPR, then max t; lock globally before test",
        ),
        primary=dict(
            model="LightGBM",
            features="B",
            group="test_unseen",
            recall_lower=0.20,
            fpr_upper=0.12,
            rule="largest supported lead, simultaneous one-sided 95% max signed errors eq.20; none if empty; not estimable if class absent",
        ),
        bootstrap=dict(
            seed=SEED,
            replicates=2000,
            days=7,
            sensitivity_days=14,
            unit="scheduled UTC dates, overlapping blocks, shared test draws, independent validation; secondary origin resampling within tertiles",
        ),
        contrasts=[
            "paired B-A and successive B leads for recall/FPR; ten max-absolute tests in U",
            "K minus validation restricted to K endpoints; U minus K; shared destinations",
            "flight and airport macro; tertiles; true/false warnings per 1000",
            "precision, F1, ROC AUC, average precision, Brier, log loss, validation deciles and isotonic diagnostics",
        ],
        sensitivity=[
            "refit/recalibrate/relock at lags 15/60, coverage_only, omit 2020-21, and exclude later BTS snapshots",
            "fixed rules: all leads matched, own cutoff cohort, 10% test ceiling",
        ],
        revision_exceptions=[r for r in release if r["later_snapshot"]],
        training_gate="development-only runtime/memory pilot; no access to test labels for tuning or thresholding",
    )
    text = json.dumps(config, indent=2) + "\n"
    if CONFIG.exists() and CONFIG.read_text() != text:
        raise ValueError("Protocol differs from lock; use a separate versioned snapshot")
    CONFIG.write_text(text)


def minutes(k):
    x = C(k).cast(pl.Int32)
    return (x // 100) * 60 + x % 100


def clocks(x):
    parts = []
    for (tz,), part in x.partition_by("tz", as_dict=True).items():
        if not tz:
            raise ValueError("Unknown origin time zone")
        local = C("FlightDate").str.to_datetime("%Y-%m-%d") + pl.duration(minutes=C("minute"))
        sched = local.dt.replace_time_zone(
            tz, ambiguous="null", non_existent="null"
        ).dt.convert_time_zone("UTC")
        part = part.with_columns(pl.when(C("minute") < 1440).then(sched).alias("scheduled_utc"))
        expected = (C("scheduled_utc") + pl.duration(minutes=C("delay"))).dt.convert_time_zone(tz)
        actual = expected.dt.hour().cast(pl.Int32) * 60 + expected.dt.minute()
        parts.append(
            part.with_columns(
                (actual == minutes("DepTime") % 1440).alias("consistent"),
                (expected.dt.date() != C("FlightDate").str.to_date()).alias("overnight"),
            )
        )
    return pl.concat(parts)


def flight_month(month, mapping):
    x = read_bts(month, PILOT + ["OriginState", "DestState", "Distance"])
    if x["FlightDate"].str.slice(0, 7).unique().to_list() != [month]:
        raise ValueError(month)
    links = pl.DataFrame(
        [
            dict(
                OriginAirportID=r["airport_id"],
                Origin=r["iata"],
                tz=r["tz"],
                station=r["station"] if r["status"] == "matched" else None,
            )
            for r in mapping
            if r["year"] == month[:4]
        ]
    )
    x = x.join(links, on=["OriginAirportID", "Origin"], how="left", validate="m:1")
    x = x.with_columns(
        in_scope().alias("scope"),
        C("DepDelay").cast(pl.Float64).alias("d"),
        C("DepDel15").cast(pl.Float64).alias("y"),
        minutes("CRSDepTime").alias("minute"),
        (C("Cancelled").cast(pl.Float64) == 1).alias("cancel"),
        x.select(KEY).is_duplicated().alias("collision"),
    )
    if x.filter((C("d") % 1) != 0).height:
        raise ValueError("Fractional departure minutes")
    valid = C("d").is_not_null() & (C("y") == (C("d") >= 15).cast(pl.Float64)).fill_null(False)
    x = x.with_columns(
        C("d").cast(pl.Int32).alias("delay"),
        ((C("minute") + C("d") - minutes("DepTime")) % 1440 != 0).alias("local_mismatch"),
    )
    x = clocks(x)
    bad = x.filter(~C("cancel") & valid & C("local_mismatch"))
    issues = bad.select(*KEY, "DepTime", "delay", "tz", "scope", "consistent").to_dicts()
    log = dict(month=month, raw=x.height)

    def remove(name, condition):
        nonlocal x
        keep = x.filter(~condition.fill_null(True))
        log[name] = x.height - keep.height
        x = keep

    remove("outside", ~C("scope"))
    remove("cancelled", C("cancel"))
    remove("label", ~valid)
    log["labelled"] = x.height
    remove("missing_key", pl.any_horizontal(pl.col(KEY).is_null()))
    remove("conflict", C("collision"))
    remove("schedule_2400", C("minute") == 1440)
    remove("invalid_dst", C("scheduled_utc").is_null())
    remove("clock", ~C("consistent"))
    x = x.with_columns(
        C("OriginAirportID").cast(pl.Int32).alias("origin"),
        C("DestAirportID").cast(pl.Int32).alias("dest"),
        C("FlightDate").str.to_date().alias("service_date"),
    )
    log["by_h1"] = x.filter(C("delay") <= -60).height
    log["cohort"] = x.height - log["by_h1"]
    log["overnight"] = x.filter(C("overnight") & (C("delay") > -60)).height
    log["diverted"] = x.filter((C("Diverted").cast(pl.Float64) == 1) & (C("delay") > -60)).height
    x = x.select(
        "service_date",
        "origin",
        "dest",
        "scheduled_utc",
        "station",
        C("minute").cast(pl.Int16),
        C(KEY[1]).cast(pl.Int32).alias("carrier"),
        C(KEY[2]).cast(pl.Int32).alias("flight_no"),
        C("Distance").cast(pl.Float32).alias("distance_mi"),
        C("y").cast(pl.UInt8),
        pl.when(C("delay") <= -60).then(C("delay")).alias("early_delay"),
    )
    if x.select(ID).is_duplicated().any() or x.filter(C("distance_mi") <= 0).height:
        raise ValueError(f"{month}: normalized key or distance error")
    x.sort("scheduled_utc", "origin", "dest", "carrier", "flight_no").write_parquet(
        WORK / "cohort" / f"{month}.parquet"
    )
    return log, issues


def weather_file(path):
    info = json.loads((OBS / (path.stem + ".json")).read_text())
    if info["sha256"] != checksum(path) or info["duplicate_extra"]:
        raise ValueError(f"Unexpected station file or conflicting timestamps: {path}")
    x = (
        pl.scan_parquet(path)
        .select(
            C("DATE").str.to_datetime("%Y-%m-%dT%H:%M:%S", time_zone="UTC").alias("obs"),
            *[
                accepted(k, limits, info["allowed"]).cast(pl.Float32)
                for k, limits in zip(CORE, RANGES)
            ],
        )
        .filter(pl.any_horizontal(pl.col(CORE).is_not_null()))
        .collect()
    )
    if x.height != info["usable"]:
        raise ValueError(f"QC reconciliation failed: {path}")
    if info["year"] not in YEARS:
        boundary = "2017-12-31" if info["year"] == 2017 else "2026-01-01"
        x = x.filter(C("obs").dt.date() == datetime.fromisoformat(boundary).date())
    return x.with_columns(pl.lit(info["station"]).alias("station"))


def run():
    for d in ("cohort", "weather"):
        (WORK / d).mkdir(parents=True, exist_ok=True)
    with MAPPING.open() as f:
        mapping = list(csv.DictReader(f))
    sources = verify_sources()
    held = lock_airports(mapping)
    lock_protocol(held, sources)
    print("Locked", len(held), "origins", flush=True)
    flow, issues = [], []
    with ThreadPoolExecutor(3) as pool:
        for log, bad in pool.map(lambda m: flight_month(m, mapping), MONTHS):
            flow.append(log)
            issues.extend(bad)
            if len(flow) % 12 == 0:
                print("BTS", log["month"], flush=True)
        if len(issues) != 188 or sum(r["labelled"] for r in flow) != 51265647:
            raise ValueError("Mismatch with acquisition totals")
        write_csv(WORK / "flow.csv", flow)
        write_csv(WORK / "clocks.csv", issues)
        for year in range(2017, 2027):
            frames = pool.map(weather_file, sorted((RAW / "ghcnh" / str(year)).glob("*.parquet")))
            obs = pl.concat(list(frames)).sort("obs")
            obs.write_parquet(WORK / "weather" / f"{year}.parquet")
            print("GHCNh", year, obs.height, flush=True)


if __name__ == "__main__":
    run()
