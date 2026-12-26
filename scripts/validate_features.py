"""Audit persisted partitions independently of the Polars as-of join."""

import csv
import gzip
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta

from features import (
    audit_partition,
    calendar,
    lock,
    project,
    require,
    seen_origins,
    training_view,
    verify_times,
    window,
)
from prepare import (
    C,
    CONFIG,
    CORE,
    DEV,
    F,
    HOURS,
    ID,
    LAGS,
    MAPPING,
    MONTHS,
    OUTPUT,
    RAW,
    ROOT,
    SPLITS,
    TEST,
    WORK,
    YEARS,
    checksum,
    np,
    phase,
    pl,
    write_csv,
)


def supplement():
    sites = (
        pl.read_csv(MAPPING, infer_schema=False)
        .filter(C("station").is_not_null())
        .select("icao", "station")
        .unique()
    )
    iem = (
        pl.read_csv(RAW / "iem" / "*.csv", infer_schema=False, null_values="M")
        .select(
            C("metar").str.slice(0, 4).alias("icao"),
            C("valid").str.to_datetime("%Y-%m-%d %H:%M", time_zone="UTC").alias("obs"),
            ((C("tmpf").cast(pl.Float64) - 32) * 5 / 9).alias("temperature"),
            ((C("dwpf").cast(pl.Float64) - 32) * 5 / 9).alias("dew_point_temperature"),
            (C("sknt").cast(pl.Float64) * 0.514444).alias("wind_speed"),
            (C("gust").cast(pl.Float64) * 0.514444).alias("wind_gust"),
            (C("vsby").cast(pl.Float64) * 1.609344).alias("visibility"),
        )
        .join(sites, on="icao", how="left", validate="m:1")
    )
    require(not iem["station"].null_count(), "IEM identity unresolved")
    rows = []
    for path in sorted((RAW / "isd").glob("*.gz")):
        with gzip.open(path, "rt", encoding="ascii") as f:
            for r in f:
                if r[41:46] not in ("FM-15", "FM-16"):
                    continue
                temp = int(r[87:92])
                rows.append(
                    dict(
                        station="USW000" + r[10:15],
                        obs=datetime.strptime(r[15:27], "%Y%m%d%H%M").replace(tzinfo=timezone.utc),
                        temperature=temp / 10 if temp != 9999 and r[92] in "01459" else None,
                    )
                )
    comparisons = []
    for source, other, fields in [
        ("IEM", iem, CORE[:5]),
        ("ISD", pl.DataFrame(rows), ["temperature"]),
    ]:
        keys = ["station", "obs"]
        duplicate = other.select(keys).is_duplicated()
        unique = other.filter(~duplicate)
        weather = (
            pl.scan_parquet(WORK / "weather" / "*.parquet")
            .filter(
                C("station").is_in(unique["station"].unique().to_list())
                & C("obs").dt.date().is_in(unique["obs"].dt.date().unique().to_list())
            )
            .select(*keys, *fields)
            .collect()
        )
        joined = unique.join(weather, on=keys, how="inner", validate="1:1", suffix="_qc")
        for k in fields:
            delta = (joined[k] - joined[k + "_qc"]).abs().drop_nulls()
            comparisons.append(
                dict(
                    source=source,
                    field=k,
                    rows=other.height,
                    duplicate_rows=duplicate.sum(),
                    same_station_time=joined.height,
                    paired=len(delta),
                    median_abs_diff=delta.median(),
                    p95_abs_diff=delta.quantile(0.95),
                    integrated=False,
                )
            )
    write_csv(WORK / "comparison.csv", comparisons)


def check_latest(x, obs, site_codes):
    # Integer minutes since epoch occupy less than 2**26 for all study dates.
    width = 2**26

    def keys(df, time):
        site = df["station"].replace_strict(site_codes, default=0, return_dtype=pl.Int64).to_numpy()
        return site * width + df[time].dt.epoch("s").to_numpy() // 60

    codes = keys(obs, "obs")
    order = codes.argsort()
    sorted_obs = codes[order]
    require((np.diff(sorted_obs) > 0).all(), "Duplicate station timestamp")
    for lag in LAGS:
        view = x if lag == 30 else project(x, lag)
        verify_times(view, lag)
        cutoff = keys(x, "cutoff_utc")
        idx = np.searchsorted(sorted_obs, cutoff - lag, side="right") - 1
        matched = (idx >= 0) & (sorted_obs[idx] >= cutoff - 120)
        actual = view["obs_utc"].is_not_null().to_numpy()
        require(np.array_equal(matched, actual), "Weather coverage differs from independent lookup")
        supplied = view["obs_utc"].dt.epoch("s").to_numpy()[actual] // 60
        require(
            np.array_equal(sorted_obs[idx[matched]] % width, supplied),
            "Wrong station or report time",
        )
        expected = obs.select(pl.col(CORE).gather(pl.Series(order[idx[matched]])))
        require(
            expected.equals(view.select(CORE).filter(pl.Series(actual))), "Weather values changed"
        )


def validate_month(month, entries, held, seen, year_obs, site_codes):
    base = pl.read_parquet(WORK / "cohort" / f"{month}.parquet")
    require(not base.select(ID).is_duplicated().any(), "Nonunique source identities")
    common = calendar(base.filter(C("early_delay").is_null()))
    obs = year_obs.filter(
        C("obs").is_between(
            base["scheduled_utc"].min() - timedelta(hours=8), base["scheduled_utc"].max()
        )
    )
    stage = phase(month)

    def expected(frame):
        if stage == "test":
            return {
                "test_unseen": frame.filter(C("origin").is_in(held)),
                "test_seen": frame.filter(C("origin").is_in(seen) & C("dest").is_in(seen)),
                "test_other": frame.filter(
                    ~C("origin").is_in(held) & (~C("origin").is_in(seen) | ~C("dest").is_in(seen))
                ),
            }
        if stage == "embargo":
            return {}
        return {stage: frame.filter(~C("origin").is_in(held) & ~C("dest").is_in(held))}

    groups = expected(common)
    verified = []
    for h in HOURS:
        target = groups.copy()
        if stage == "test":
            for s, part in expected(base.filter(C("early_delay") > -60 * h)).items():
                if part.height:
                    target["own_" + s] = part
        target = {k: v for k, v in target.items() if v.height}
        actual = {r["split"]: r for r in entries if int(r["hours"]) == h}
        require(target.keys() == actual.keys(), f"Partition membership {month} H-{h}")
        for split, part in target.items():
            rec = actual[split]
            path = ROOT / rec["path"]
            require(
                checksum(path) == rec["sha256"] and path.stat().st_size == int(rec["bytes"]),
                "File damage",
            )
            x = pl.read_parquet(path)
            common_cols = [*ID, "y", "scheduled_utc", "station", "distance_mi"]
            require(
                x.select(common_cols).equals(part.select(common_cols))
                and x.height == int(rec["n"]),
                f"Unpaired keys or labels: {path}",
            )
            require(
                not set(["early_delay", "DepTime", "DepDelay", "Cancelled", "Diverted"])
                & set(x.columns),
                "Outcome field leaked",
            )
            require(not sum(x.select(F).null_count().row(0)), "Unexpected missing schedule field")
            if split in DEV + TEST:
                require(
                    x.select(F).equals(part.select(F)), "Schedule features differ across horizons"
                )
                audit_partition(x, split, month, held, seen, h)
                check_latest(x, obs, site_codes)
            else:
                verify_times(x, 30)
            verified.append(
                dict(
                    month=month,
                    split=split,
                    hours=h,
                    rows=x.height,
                    delays=x["y"].sum(),
                    matched=x["obs_utc"].count(),
                    max_age=x["age_min"].max(),
                    min_margin=(x["age_min"].min() - 30 if x["age_min"].count() else None),
                    passed=True,
                )
            )
    return verified


def run():
    (WORK / "verified.sha256").unlink(missing_ok=True)
    config = lock()
    held = config["holdout"]
    seen = seen_origins(held)
    with SPLITS.open() as f:
        rows = list(csv.DictReader(f))
    entries = defaultdict(list)
    for r in rows:
        entries[r["month"]].append(r)
    files = {str(p.relative_to(ROOT)) for p in OUTPUT.rglob("*.parquet")}
    require(
        files == {r["path"] for r in rows if r["primary"] == "1"}, "Unexpected primary file set"
    )
    require(len(rows) == len({r["path"] for r in rows}), "Duplicate paths")
    sites = (
        pl.read_csv(MAPPING, infer_schema=False)["station"].drop_nulls().unique().sort().to_list()
    )
    codes = {s: i + 1 for i, s in enumerate(sites)}
    results = []
    for y in YEARS:
        yr = window(y)
        with ThreadPoolExecutor(2) as pool:
            for checked in pool.map(
                lambda m: validate_month(m, entries[m], held, seen, yr, codes),
                [m for m in MONTHS if int(m[:4]) == y],
            ):
                results.extend(checked)
        print("Verified", y, len(results), flush=True)
    require(len(results) == len(rows), "Missing partitions")
    for v, fields in config["features"].items():
        for lag in LAGS:
            schema = training_view("refit", variant=v, lag=lag).collect_schema()
            require(schema.names() == fields + ["y"], "Projection drift")
    supplement()
    write_csv(WORK / "verification.csv", results)
    (WORK / "verified.sha256").write_text(checksum(SPLITS) + "\n" + checksum(CONFIG) + "\n")


if __name__ == "__main__":
    run()
