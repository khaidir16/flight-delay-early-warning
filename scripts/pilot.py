"""Clock reconciliation and backward joins on fixed pilot dates, without fitting a model."""

import csv
from datetime import timedelta

import polars as pl

from acquire import YEARS, write_csv
from flights import CACHE, KEY
from mapping import MAPPING
from weather import OBS, CORE

C = pl.col


def utc_schedule(df):
    pieces = []
    for (zone,), part in df.partition_by("tz", as_dict=True).items():
        if not zone:
            raise ValueError("Missing time zone for pilot flight")
        local = pl.concat_str(["FlightDate", C("CRSDepTime").str.pad_start(4, "0")], separator=" ")
        scheduled = (
            local.str.strptime(pl.Datetime, "%Y-%m-%d %H%M", strict=False)
            .dt.replace_time_zone(zone, ambiguous="null", non_existent="null")
            .dt.convert_time_zone("UTC")
        )
        part = part.with_columns(scheduled.alias("scheduled"))
        expected = (
            C("scheduled") + pl.duration(minutes=C("DepDelay").cast(pl.Int64))
        ).dt.convert_time_zone(zone)
        clock = C("DepTime").replace("2400", "0000").str.pad_start(4, "0")
        pieces.append(
            part.select(
                "station",
                *KEY,
                C("scheduled").dt.replace_time_zone(None),
                (expected.dt.strftime("%H%M") == clock).alias("consistent"),
            )
        )
    return pl.concat(pieces)


def asof(flights, observations, h, lag):
    df = flights.with_columns((C("scheduled") - timedelta(hours=h, minutes=lag)).alias("limit"))
    result = df.join_asof(
        observations,
        left_on="limit",
        right_on="utc",
        by="station",
        strategy="backward",
        tolerance=timedelta(minutes=120 - lag),
        check_sortedness=False,
    )
    age = (C("limit") - C("utc")).dt.total_minutes() + lag
    if result.height != flights.height:
        raise ValueError("Pilot flight count changed")
    return result.select(
        C("utc").count().alias("matched"),
        (age < lag).sum().alias("future"),
        (age > 120).sum().alias("stale"),
        age.min().alias("min_age"),
        age.median().alias("median_age"),
        age.max().alias("max_age"),
        *[C(k).sum().alias(k) for k in CORE],
        pl.all_horizontal(CORE).sum().alias("complete_six"),
        pl.all_horizontal([k for k in CORE if k != "wind_gust"])
        .sum()
        .alias("complete_except_gust"),
    ).row(0, named=True)


def run():
    with MAPPING.open() as f:
        mappings = list(csv.DictReader(f))
    results = []
    daily = []
    for year in YEARS:
        files = sorted(CACHE.glob(f"{year}-??.parquet"))
        if not files:
            continue
        links = pl.DataFrame(
            [
                {
                    "OriginAirportID": r["airport_id"],
                    "Origin": r["iata"],
                    "tz": r["tz"],
                    "station": r["station"] if r["status"] == "matched" else None,
                }
                for r in mappings
                if r["year"] == str(year)
            ]
        )
        x = pl.read_parquet(files).with_columns(
            pl.col("Cancelled", "DepDelay", "DepDel15").cast(pl.Float64)
        )
        x = x.filter(
            (C("Cancelled") == 0)
            & pl.all_horizontal(pl.col(KEY).is_not_null())
            & (C("DepDelay") > -60)
            & C("DepTime").is_not_null()
            & ((C("DepDelay") >= 15).cast(pl.Float64) == C("DepDel15"))
        )
        x = x.join(links, on=["OriginAirportID", "Origin"], how="left", validate="m:1")
        times = utc_schedule(x)
        bad = times["scheduled"].null_count()
        valid = times.filter(C("consistent") & C("scheduled").is_not_null()).sort("scheduled")
        stations = valid["station"].drop_nulls().unique().to_list()
        frames = []
        for sy in [year - 1, year, year + 1]:
            paths = [OBS / f"GHCNh_{s}_{sy}.parquet" for s in stations]
            paths = [p for p in paths if p.exists()]
            if not paths:
                continue
            subset = pl.scan_parquet(paths, include_file_paths="file")
            if sy != year:
                subset = subset.filter(
                    C("utc").dt.strftime("%m%d") == ("1231" if sy < year else "0101")
                )
            frames.append(
                subset.with_columns(C("file").str.extract(r"GHCNh_([^_]+)_").alias("station"))
                .drop("file")
                .collect()
            )
        obs = pl.concat(frames).sort("utc")
        if obs.select("station", "utc").is_duplicated().any():
            raise ValueError("Weather timestamp collision in pilot")
        for h in [6, 3, 1]:
            for lag in [15, 30, 60]:
                stats = asof(valid, obs, h, lag)
                if stats["future"] or stats["stale"]:
                    raise ValueError(f"Temporal violation {year} {h} {lag}")
                if lag == 30:
                    for (day,), group in valid.partition_by("FlightDate", as_dict=True).items():
                        lo = group["scheduled"].min() - timedelta(hours=h + 2)
                        hi = group["scheduled"].max() - timedelta(hours=h, minutes=lag)
                        window = obs.filter(C("utc").is_between(lo, hi))
                        match = asof(group, window, h, lag)["matched"]
                        daily.append(
                            dict(
                                date=day,
                                hours=h,
                                eligible=group.height,
                                matched=match,
                                match_rate=match / group.height,
                            )
                        )
                results.append(
                    dict(
                        year=year,
                        hours=h,
                        lag=lag,
                        dates=x["FlightDate"].n_unique(),
                        pre_clock=x.height,
                        ambiguous_or_invalid=bad,
                        mismatched=times.height - bad - valid.height,
                        eligible=valid.height,
                        unmapped=valid["station"].null_count(),
                        **stats,
                    )
                )
        print(
            year, valid.height, [r["matched"] for r in results[-9:] if r["lag"] == 30], flush=True
        )
    write_csv(CACHE / "pilot.csv", results)
    write_csv(CACHE / "pilot_daily.csv", daily)


if __name__ == "__main__":
    run()
