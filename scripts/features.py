"""Build matched horizon partitions and verify the stored values against the QC archive."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from prepare import (
    C,
    CONFIG,
    CORE,
    DEV,
    F,
    HOLD,
    HOURS,
    ID,
    LAGS,
    MASKS,
    MONTHS,
    OUTPUT,
    REFIT,
    ROOT,
    SPLITS,
    TEST,
    W,
    WORK,
    YEARS,
    checksum,
    np,
    phase,
    pl,
    write_csv,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lock():
    config = json.loads(CONFIG.read_text())
    for name, digest in config["inputs"].items():
        path = ROOT / name if name != "weather.py" else ROOT / "scripts" / name
        require(checksum(path) == digest, f"Changed input: {name}")
    return config


def split_expr(stage, held, seen):
    u = C("origin").is_in(held)
    d = C("dest").is_in(held)
    if stage == "test":
        return (
            pl.when(u)
            .then(pl.lit("test_unseen"))
            .when(C("origin").is_in(seen) & C("dest").is_in(seen))
            .then(pl.lit("test_seen"))
            .otherwise(pl.lit("test_other"))
        )
    if stage == "embargo":
        return pl.lit("embargo")
    return pl.when(u | d).then(pl.lit("held_out")).otherwise(pl.lit(stage))


def seen_origins(held):
    fit = [WORK / "cohort" / f"{m}.parquet" for m in MONTHS if phase(m) in REFIT]
    x = pl.scan_parquet(fit).filter(
        C("early_delay").is_null() & ~C("origin").is_in(held) & ~C("dest").is_in(held)
    )
    return sorted(x.select("origin").unique().collect()["origin"].to_list())


def calendar(x):
    expressions = []
    for name, value, period in [
        ("minute", C("minute"), 1440),
        ("weekday", C("service_date").dt.weekday() - 1, 7),
        ("month", C("service_date").dt.month() - 1, 12),
    ]:
        angle = value * (2 * np.pi / period)
        expressions.extend(
            [
                angle.sin().cast(pl.Float32).alias(name + "_sin"),
                angle.cos().cast(pl.Float32).alias(name + "_cos"),
            ]
        )
    return x.with_columns(expressions)


def window(year):
    paths = [WORK / "weather" / f"{j}.parquet" for j in [year - 1, year, year + 1]]
    return (
        pl.scan_parquet(paths)
        .filter(
            C("obs").is_between(
                pl.datetime(year - 1, 12, 31, time_zone="UTC"),
                pl.datetime(year + 1, 1, 2, time_zone="UTC"),
            )
        )
        .collect()
        .sort("obs")
    )


def select_reports(base, obs, lag):
    # Both inputs are ordered in UTC. A lag shifts the upper bound, not the age limit.
    query = base.select("station", (C("cutoff_utc") - timedelta(minutes=lag)).alias("limit"))
    out = query.join_asof(
        obs,
        left_on="limit",
        right_on="obs",
        by="station",
        strategy="backward",
        check_sortedness=False,
    )
    require(
        not out.select((C("next_obs") <= C("limit")).any()).item(), "Not the latest eligible report"
    )
    age = (C("limit") - C("obs")).dt.total_minutes() + lag
    good = age <= 120
    return out.select(
        pl.when(good).then(C("obs")).alias("obs_utc"),
        pl.when(good).then(C("obs") + timedelta(minutes=lag)).alias("available_utc"),
        pl.when(good).then(age).cast(pl.Int16).alias("age_min"),
        *[pl.when(good).then(C(k)).alias(k) for k in CORE],
    )


def verify_times(x, lag):
    age = (C("cutoff_utc") - C("obs_utc")).dt.total_minutes()
    missing = C("obs_utc").is_null()
    invalid = pl.any_horizontal(
        C("cutoff_utc").is_null(),
        missing != C("available_utc").is_null(),
        missing != C("age_min").is_null(),
        missing != pl.all_horizontal(pl.col(CORE).is_null()),
        C("available_utc") != C("obs_utc") + timedelta(minutes=lag),
        C("available_utc") > C("cutoff_utc"),
        age > 120,
        age != C("age_min"),
        *[C(mask) != C(k).is_null() for mask, k in zip(MASKS, [*CORE, "age_min"])],
    )
    require(not x.select(invalid.any()).item(), "Weather cutoff, age or missingness failure")


def mask(values):
    return values.with_columns([C(k).is_null().alias(k + "_missing") for k in [*CORE, "age_min"]])


def project(x, lag):
    suffix = "" if lag == 30 else f"_{lag}"
    return mask(
        x.select(
            "cutoff_utc",
            *[C(k + suffix).alias(k) for k in ["obs_utc", "available_utc", "age_min", *CORE]],
        )
    )


def counts(x):
    return dict(n=x.height, delays=x["y"].sum(), origins=x["origin"].n_unique())


def audit_partition(x, split, period, held, seen, h):
    require(
        x["service_date"].min().strftime("%Y-%m") == period
        and x["service_date"].max().strftime("%Y-%m") == period,
        "Wrong service period",
    )
    require(not x.select(ID).is_duplicated().any(), "Duplicate normalized key")
    require(
        x.select((C("scheduled_utc") - timedelta(hours=h) == C("cutoff_utc")).all()).item(),
        "Wrong cutoff",
    )
    require(x["y"].is_in([0, 1]).all() and not x["y"].null_count(), "Invalid label")
    u, d = x["origin"].is_in(held), x["dest"].is_in(held)
    if split in DEV:
        require(
            phase(period) == split and not (u | d).any(),
            "Holdout endpoint or invalid development period",
        )
    elif split in TEST:
        require(phase(period) == "test", "Test partition outside 2025")
        if split == "test_unseen":
            require(u.all(), "Non-holdout in U")
        else:
            require(
                (x["origin"].is_in(seen) & x["dest"].is_in(seen)).all(), "Unfitted endpoint in K"
            )
    else:
        raise ValueError(f"Unexpected training partition: {split}")


def weather_stats(x, h, lag, period, split):
    row = project(x, lag)
    verify_times(row, lag)
    ok = row["obs_utc"].is_not_null()
    complete = row.select(pl.all_horizontal(pl.col(CORE).is_not_null())).to_series()
    y = x["y"]
    return dict(
        month=period,
        split=split,
        hours=h,
        lag=lag,
        n=x.height,
        matched=ok.sum(),
        complete=complete.sum(),
        delays=y.sum(),
        delays_matched=y.filter(ok).sum(),
        delays_complete=y.filter(complete).sum(),
        **{k: row[k].null_count() for k in CORE},
        min_age=row["age_min"].min(),
        max_age=row["age_min"].max(),
    )


def write_part(x, period, h, split, primary):
    root = OUTPUT if primary else WORK / "auxiliary"
    path = root / f"split={split}" / f"h={h}" / f"{period}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    x.write_parquet(tmp, compression="zstd", compression_level=2)
    stored = pl.read_parquet(tmp)
    require(stored.equals(x), "Parquet round-trip changed rows")
    tmp.replace(path)
    return dict(
        month=period,
        split=split,
        hours=h,
        primary=int(primary),
        **counts(x),
        bytes=path.stat().st_size,
        path=path.relative_to(ROOT).as_posix(),
        sha256=checksum(path),
    )


def build_month(period, year_obs, held, seen):
    stage = phase(period)
    full = pl.read_parquet(WORK / "cohort" / f"{period}.parquet")
    common = full.filter(C("early_delay").is_null()).drop("early_delay")
    require(
        common["scheduled_utc"].is_sorted() and not common.select(ID).is_duplicated().any(),
        f"Invalid chronological order or duplicated identity {period}",
    )
    x = calendar(common).with_columns(
        split_expr(stage, held, seen).alias("split"),
        (C("origin").is_in(seen) & C("dest").is_in(seen)).alias("k_endpoints"),
    )
    groups = x.group_by("split").agg(
        pl.len().alias("n"),
        C("y").sum().alias("delays"),
        C("origin").is_in(held).sum().alias("held_origin"),
        C("dest").is_in(held).sum().alias("held_dest"),
        (C("origin").is_in(held) & C("dest").is_in(held)).sum().alias("held_both"),
        C("k_endpoints").sum().alias("k_endpoints"),
    )
    splits = [dict(month=period, **r) for r in groups.sort("split").to_dicts()]
    obs = year_obs.filter(
        C("obs").is_between(
            full["scheduled_utc"].min() - timedelta(hours=8), full["scheduled_utc"].max()
        )
    )
    require(
        obs["obs"].is_sorted() and not obs.select("station", "obs").is_duplicated().any(),
        "Nonunique station clock",
    )
    # The next accepted observation provides an independent maximality check after the as-of join.
    obs = obs.with_columns(C("obs").shift(-1).over("station").alias("next_obs"))
    audit, files, airport = [], [], []
    matched = []
    for h in HOURS:
        base = x.with_columns((C("scheduled_utc") - timedelta(hours=h)).alias("cutoff_utc"))
        values = []
        for lag in LAGS:
            v = select_reports(base, obs, lag)
            if lag == 30:
                values.append(mask(v))
            else:
                values.append(v.rename({k: f"{k}_{lag}" for k in v.columns}))
        out = base.hstack(pl.concat(values, how="horizontal"))
        matched.append(out["obs_utc"].is_not_null())
        for (split,), part in out.partition_by("split", as_dict=True).items():
            part = part.drop("split")
            for lag in LAGS:
                audit.append(weather_stats(part, h, lag, period, split))
            primary = split in DEV + TEST
            if primary:
                audit_partition(part, split, period, held, seen, h)
            if primary or split == "test_other":
                files.append(write_part(part, period, h, split, primary))
            by_origin = part.group_by("origin").agg(
                pl.len().alias("n"),
                C("y").sum().alias("delays"),
                C("obs_utc").count().alias("matched"),
            )
            airport.extend(
                dict(month=period, split=split, hours=h, **r) for r in by_origin.to_dicts()
            )
        if stage == "test":
            extra = full.filter(C("early_delay") > -60 * h).drop("early_delay")
            if extra.height:
                extra = calendar(extra).with_columns(
                    split_expr(stage, held, seen).alias("split"),
                    (C("scheduled_utc") - timedelta(hours=h)).alias("cutoff_utc"),
                )
                extra = extra.hstack(mask(select_reports(extra, obs, 30)))
                verify_times(extra, 30)
                for (group,), part in extra.partition_by("split", as_dict=True).items():
                    files.append(write_part(part.drop("split"), period, h, "own_" + group, False))
    all_ok = matched[0] & matched[1] & matched[2]
    for r in splits:
        use = all_ok & (x["split"] == r["split"])
        r.update(all_leads=use.sum(), all_leads_delays=x["y"].filter(use).sum())
    return files, splits, audit, airport


def run():
    config = lock()
    held = config["holdout"]
    seen = seen_origins(held)
    require(not set(held) & set(seen), "U overlaps final fit")
    (WORK / "refit_origins.json").write_text(json.dumps(seen))
    rows, groups, audit, airports = [], [], [], []
    for year in YEARS:
        obs = window(year)
        with ThreadPoolExecutor(2) as pool:
            for result in pool.map(
                lambda p: build_month(p, obs, held, seen), [m for m in MONTHS if int(m[:4]) == year]
            ):
                for target, part in zip([rows, groups, audit, airports], result):
                    target.extend(part)
        print("Processed", year, "files", len(rows), flush=True)
    for name, records in [("groups", groups), ("availability", audit), ("origins", airports)]:
        write_csv(WORK / f"{name}.csv", records)
    write_csv(SPLITS, rows)


def training_view(split, h=6, variant="B", lag=30):
    """Return a lazy projection. Never pass the full Parquet schema to a learner."""
    config = lock()
    if split not in DEV + TEST + ["refit"] or h not in HOURS or lag not in LAGS:
        raise ValueError("Unsupported experiment view")
    features = config["features"][variant]
    require(
        features == {"A": F, "B": F + W, "coverage_only": F + ["age_min"] + MASKS}[variant],
        "Unexpected feature list",
    )
    stages = REFIT if split == "refit" else [split]
    with SPLITS.open() as f:
        records = [r for r in csv.DictReader(f) if r["split"] in stages and int(r["hours"]) == h]
    expected = {m for m in MONTHS if phase(m) in (["test"] if split in TEST else stages)}
    require(
        len(records) == len(expected) and {r["month"] for r in records} == expected,
        "Unexpected service months in split",
    )
    paths = []
    for r in records:
        stage = split if split in TEST else phase(r["month"])
        path = OUTPUT / f"split={stage}" / f"h={h}" / (r["month"] + ".parquet")
        require(ROOT / r["path"] == path and r["primary"] == "1", "Unexpected partition path")
        paths.append(path)
    x = pl.scan_parquet(paths, hive_partitioning=False)
    if lag != 30 and variant != "A":
        x = mask(x.with_columns([C(f"{k}_{lag}").alias(k) for k in [*CORE, "age_min"]]))
    return x.select(*features, "y")


def fitting_view(stage, h=6, variant="B", lag=30):
    """Only this projection may supply rows for learning preprocessing or model parameters."""
    if stage not in ("train", "refit"):
        raise ValueError("Fitting is restricted to train or refit")
    signature = (WORK / "verified.sha256").read_text().splitlines()
    require(signature == [checksum(SPLITS), checksum(CONFIG)], "Revalidate the split or protocol")
    return training_view(stage, h, variant, lag)


if __name__ == "__main__":
    run()
