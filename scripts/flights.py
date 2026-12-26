"""Profile each BTS month and retain only the prespecified pilot dates for joins."""

import calendar
import json
import os
import zipfile
from datetime import date

os.environ.setdefault("POLARS_MAX_THREADS", "6")
import polars as pl
from acquire import ROOT, RAW, YEARS, checksum, load_manifest

CACHE = ROOT / "data" / "audit"
STATES = "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split()
KEY = [
    "FlightDate",
    "DOT_ID_Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "OriginAirportID",
    "DestAirportID",
    "CRSDepTime",
]
PILOT = KEY + ["Origin", "Dest", "DepTime", "DepDelay", "DepDel15", "Cancelled", "Diverted"]
COL = pl.col


def pilot_dates(year, month):
    days = [1]
    if month in (3, 11):
        first = date(year, month, 1)
        days.append(1 + (6 - first.weekday()) % 7 + (7 if month == 3 else 0))
    if month == 2 and calendar.isleap(year):
        days.append(29)
    if month == 12 and year == 2025:
        days.append(31)
    return [date(year, month, d).isoformat() for d in days]


def profile(frame):
    y = COL("DepDelay").cast(pl.Float64)
    indicator = COL("DepDel15").cast(pl.Float64)
    cancel = COL("Cancelled").cast(pl.Float64) == 1
    divert = COL("Diverted").cast(pl.Float64) == 1
    complete = y.is_not_null() & indicator.is_in([0, 1]).fill_null(False)
    consistent = (y >= 15).cast(pl.Float64) == indicator
    valid = complete & consistent & ~cancel
    dep = COL("DepTime").cast(pl.Int32)
    sched = COL("CRSDepTime").cast(pl.Int32)

    def bad(t):
        return (t != 2400) & ((t < 0) | (t > 2359) | (t % 100 >= 60))

    def minutes(t):
        return (t // 100) * 60 + t % 100

    flags = {
        "cancelled": cancel,
        "diverted": divert,
        "cancelled_and_diverted": cancel & divert,
        "label_missing_or_invalid": ~complete,
        "label_disagree": complete & ~consistent,
        "valid_label_operated": valid,
        "delay_ge15": valid & (y >= 15),
        "delay_eq15": valid & (y == 15),
        "delay_lt15": valid & (y < 15),
        "departed_by_H1": valid & (y <= -60),
        "crs_2400": sched == 2400,
        "actual_2400": dep == 2400,
        "bad_clock": bad(sched) | bad(dep),
        "operated_clock_missing": ~cancel & dep.is_null(),
        "local_clock_mismatch": valid & ((minutes(sched) + y - minutes(dep)) % 1440 != 0),
        "key_missing": pl.any_horizontal(pl.col(KEY).is_null()),
    }
    stats = frame.select([expr.sum().alias(name) for name, expr in flags.items()]).row(
        0, named=True
    )
    return dict(
        rows=frame.height,
        **stats,
        airport_ids=sorted(set(frame["OriginAirportID"]) | set(frame["DestAirportID"])),
        carriers=sorted(frame["DOT_ID_Reporting_Airline"].unique().to_list()),
        routes=frame.select("OriginAirportID", "DestAirportID").unique().rows(),
    )


def analyze(path, digest):
    period = path.stem
    year, month = map(int, period.split("-"))
    with zipfile.ZipFile(path) as z:
        (name,) = [n for n in z.namelist() if n.lower().endswith(".csv")]
        x = pl.read_csv(z.read(name), infer_schema=False, null_values="", encoding="utf8")
    if "" in x.columns:
        if x[""].null_count() != x.height:
            raise ValueError(f"{path}: unexpected nonempty trailing column")
        x = x.drop("")
    days = sorted(x["FlightDate"].unique())
    expected = [f"{period}-{i:02}" for i in range(1, calendar.monthrange(year, month)[1] + 1)]
    if (
        days != expected
        or set(x["Month"].unique()) != {str(month)}
        or set(x["Year"].unique()) != {str(year)}
    ):
        raise ValueError(f"{period}: date coverage mismatch")
    for k in ["Diverted", "Cancelled"]:
        if not set(x[k].cast(pl.Float64).unique()) <= {0.0, 1.0}:
            raise ValueError(f"{period}: invalid {k}")
    duplicated = x.select(KEY).is_duplicated()
    collisions = x.filter(duplicated)
    exact = collisions.unique()
    groups = exact.select(KEY).unique().height
    scope = COL("OriginState").is_in(STATES) & COL("DestState").is_in(STATES)
    sub = x.filter(scope)
    airports = []
    for side in ["Origin", "Dest"]:
        fields = [side + "AirportID", side, side + "State", side + "CityName"]
        airports.extend([side, *r] for r in x.group_by(fields).len().rows())
    summary = dict(
        period=period,
        sha256=digest,
        days=len(days),
        missing=x.null_count().row(0, named=True),
        raw=profile(x),
        scope=profile(sub),
        airports=airports,
        exact_extra=collisions.height - exact.height,
        key_extra=collisions.height - groups,
        conflicting_extra=exact.height - groups,
        collision_rows=collisions.height,
    )
    dates = pilot_dates(year, month)
    sample = x.filter(scope & COL("FlightDate").is_in(dates) & ~duplicated).select(PILOT)
    sample.write_parquet(CACHE / f"{period}.parquet")
    (CACHE / f"{period}.json").write_text(json.dumps(summary))
    return summary


def summaries():
    return [json.loads(p.read_text()) for p in sorted(CACHE.glob("????-??.json"))]


def run(refresh=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = {
        **load_manifest(),
        **load_manifest(ROOT / "data/base.csv"),
        **load_manifest(ROOT / "data/flights.csv"),
    }
    for path in sorted((RAW / "bts").glob("*.zip")):
        digest = checksum(path)
        record = rows.get(path.relative_to(ROOT).as_posix())
        if record and record["sha256"] != digest:
            raise ValueError(f"{path}: manifest mismatch")
        target = CACHE / f"{path.stem}.json"
        if (
            not refresh
            and target.exists()
            and target.with_suffix(".parquet").exists()
            and json.loads(target.read_text())["sha256"] == digest
        ):
            continue
        s = analyze(path, digest)
        print(path.stem, s["raw"]["rows"], s["key_extra"], flush=True)
    print(len(summaries()), "of", len(YEARS) * 12, "months profiled")


if __name__ == "__main__":
    run()
