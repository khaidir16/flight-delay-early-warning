"""Reconcile raw files and audit tables before publishing the acceptance decision."""

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from importlib.metadata import version

import openpyxl
import polars as pl
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

from acquire import ROOT, RAW, META, YEARS, checksum, load_manifest, tasks
from flights import CACHE, summaries
from mapping import MAPPING
from weather import CORE, OBS, profiles

BOOK = ROOT / "DATASET_QUALITY_AUDIT.xlsx"


def combine(months, scope):
    result = Counter()
    distinct = defaultdict(set)
    for m in months:
        for k, v in m[scope].items():
            if isinstance(v, list):
                distinct[k].update(tuple(x) if isinstance(x, list) else x for x in v)
            else:
                result[k] += v
    result.update({k: len(v) for k, v in distinct.items()})
    return {
        **result,
        "delay_rate": result["delay_ge15"] / result["valid_label_operated"],
        "cancel_rate": result["cancelled"] / result["rows"],
        "divert_rate": result["diverted"] / result["rows"],
    }


def role(k):
    if k in ("DepDelay", "DepDel15"):
        return "Target / consistency only"
    if k in ("FlightDate", "CRSDepTime", "Distance", "DOT_ID_Reporting_Airline"):
        return "Schedule proxy / transformation"
    if k in ("Tail_Number", "Flight_Number_Reporting_Airline"):
        return "Linkage only; assignment history unknown"
    if k.startswith(("Origin", "Dest", "IATA", "Reporting", "CRS")) or k in (
        "Quarter",
        "Year",
        "Month",
        "DayofMonth",
        "DayOfWeek",
        "DepTimeBlk",
        "ArrTimeBlk",
        "DistanceGroup",
    ):
        return "Design or audit only"
    return "Excluded: actual, derived or post-cutoff"


def missing(rows, flight):
    by_year = {
        year: [r for r in rows if int(r["period"][:4] if flight else r["year"]) == year]
        for year in YEARS
    }
    result = []
    for k in dict.fromkeys(k for r in rows for k in r["missing"]):
        rec = {
            "field": k,
            "role": (
                role(k)
                if flight
                else ("Core, gated by time and QC" if k in CORE else "Audit / ancillary")
            ),
        }
        for year, items in by_year.items():
            rec[str(year)] = sum(
                r["missing"].get(k, r["raw"]["rows"] if flight else r["rows"]) for r in items
            )
        n = sum(rec[str(y)] for y in YEARS)
        total = sum(r["raw"]["rows"] if flight else r["rows"] for r in rows)
        rec.update(
            missing=n,
            present=total - n,
            missing_rate=n / total,
            absent_files=sum(k not in r["missing"] for r in rows),
        )
        result.append(rec)
    return result


def tab(book, name, records):
    sheet = book.create_sheet(name)
    keys = list(records[0])
    sheet.append(keys)
    for r in records:
        sheet.append([r.get(k) for k in keys])
    sheet.freeze_panes = "B2"
    sheet.sheet_view.showGridLines = False
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0
    sheet.print_title_rows = "1:1"
    table = Table(displayName="Audit" + str(len(book.worksheets)), ref=sheet.dimensions)
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    sheet.add_table(table)
    sheet.row_dimensions[1].height = 24
    for j, k in enumerate(keys, 1):
        sheet.column_dimensions[get_column_letter(j)].width = min(
            60, max(14, len(k) + 4, max(len(str(r.get(k, ""))) for r in records[:60]) + 2)
        )
        cell = sheet.cell(1, j)
        cell.font = Font(name="Calibri", color="FFFFFF", bold=True)
        cell.fill = PatternFill("solid", fgColor="15324C")
        if k.endswith("_rate"):
            for i in range(2, len(records) + 2):
                sheet.cell(i, j).number_format = "0.00%"


def mapping_summary(rows, months):
    active = Counter()
    for m in months:
        year, month = map(int, m["period"].split("-"))
        for side, aid, code, _, _, n in m["airports"]:
            if side == "Origin":
                active[aid, code, year, month] += n
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["airport_id"]].append(r)
    result = []
    for aid, history in sorted(grouped.items()):
        codes = sorted({r["iata"] for r in history})
        valid = set()
        slots = set()
        paired = set()
        for r in history:
            y = int(r["year"])
            if r["status"] == "matched":
                valid.add(r["station"])
            for m in range(1, 13):
                key = (aid, r["iata"], y, m)
                if active[key]:
                    slots.add(key)
                    if r["status"] == "matched" and int(r["monthly_qc"].split(";")[m - 1]) > 0:
                        paired.add(key)
        result.append(
            dict(
                airport_id=aid,
                iata="/".join(codes),
                in_scope=int(history[0]["in_scope"]),
                departures=sum(active[k] for k in slots),
                active_months=len(slots),
                matched_months=len(paired),
                uncovered_months=len(slots - paired),
                any_match=int(bool(paired)),
                full_match=int(bool(slots) and paired == slots),
                stations=";".join(sorted(valid)),
                tz=history[0]["tz"],
                review=";".join(
                    sorted(
                        {
                            r["status"]
                            for r in history
                            if int(r["departures"]) and r["status"] != "matched"
                        }
                    )
                ),
            )
        )
    return result


def daily_weather(year):
    calendar = pl.DataFrame(
        {"date": pl.date_range(date(year, 1, 1), date(year, 12, 31), eager=True)}
    )
    raw = pl.scan_parquet(RAW / "ghcnh" / str(year) / "*.parquet")
    source999 = (pl.col("temperature_Source_Code") == "999") & pl.col("temperature").is_not_null()
    counts = (
        raw.group_by(pl.col("DATE").str.slice(0, 10).str.to_date().alias("date"))
        .agg(
            pl.len().alias("rows"),
            pl.col("STATION").n_unique().alias("stations"),
            source999.sum().alias("temp_999"),
            (source999 & (pl.col("temperature_Quality_Code").fill_null("") == ""))
            .sum()
            .alias("temp_999_no_qc"),
        )
        .collect(engine="streaming")
    )
    usable = (
        pl.scan_parquet(OBS / f"GHCNh_*_{year}.parquet")
        .group_by(pl.col("utc").dt.date().alias("date"))
        .agg(pl.len().alias("usable"))
        .collect(engine="streaming")
    )
    return (
        calendar.join(counts, on="date", how="left")
        .join(usable, on="date", how="left")
        .fill_null(0)
        .sort("date")
        .to_dicts()
    )


def supplemental_audit():
    sites = []
    for path in sorted((RAW / "isd").glob("*.gz")):
        positions = Counter()
        months = Counter()
        with gzip.open(path) as stream:
            for line in stream:
                positions[line[28:41].decode()] += 1
                months[int(line[19:21])] += 1
        sites.append(
            dict(
                file=path.name,
                rows=sum(months.values()),
                coordinates="; ".join(f"{k}: {n}" for k, n in positions.most_common()),
                **{f"m{m:02}": months[m] for m in range(1, 13)},
            )
        )
    reports = pl.read_csv(RAW / "iem" / "*.csv", infer_schema=False)
    reports = reports.with_columns(
        pl.col("metar").str.slice(0, 4).alias("icao"),
        pl.col("valid").str.slice(0, 7).alias("month"),
    )
    days = reports.filter(
        pl.col("valid").str.slice(0, 10).is_between(pl.lit("2025-08-29"), pl.lit("2025-09-02"))
    )
    stats = (
        reports.group_by(["icao", "month"])
        .agg(
            pl.len().alias("rows"),
            pl.col("valid").n_unique().alias("unique_times"),
            pl.col("station").first().alias("iem_code"),
        )
        .sort("icao", "month")
    )
    missing = [
        dict(field=k, missing=reports[k].fill_null("M").is_in(["M", ""]).sum(), rows=reports.height)
        for k in reports.columns
        if k not in ("icao", "month")
    ]
    summary = {
        "ISD rows": sum(r["rows"] for r in sites),
        "IEM rows": reports.height,
        "IEM Aug 29 to Sep 2": days.height,
        "IEM ICAO in window": days["icao"].n_unique(),
        "IEM extra station-times": reports.height - stats["unique_times"].sum(),
    }
    return sites, stats.to_dicts(), missing, summary


def metadata_counts():
    rows = []
    for p in sorted(META.glob("*.csv")):
        with p.open(encoding="utf-8-sig", newline="") as f:
            rows.append(dict(file=p.name, rows=sum(1 for _ in csv.DictReader(f))))
    with gzip.open(META / "stations.cache.json.gz") as f:
        rows.append(dict(file="stations.cache.json.gz", rows=len(json.load(f))))
    with (META / "ghcnh-inventory.txt").open() as f:
        next(f)
        rows.append(dict(file="ghcnh-inventory.txt", rows=sum(1 for line in f if line.strip())))
    return rows


def verify_sources():
    manifest = load_manifest()
    need = {
        job[0].relative_to(ROOT).as_posix()
        for p in ("base", "weather", "buffers", "supplement")
        for job in tasks(p)
    }
    if need - set(manifest):
        raise ValueError(f"Missing targets: {len(need-set(manifest))}")
    for key, row in manifest.items():
        path = ROOT / key
        if (
            row["status"] != "verified"
            or not path.is_file()
            or path.stat().st_size != int(row["bytes"])
            or checksum(path) != row["sha256"]
        ):
            raise ValueError(f"Invalid manifest record: {key}")
        if row["source"] == "GHCNh":
            md5 = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
            if row["etag"].strip('"') != md5:
                raise ValueError(f"NOAA ETag differs: {key}")
    files = {f.relative_to(ROOT).as_posix() for f in RAW.rglob("*") if f.is_file()}
    if files != set(manifest):
        raise ValueError(f"Unreconciled raw files: {sorted(files^set(manifest))[:10]}")
    return list(manifest.values())


def main():
    source = verify_sources()
    months = summaries()
    assert [m["period"] for m in months] == [f"{y}-{m:02}" for y in YEARS for m in range(1, 13)]
    all_w = profiles()
    weather = [w for w in all_w if w["year"] in YEARS]
    buffers = [w for w in all_w if w["year"] not in YEARS]
    assert sorted(m["sha256"] for m in months) == sorted(
        r["sha256"] for r in source if r["source"] == "BTS"
    )
    assert sorted(w["sha256"] for w in all_w) == sorted(
        r["sha256"] for r in source if r["source"] == "GHCNh"
    )
    assert all(w.get("allowed") for w in all_w)
    with MAPPING.open() as f:
        links = list(csv.DictReader(f))
    air = mapping_summary(links, months)
    active = [a for a in air if a["in_scope"] and a["departures"]]
    matched = sum(a["any_match"] for a in active)
    full = sum(a["full_match"] for a in active)
    excluded = [a["iata"] for a in active if not a["any_match"]]
    raw = combine(months, "raw")
    scope = combine(months, "scope")
    missing_b = missing(months, True)
    missing_w = missing(weather, False)
    total_w = sum(w["rows"] for w in weather)
    good = sum(w["usable"] for w in weather)
    stations = len({w["station"] for w in weather})
    errors = sum(w["inventory"] != w["monthly"] for w in weather)
    changed = sorted({w["year"] for w in weather if w["monthly"] != w["inventory"]})
    inventory_total = sum(sum(w["inventory"]) for w in weather)
    yearly_weather = []
    for year in YEARS:
        sub = [w for w in weather if w["year"] == year]
        yearly_weather.append(
            dict(
                year=year,
                stations=len(sub),
                rows=sum(w["rows"] for w in sub),
                inventory=sum(sum(w["inventory"]) for w in sub),
                different_files=sum(w["inventory"] != w["monthly"] for w in sub),
                aviation=sum(w["aviation"] for w in sub),
                usable=sum(w["usable"] for w in sub),
            )
        )
    exact = sum(m["exact_extra"] for m in months)
    collisions = sum(m["key_extra"] for m in months)
    wdup = sum(w["duplicate_extra"] for w in weather)
    with (CACHE / "pilot.csv").open() as f:
        pilot = [
            {k: float(v) if k == "median_age" else int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]
    assert len(pilot) == 72
    for r in pilot:
        r["match_rate"] = r["matched"] / r["eligible"]
    matched_rates = []
    for lag in (30, 15, 60):
        for lead in (6, 3, 1):
            items = [r for r in pilot if r["lag"] == lag and r["hours"] == lead]
            assert len(items) == 8
            rec = {
                k: sum(r[k] for r in items)
                for k in (
                    "dates",
                    "eligible",
                    "matched",
                    "future",
                    "stale",
                    "ambiguous_or_invalid",
                    "mismatched",
                    "unmapped",
                    *CORE,
                    "complete_six",
                    "complete_except_gust",
                )
            }
            matched_rates.append(
                dict(lag=lag, hours=lead, **rec, match_rate=rec["matched"] / rec["eligible"])
            )
    assert len({r["eligible"] for r in matched_rates}) == 1
    pilot0 = matched_rates[0]
    daily_pilot = pl.read_csv(CACHE / "pilot_daily.csv").sort("date", "hours").to_dicts()
    sensitivity = []
    for row in matched_rates[:3]:
        group = [r for r in daily_pilot if r["hours"] == row["hours"]]
        if len({r["date"] for r in group}) != row["dates"] or any(
            sum(r[key] for r in group) != row[key] for key in ("eligible", "matched")
        ):
            raise ValueError("Pilot daily and aggregate counts disagree")
        outage = next(r for r in group if r["date"] == "2025-09-01")
        if outage["matched"]:
            raise ValueError("September 1 coverage changed. Reassess the outage before reporting.")
        rate = (row["matched"] - outage["matched"]) / (row["eligible"] - outage["eligible"])
        sensitivity.append(f"H−{row['hours']} {rate:.3%}".replace(".", ","))
    daily = []
    for yr in yearly_weather:
        counts = daily_weather(yr["year"])
        if any(sum(r[k] for r in counts) != yr[k] for k in ("rows", "usable")):
            raise ValueError(f"Weather daily reconciliation failed: {yr['year']}")
        daily.extend(counts)
    gaps = [r for r in daily if not r["usable"]]
    isd, iem, iem_missing, supplement = supplemental_audit()

    def size_group(r):
        if r["source"] == "GHCNh" and int(r["period"]) not in YEARS:
            return "UTC buffers"
        return r["source"]

    sizes = []
    for label in ["BTS", "GHCNh", "UTC buffers", "metadata", "ISD", "IEM", "Total"]:
        subset = [r for r in source if label == "Total" or size_group(r) == label]
        sizes.append(
            dict(
                source=label,
                files=len(subset),
                bytes=sum(int(r["bytes"]) for r in subset),
                logical_bytes=sum(int(r["uncompressed_bytes"]) for r in subset),
            )
        )
    summary = []
    monthly = []
    for name in ("raw", "scope"):
        for y in [*YEARS, "Total"]:
            subset = [m for m in months if y == "Total" or m["period"].startswith(str(y))]
            summary.append(
                dict(population=name, year=y, months=len(subset), **combine(subset, name))
            )
        for m in months:
            info = dict(population=name, period=m["period"], days=m["days"], **combine([m], name))
            if name == "raw":
                info.update(
                    {
                        k: m[k]
                        for k in ("key_extra", "exact_extra", "conflicting_extra", "collision_rows")
                    }
                )
            monthly.append(info)
    by_time = []
    by_site = []
    for year in YEARS:
        items = [w for w in weather if w["year"] == year]
        for m in range(12):
            by_time.append(
                dict(
                    period=f"{year}-{m+1:02}",
                    stations=sum(w["monthly"][m] > 0 for w in items),
                    rows=sum(w["monthly"][m] for w in items),
                    inventory=sum(w["inventory"][m] for w in items),
                    usable=sum(w["usable_months"][m] for w in items),
                    mismatches=sum(w["monthly"][m] != w["inventory"][m] for w in items),
                )
            )
    for w in all_w:
        by_site.append(
            {
                **{
                    k: w[k]
                    for k in (
                        "station",
                        "year",
                        "rows",
                        "columns",
                        "schema",
                        "first",
                        "last",
                        "aviation",
                        "usable",
                        "first_usable",
                        "last_usable",
                        "duplicate_extra",
                        "exact_extra",
                    )
                },
                "inventory": sum(w["inventory"]),
                "months": sum(n > 0 for n in w["monthly"]),
                "qc_months": sum(n > 0 for n in w["usable_months"]),
                "source_ids": ";".join(w["source_ids"]),
                "allowed_ids": ";".join(w["allowed"]),
                **w["good"],
            }
        )
    btypes = len({tuple(m["missing"]) for m in months})
    wtypes = len({w["schema"] for w in weather})
    ok = (
        set(changed) <= {2025}
        and btypes == wtypes == 1
        and all(r["rows"] and r["usable"] for r in by_time)
        and all(not r["future"] and not r["stale"] and r["matched"] for r in matched_rates)
    )
    decision = "GO bersyarat" if ok else "NO-GO"
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    metrics = {
        "Decision": decision,
        "BTS months": len(months),
        "BTS days": sum(m["days"] for m in months),
        "BTS raw": raw["rows"],
        "BTS 50 states + DC": scope["rows"],
        "GHCNh rows": total_w,
        "GHCNh station years": len(weather),
        "GHCNh stations": stations,
        "GHCNh QC times": good,
        "Airports, raw": len(air),
        "In-scope origins": len(active),
        "Mapped origins": matched,
        "Mapped all active months": full,
        "Missing origins": ", ".join(excluded) or "None",
        "Pilot flights": pilot0["eligible"],
        "Pilot dates": pilot0["dates"],
        "BTS columns": len(missing_b),
        "Weather columns": len(missing_w),
        "Station inventory mismatches": errors,
        "BTS extra key rows": collisions,
        "BTS exact extra rows": exact,
        "Weather extra station-times": wdup,
        "BTS schema variants": btypes,
        "Weather schemas": wtypes,
        "Days without accepted weather": len(gaps),
        **supplement,
    }
    tables = {
        "Overview": [dict(metric=k, value=v) for k, v in metrics.items()],
        "Flight yearly": summary,
        "Flight monthly": monthly,
        "BTS missing": missing_b,
        "Weather yearly": yearly_weather,
        "Weather monthly": by_time,
        "Weather daily UTC": daily,
        "Station years": by_site,
        "GHCNh missing": missing_w,
        "Airports": air,
        "Pilot": matched_rates,
        "Pilot yearly": pilot,
        "Pilot daily 30 min": daily_pilot,
        "ISD locations": isd,
        "IEM monthly": iem,
        "IEM missing": iem_missing,
        "Metadata": metadata_counts(),
        "Storage": sizes,
    }
    for key, data in tables.items():
        tab(workbook, key, data)
    workbook.save(BOOK)
    check = openpyxl.load_workbook(BOOK, read_only=True)
    assert check.sheetnames == list(tables)
    for name, records in tables.items():
        assert sum(1 for _ in check[name].values) == len(records) + 1
    check.close()
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(metrics)
    print(sizes)
    print([(r["hours"], r["matched"], r["match_rate"]) for r in matched_rates[:3]])
    print(raw, scope)
    print("Uncovered", [(a["iata"], a["uncovered_months"]) for a in air if not a["full_match"]])
    print("Inventory mismatches", errors)
    reports = ROOT / "DATASET_ACQUISITION_REPORT.md", ROOT / "TEMPORAL_LEAKAGE_FEASIBILITY_AUDIT.md"

    def save(path, lines):
        text = "\n".join(lines) + "\n"
        text = re.sub(r"\b\d{1,3}(?:,\d{3})+\b(?!%)", lambda m: m[0].replace(",", "."), text)
        text = re.sub(r"(\d+)\.(\d+)%", r"\1,\2%", text)
        path.write_text(text, encoding="utf-8")

    storage = [
        f"| {r['source']} | {r['files']:,} | {r['bytes']:,} | {r['logical_bytes']:,} |"
        for r in sizes
    ]
    yearly = [
        f"| {r['year']} | {r['rows']:,} | {r['cancelled']:,} | {r['diverted']:,} | {r['delay_ge15']:,} | {r['delay_rate']:.2%} |"
        for r in summary
        if r["population"] == "raw"
    ]
    wfields = CORE + [
        "relative_humidity",
        "wind_direction",
        "station_level_pressure",
        "sea_level_pressure",
        "altimeter",
        "precipitation",
        "sky_condition",
        "sky_cover_layer_1",
        "pres_wx_AW1",
        "pres_wx_MW1",
        "pres_wx_AU1",
    ]
    cover = [
        f"| `{r['field']}` | {r['present']:,} | {r['missing_rate']:.2%} |"
        for r in missing_w
        if r["field"] in wfields
    ]
    report = [
        "# Akuisisi dan audit dataset penerbangan",
        "",
        f"Keputusan untuk prapemrosesan: **{decision}**. Waktu verifikasi UTC {stamp}.",
        "",
        f"BTS menyediakan {len(months)} bulan penuh pada Januari 2018 hingga Desember 2025. Audit memeriksa {sum(m['days'] for m in months):,} tanggal layanan. Total mentah mencakup {raw['rows']:,} segmen. Setelah kedua ujung rute dibatasi pada 50 negara bagian AS dan DC, tersisa {scope['rows']:,} segmen sebelum penyaringan label dan waktu. Angka ini bukan jumlah sampel pelatihan.",
        "",
        "## Sumber dan integritas",
        "",
        "Arsip ZIP tetap dalam bentuk asli Reporting Carrier On-Time Performance. Berkas Parquet resmi NOAA GHCNh mempertahankan nilai, jenis laporan, kode mutu, dan ID sumber tiap elemen. Audit memeriksa CRC ZIP, identitas periode dan stasiun, keterbacaan semua kolom, serta SHA-256 lokal. Checksum lokal mendeteksi perubahan setelah unduhan dan bukan tanda tangan penerbit.",
        "",
        "Lihat [manifest](DATASET_MANIFEST.csv) untuk URL, waktu unduh UTC, ukuran, ETag jika tersedia, status, dan SHA-256. [Workbook](DATASET_QUALITY_AUDIT.xlsx) memuat rincian bulanan, per atribut, dan per stasiun. Katalog mentah tersedia di [metadata](data/raw/metadata/).",
        "",
        "| Sumber | Berkas | Byte tersimpan | Byte data tanpa kompresi |",
        "|---|---:|---:|---:|",
        *storage,
        "",
        "Ukuran tanpa kompresi memakai ukuran CSV dari direktori ZIP dan jumlah ukuran kelompok baris Parquet sebelum kompresi, bukan estimasi CSV ekspor atau kebutuhan RAM. Berkas metadata yang tidak dikompresi dihitung apa adanya. Ukuran tidak termasuk cache audit, laporan, atau manuskrip.",
        "",
        f"Arsip batas UTC berisi {sum(w['rows'] for w in buffers):,} baris di luar periode utama. Produk NOAA dibagi per stasiun dan tahun. Pilot hanya membaca 31 Desember 2017 dan 1 Januari 2026 bila diperlukan untuk tanggal layanan lokal. Baris tersebut tidak menambah hitungan 2018–2025.",
        "",
        "## Penerbangan",
        "",
        f"Data mentah memiliki {raw['airport_ids']} ID bandara, {raw['carriers']} ID DOT maskapai pelapor, dan {raw['routes']:,} pasangan asal–tujuan berarah. Cakupan geografis manuskrip memiliki {scope['airport_ids']} bandara, {scope['carriers']} maskapai, dan {scope['routes']:,} rute. Ada {len(missing_b)} atribut bernama dan {btypes} versi header. Parser hanya membuang kolom penutup tanpa nama yang kosong seluruhnya.",
        "",
        "| Tahun | Segmen | Batal | Dialihkan | Terlambat ≥15 menit | Proporsi |",
        "|---|---:|---:|---:|---:|---:|",
        *yearly,
        "",
        f"Penyebut proporsi adalah {raw['valid_label_operated']:,} segmen yang tidak batal dengan DepDelay dan DepDel15 konsisten, sebelum deduplikasi dan rekonsiliasi waktu. Sebanyak {raw['delay_eq15']:,} tepat 15 menit. Auditor menemukan {raw['label_disagree']:,} perbedaan label dan {raw['label_missing_or_invalid']:,} label tidak lengkap atau tidak valid, termasuk pembatalan. Proporsi pembatalan {raw['cancel_rate']:.2%} dan pengalihan {raw['divert_rate']:.2%} memakai semua baris mentah.",
        "",
        f"Di 50 negara bagian dan DC, {scope['delay_ge15']:,} dari {scope['valid_label_operated']:,} penerbangan tidak batal dengan label konsisten terlambat sedikitnya 15 menit ({scope['delay_rate']:.2%}). Audit menemukan {scope['departed_by_H1']} penerbangan berlabel valid yang sudah berangkat pada atau sebelum H−1. Kriteria kohort dan pemeriksaan waktu masih dapat mengurangi jumlah sampel.",
        "",
        f"Kunci terdiri atas tanggal layanan, ID DOT, nomor penerbangan, ID asal dan tujuan, serta CRSDepTime. Terdapat {collisions:,} baris berlebih per kunci, termasuk {exact:,} salinan identik seluruh atribut. Karantina semua baris dengan konflik. Penerbangan yang dialihkan tetap memenuhi syarat jika keberangkatannya valid.",
        "",
        "Pada 21 Juni 2018, dua catatan penerbangan 3624 DEN–XNA pukul 20.07 memuat keterlambatan 20 dan 877 menit. Keluarkan keduanya dari analisis sampai identitasnya jelas. Nomor penerbangan MIA–ATL pukul 06.00 tanggal 25 Agustus 2024 kosong. Pilot mensyaratkan seluruh komponen kunci terisi.",
        "",
        f"Ada {raw['crs_2400']} jadwal dan {raw['actual_2400']:,} waktu aktual bernilai 2400. Verifikasi tanggal pergantian hari sebelum konversi ke UTC. Periksa {raw['local_clock_mismatch']} perbedaan jam lokal terhadap keterlambatan bertanda dengan memperhitungkan perubahan waktu musim panas. Hitungan awal ini belum menunjukkan jumlah kesalahan akhir.",
        "",
        "## Cuaca dan lokasi",
        "",
        f"NOAA mencakup {total_w:,} baris pada {stations} stasiun dan {len(weather):,} pasangan stasiun–tahun. Audit membaca {len(missing_w)} atribut dengan {wtypes} skema. Ada {errors} berkas dengan perbedaan hitungan bulanan terhadap inventaris dan {wdup:,} baris berlebih pada kunci stasiun–waktu, termasuk {sum(w['exact_extra'] for w in weather):,} salinan identik. Sebanyak {good:,} waktu unik memiliki minimal satu nilai yang lolos aturan pilot. Hitungan ini mencakup stasiun kandidat yang akhirnya tidak digunakan.",
        "",
        "| Tahun | Stasiun | Baris Parquet | Inventaris | Berkas berbeda | Waktu lolos QC |",
        "|---|---:|---:|---:|---:|---:|",
        *[
            f"| {r['year']} | {r['stations']} | {r['rows']:,} | {r['inventory']:,} | {r['different_files']} | {r['usable']:,} |"
            for r in yearly_weather
        ],
        "",
        f"Inventaris menyebut {inventory_total:,} baris. Selisih Parquet terhadap inventaris sebesar {total_w-inventory_total:+,} baris terjadi pada {', '.join(map(str,changed)) or 'tidak ada tahun'}. Seluruh objek Parquet cocok dengan ETag NOAA yang berbentuk MD5. Pemeriksaan silang awal membandingkan seluruh timestamp Parquet dengan PSV pada tiga stasiun tahun 2025. Urutan dan jumlahnya sama untuk ATL (13.149), JFK (12.744), dan RIW (12.690). Inventaris mencatat masing-masing 13.033, 12.604, dan 6.653. Alamat PSV mengikuti URL Parquet pada manifest dengan `parquet` diganti `psv` pada folder dan ekstensi. PSV hanya digunakan untuk pemeriksaan silang, bukan untuk menambah baris. Perbedaan ini tidak membuktikan kerusakan transfer maupun penyebab revisi. Gunakan hitungan fisik Parquet dan pertahankan catatan perbedaan saat mengunci versi data.",
        "",
        "Riwayat GHCNh v1.1.0 mencatat perubahan nama kolom, kode laporan, dan variabel awan serta curah hujan. Memakai satu snapshot lintas tahun menghindari pencampuran versi, tetapi tidak menyamakan proses pengamatan. Periksa khusus perubahan sumber 343 menuju 223 atau 220 pada 2025. Kode 999 tanpa bukti mutu yang diperlukan tidak masuk pilot.",
        "",
        f"[Pemetaan](AIRPORT_WEATHER_STATION_MAPPING.csv) mencakup {len(air)} bandara mentah. Dari {len(active)} asal dalam wilayah studi, {matched} ({matched/len(active):.2%}) mempunyai minimal satu bulan aktif dengan laporan yang dapat dipakai. Sebanyak {full} memiliki laporan pada setiap bulan yang memuat keberangkatan. Bandara tanpa pasangan yang diterima: {', '.join(excluded) or 'tidak ada'}. Ketersediaan bulanan tidak menjamin kecocokan pada setiap jam.",
        "",
        "Identitas awal berasal dari BTS dan OurAirports. Pencocokan mengutamakan hubungan ICAO–WBAN dalam riwayat ISD dan daftar GHCNh. Jarak lingkaran besar memakai radius Bumi 6.371 km. Kandidat dalam 16 km memerlukan bukti kode. Jarak di atas 4 km atau beberapa koordinat dalam tahun yang sama memerlukan pemeriksaan lokasi. Batas jarak adalah aturan audit, bukan standar penerbangan. Katalog Aviation Weather Center membandingkan lokasi terkini. HOMR tidak merespons saat diperiksa sehingga riwayat relokasi belum dapat disertifikasi.",
        "",
        "ISN menggunakan bekas Sloulin Field, terpisah dari XWA. PBI dipadankan melalui identitas lama KPBI, bukan melalui kode IATA terkini. SGU menunjukkan jarak sekitar 10,65 km ke koordinat GHCNh. Pilot menahan cuacanya. PSE di Puerto Riko juga memerlukan pemeriksaan, tetapi berada di luar cakupan geografis. Kode lokasi sumber tiap elemen mencegah pencampuran KCYS dan KFEW. Lihat `monthly_qc` untuk hitungan Januari sampai Desember yang dipisahkan tanda titik koma.",
        "",
        "| Variabel | Baris terisi | Kosong |",
        "|---|---:|---:|",
        *cover,
        "",
        "Nilai hilang berarti null atau teks kosong sebelum QC. Kolom kondisi cuaca menyimpan kelompok kode yang berbeda. Ketiadaan gust atau kode kondisi tidak otomatis berarti nol. Suhu menggunakan °C, kelembapan relatif persen, arah angin derajat, kecepatan m/s, tekanan hPa, jarak pandang km, curah hujan mm, dan tinggi plafon awan m. Nilai 22.000 m menunjukkan plafon tanpa batas. Kelembapan relatif dapat berupa nilai turunan.",
        "",
        "## Gangguan cakupan dan arsip pembanding",
        "",
        "Lembar Weather daily UTC mencakup setiap tanggal, termasuk hari tanpa laporan yang lolos kendali mutu (QC). Berikut tanggal tanpa satu pun laporan yang memenuhi aturan pilot di seluruh stasiun kandidat.",
        "",
        "| Tanggal UTC | Baris mentah | Stasiun | Suhu dengan sumber 999 dan QC kosong | Lolos QC |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {r['date']} | {r['rows']} | {r['stations']} | {r['temp_999_no_qc']} | {r['usable']} |"
            for r in gaps
        ],
        "",
        "Penurunan cakupan mulai terlihat pada 29 Agustus 2025 dan masih terlihat pada 2 September. Banyak nilai suhu berasal dari sumber 999 tanpa kode mutu. Arsip mentah tetap berisi laporan. Audit tidak menetapkan penyebab perubahan sumber.",
        "",
        f"Arsip ISD pembanding memuat {supplement['ISD rows']:,} baris. Pada SGU, catatan 2024 dan 2025 memuat koordinat lama dan baru dalam tahun yang sama. Karena riwayat lokasi belum pasti, aturan jarak tetap berlaku. ISD tidak mengisi November 2019 di XWA maupun Mei dan Juni 2025 di HDN. Lihat lembar ISD locations untuk jumlah bulanan dan koordinat dalam format lintang dan bujur bertanda, dalam perseribu derajat.",
        "",
        f"Iowa Environmental Mesonet (IEM) menyediakan {supplement['IEM rows']:,} laporan, termasuk {supplement['IEM Aug 29 to Sep 2']:,} laporan dari {supplement['IEM ICAO in window']} kode ICAO pada 29 Agustus hingga 2 September 2025 UTC. Permintaan KDJT mengembalikan METAR berkode KPBI. Kolom period untuk IEM pada manifest memakai batas akhir eksklusif. Ada {supplement['IEM extra station-times']} baris berlebih per kode ICAO dan waktu. Lembar IEM missing menghitung nilai kosong atau M, bukan T yang menandakan jejak curah hujan.",
        "",
        "IEM memuat 1.099 laporan XWA pada November 2019. Untuk HDN, IEM memuat laporan pada April dan Juli 2025, tetapi tidak pada Mei atau Juni. BTS mencatat 95 keberangkatan HDN pada Mei dan 127 pada Juni. Pertahankan penerbangan ini dengan indikator cuaca hilang.",
        "",
        "Pilot hanya menggunakan GHCNh. Jangan menjumlahkan catatan pembanding dengan observasi utama. IEM memakai °F, knot, mil darat, inci curah hujan, dan kaki untuk tinggi lapisan awan. Sebelum analisis sensitivitas, samakan satuan, definisi plafon, kode mutu, dan waktu UTC. Periksa duplikasi lintas sumber dan jeda pelaporan. Waktu valid METAR tidak membuktikan waktu penerimaan.",
        "",
        "## Reproduksi",
        "",
        "Jalankan perintah berikut dari direktori proyek dengan Python 3.10 dan dependensi dalam [requirements.txt](scripts/requirements.txt). Satu proses akuisisi per fase. Pengulangan memeriksa checksum sebelum melanjutkan dan menyimpan unduhan parsial untuk HTTP Range bila validator tersedia.",
        "",
        "```bash",
        "python3 scripts/run.py",
        "```",
        "",
        "Untuk mengulang audit setelah perubahan aturan QC atau transformasi, jalankan `python3 scripts/run.py --refresh-audit`. Opsi ini hanya membangun ulang hasil turunan. Data mentah tetap tersimpan. Perubahan versi sumber memerlukan snapshot baru, bukan penimpaan arsip terverifikasi. [Audit waktu](TEMPORAL_LEAKAGE_FEASIBILITY_AUDIT.md) menjelaskan pembatasan sebelum pelatihan.",
    ]
    save(reports[0], report)
    rates = [
        f"| {r['lag']} | H−{r['hours']} | {r['matched']:,} | {r['match_rate']:.2%} | {r['future']} | {r['stale']} | {r['complete_six']:,} |"
        for r in matched_rates
    ]
    save(
        reports[1],
        [
            "# Audit kelayakan rekonstruksi waktu",
            "",
            f"Keputusan: **{decision}** untuk simulasi retrospektif. Data belum membuktikan bahwa semua informasi tersedia secara langsung ketika keputusan dibuat. Audit ini tidak mengukur recall atau FPR.",
            "",
            "## Batas informasi",
            "",
            "Anggap waktu keberangkatan terjadwal dalam arsip BTS sebagai proksi jadwal yang terlihat di semua horizon. Tabel final tidak menyediakan seluruh revisi jadwal bertanggal. Gunakan hanya maskapai, jarak, dan kalender dari jadwal. Jangan gunakan tail number, status pembatalan, riwayat rotasi final, waktu aktual, taxi, penyebab keterlambatan, atau label sebagai prediktor. Peran tiap atribut ada di lembar BTS missing.",
            "",
            f"Pilot memakai zona IANA dari airportsdata, memeriksa nama zona dengan Python tzdata {version('tzdata')}, dan mengonversi jam memakai Polars {version('polars')}. ISN memakai America/Chicago dan PBI America/New_York. Waktu lokal ambigu atau tidak ada tidak boleh dipaksakan. Audit mentah menemukan {raw['crs_2400']:,} CRSDepTime dan {raw['actual_2400']:,} DepTime bernilai 2400. Untuk jam aktual, 2400 dibandingkan dengan 00:00 menggunakan tanggal yang diturunkan dari waktu jadwal ditambah selisih bertanda. Selisih jam lokal sederhana muncul pada {raw['local_clock_mismatch']:,} baris berlabel valid. Hitungan ini adalah tanda pemeriksaan, bukan jumlah pasti kesalahan, karena transisi DST memerlukan rekonsiliasi UTC.",
            "",
            "Misalkan S adalah waktu keberangkatan terjadwal dalam UTC, C = S − h jam, O waktu observasi, dan A = O + jeda pelaporan. Pilih laporan terakhir dengan A ≤ C dan 0 ≤ C − O ≤ 120 menit. Jeda utama 30 menit, dengan sensitivitas 15 dan 60 menit. Laporan pada 08.52 belum tersedia pada 09.00 dengan jeda utama. Timestamp observasi bukan timestamp publikasi. Arsip yang telah dikoreksi tidak membuktikan isi laporan saat diterima.",
            "",
            "Pilot menerima FM15 atau FM16 per elemen. ID sumber harus cocok dengan ICAO atau ID ISD yang terhubung ke WBAN. Kode sumber 313, 314, 315, 322, 335, 343, 344, dan 346 memerlukan QC 0, 1, 4, 5, atau 9. Sumber 220–223, 347, dan 348 memerlukan QC 1. Kode batas kasar tidak setara dengan pemeriksaan penuh. [Aturan pengukuran dan rentang pilot](scripts/weather.py) membatasi data lebih lanjut. Waktu dengan nilai bertentangan kehilangan elemen tersebut. Tanpa elemen valid, gunakan laporan lebih awal yang masih dalam jendela.",
            "",
            "Untuk XWA, ID 999999-94099 memakai nomor WBAN 94099 yang sama dengan USW00094099. Untuk RIW, pengenal WMO-72672 mengikuti lima digit pertama nomor USAF 726720 pada rekaman KRIW, WBAN 24061. Pilot tidak menerima laporan ICAO-KFEW untuk KCYS meski NOAA menyimpannya dalam satu seri.",
            "",
            "## Pilot integrasi",
            "",
            f"Pilot mengambil tanggal pertama setiap bulan, tanggal transisi DST AS pada Maret dan November, tanggal 29 Februari, dan 31 Desember 2025. Sampel ini menguji batas waktu dan tidak mewakili semua penerbangan. Setelah pembatasan geografis, kunci unik, label konsisten, tidak batal, serta keberangkatan sesudah H−1, pilot menolak {pilot0['ambiguous_or_invalid']:,} waktu jadwal tidak valid atau ambigu dan {pilot0['mismatched']:,} jam aktual yang tidak cocok. Kohort bersama berisi {pilot0['eligible']:,} penerbangan pada {pilot0['dates']} tanggal. Sebanyak {pilot0['unmapped']:,} tidak memiliki pasangan stasiun yang diterima.",
            "",
            "| Jeda (menit) | Horizon | Ada laporan | Cakupan | A > C | Usia >120 menit | Enam elemen lengkap |",
            "|---:|---|---:|---:|---:|---:|---:|",
            *rates,
            "",
            f"Pada tanggal layanan 1 September 2025, {outage['eligible']:,} penerbangan pilot tidak memperoleh satu pun laporan yang lolos QC di ketiga horizon dengan jeda 30 menit. Tanggal ini tetap masuk analisis utama. Jika tanggal tersebut dipisahkan hanya untuk diagnosis, cakupan pada tanggal lain menjadi {', '.join(sensitivity)}. Lembar Pilot daily 30 min memakai tanggal layanan lokal, sedangkan Weather daily UTC memakai tanggal observasi UTC.",
            "",
            "Jangan mengisi celah 30 Agustus hingga 1 September 2025 dengan laporan sesudah batas prediksi. Bandingkan fitur jadwal dan fitur cuaca pada penerbangan yang sama. Laporkan cakupan per tanggal dan per bandara agar rata-rata tidak menutupi gangguan pada tahun uji.",
            "",
            "Laporan yang cocok memuat minimal satu elemen valid dari suhu, titik embun, kecepatan angin, embusan, jarak pandang, dan tinggi plafon. Simpan penerbangan yang tidak cocok beserta indikator kehilangan data. Jangan menafsirkan hitungan enam elemen lengkap sebagai ukuran sampel yang diwajibkan.",
            "",
            "## Prasyarat eksperimen",
            "",
            "Pisahkan bandara asal berdasarkan volume jadwal 2018 sebelum mempelajari transformasi. Keluarkan seluruh penerbangan yang menyentuh bandara tersebut dari pengembangan. Status belum berangkat pada H−1 hanya menentukan kohort retrospektif. Jalankan pemeriksaan waktu pada semua baris sebelum melatih model. Bekukan kalender rilis sumber, versi zona waktu, aturan imputasi, dan pemetaan. Pastikan hasil uji 2025 tidak menentukan pemilihan fitur atau ambang.",
            "",
            "Penggunaan operasional langsung belum layak tanpa versi jadwal bertanggal, rekaman penerimaan laporan, dan verifikasi revisi. Prakiraan TAF tidak digunakan. Pelatihan dan pengukuran hasil eksperimen berada di tahap berikutnya.",
        ],
    )


if __name__ == "__main__":
    main()
