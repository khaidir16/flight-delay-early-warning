"""Reconcile the audit ledgers and publish only after complete file verification."""

import json
import openpyxl

from features import fitting_view, lock, require
from prepare import (
    C,
    CONFIG,
    CORE,
    DEV,
    F,
    HOLD,
    HOURS,
    MASKS,
    MONTHS,
    OUTPUT,
    REFIT,
    ROOT,
    SPLITS,
    TEST,
    W,
    WORK,
    checksum,
    pl,
)
from report import tab


def number(x):
    return f"{x:,}".replace(",", ".")


def rate(a, b):
    return f"{a/b:.3%}".replace(".", ",")


def book(name, tables):
    b = openpyxl.Workbook()
    b.remove(b.active)
    for title, rows in tables.items():
        tab(b, title, rows)
        sheet = b[title]
        for row in sheet:
            for cell in row:
                if isinstance(cell.value, str) and len(cell.value) > 55:
                    cell.alignment = openpyxl.styles.Alignment(wrap_text=True, vertical="center")
                    sheet.row_dimensions[cell.row].height = 54
    path = ROOT / name
    b.save(path)
    test = openpyxl.load_workbook(path, read_only=True, data_only=True)
    require(test.sheetnames == list(tables), "Incomplete workbook")
    for title, rows in tables.items():
        require(sum(1 for _ in test[title].values) == len(rows) + 1, title)
    test.close()


def dictionary(config):
    sample = next(OUTPUT.rglob("*.parquet"))
    schema = pl.read_parquet_schema(sample)
    units = dict(
        carrier="DOT ID (categorical)",
        distance_mi="mi",
        minute="local minutes since midnight",
        temperature="deg C",
        dew_point_temperature="deg C",
        wind_speed="m/s",
        wind_gust="m/s",
        visibility="km",
        ceiling_height="m; 22000 means unlimited",
        age_min="minutes since observation",
    )
    rules = dict(
        carrier="BTS reporting carrier, not marketing carrier",
        distance_mi="BTS scheduled segment distance",
    )
    for k, description in [
        ("minute", "local minute / 1440"),
        ("weekday", "Monday=0, weekday / 7"),
        ("month", "January=0, month index / 12"),
    ]:
        for fn in ("sin", "cos"):
            rules[f"{k}_{fn}"] = f"{fn}(2 pi * index / period), {description}"
    metadata = dict(
        service_date="Origin service date and split key",
        origin="BTS origin ID, airport split",
        dest="BTS destination ID, endpoint exclusion",
        minute="CRSDepTime, key and baseline band",
        flight_no="Reporting flight number (key only)",
        station="Accepted GHCNh origin station",
        scheduled_utc="Local schedule converted with IANA zone",
        cutoff_utc="S minus lead hours",
        k_endpoints="Both endpoints seen as refit origins; validation contrast only",
        y="Target: signed DepDelay >= 15, checked against DepDel15",
        obs_utc="Time of selected station report",
        available_utc="Simulated receipt: observation plus lag",
    )
    fields = []
    for name, dtype in schema.items():
        lag = 15 if name.endswith("_15") else 60 if name.endswith("_60") else 30
        k = name if lag == 30 else name[:-3]
        role = "A+B" if k in F else "B" if k in W else "label" if k == "y" else "audit"
        if k in F:
            source = "BTS schedule proxy at H-6"
            rule = rules[k]
        elif k in CORE + ["age_min"] or k in ("obs_utc", "available_utc"):
            source = f"GHCNh; lag {lag} min; lag <= age <= 120 min"
            rule = metadata.get(
                k,
                (
                    "Cutoff minus observation"
                    if k == "age_min"
                    else "Latest accepted report, element QC; keep null if absent"
                ),
            )
        elif k in MASKS:
            source = "Selected report at cutoff"
            rule = "True if null. Recompute for lag 15 or 60; do not reuse lag 30 flags."
        else:
            source = "BTS / mapping; never a direct predictor"
            rule = metadata[k]
        fields.append(
            dict(
                column=name,
                type=str(dtype),
                role=role,
                unit=units.get(k, "UTC" if k.endswith("_utc") else "-"),
                availability=source,
                definition=rule,
            )
        )
    rejected = [
        (
            "Origin, destination, route or station ID",
            "Audit and grouping only. No site identifiers or coordinates in A or B.",
        ),
        (
            "Airport volume and network density",
            "2018 volume is for design only. No timestamped schedule snapshots for network totals.",
        ),
        (
            "Rolling delay, cancellations and previous legs",
            "No verified publication time or historical assignment. Use fit-only baseline instead.",
        ),
        (
            "Tail number, actual times, cause, diversion, departure status",
            "Realized operations are not predictors.",
        ),
        (
            "Weather change and rolling windows",
            "Outside the single-report design. More reports would change the ablation.",
        ),
        ("IEM, ISD, forecasts", "No common QC and receipt history. Diagnostic comparisons only."),
    ]
    book(
        "FEATURE_DICTIONARY.xlsx",
        {
            "Parquet": fields,
            "Model inputs": [
                dict(variant=v, position=i, feature=k)
                for v, fields in config["features"].items()
                for i, k in enumerate(fields, 1)
            ],
            "Excluded": [dict(candidate=k, reason=v) for k, v in rejected],
        },
    )


def summarize(x, keys, metrics):
    return x.group_by(keys).agg(pl.col(metrics).sum()).sort(keys)


def with_rates(x):
    return x.with_columns(
        (C("delays") / C("n")).alias("delay_rate"), (C("matched") / C("n")).alias("match_rate")
    )


def main():
    config = lock()
    require(
        (WORK / "verified.sha256").read_text().splitlines() == [checksum(SPLITS), checksum(CONFIG)],
        "Run validate_features.py on current snapshot",
    )

    def read(key):
        return pl.read_csv(WORK / f"{key}.csv", infer_schema_length=None)

    flow = read("flow")
    groups = read("groups")
    origins = read("origins")
    wx = read("availability")
    check = read("verification")
    manifest = pl.read_csv(SPLITS)
    sites = pl.read_csv(HOLD)
    refit = json.loads((WORK / "refit_origins.json").read_text())
    clocks = read("clocks")
    require(
        flow["month"].to_list() == MONTHS and len(check) == len(manifest) and check["passed"].all(),
        "Incomplete validation",
    )
    for row in flow.to_dicts():
        m = row["month"]
        total = groups.filter(C("month") == m)["n"].sum()
        require(
            total
            == row["cohort"]
            == row["raw"]
            - sum(
                row[k]
                for k in (
                    "outside",
                    "cancelled",
                    "label",
                    "missing_key",
                    "conflict",
                    "schedule_2400",
                    "invalid_dst",
                    "clock",
                    "by_h1",
                )
            ),
            m,
        )
        for grp in groups.filter(C("month") == m).to_dicts():
            w = wx.filter((C("month") == m) & (C("split") == grp["split"]))
            require(
                len(w) == 9 and (w["n"] == grp["n"]).all() and (w["delays"] == grp["delays"]).all(),
                "Mismatched leads",
            )
    require(
        not groups.filter(C("split").is_in(DEV) & ((C("held_origin") + C("held_dest")) > 0)).height,
        "Holdout in development",
    )
    for stage in ["train", "refit"]:
        for h in HOURS:
            x = fitting_view(stage, h)
            require(x.collect_schema().names() == F + W + ["y"], "Unapproved predictors")
    totals = flow.select(pl.exclude("month").sum()).row(0, named=True)
    n = totals["raw"]
    funnel = []
    for reason in [
        "outside",
        "cancelled",
        "label",
        "missing_key",
        "conflict",
        "schedule_2400",
        "invalid_dst",
        "clock",
        "by_h1",
        "embargo",
        "held_out",
        "test_other",
    ]:
        removed = (
            totals[reason] if reason in totals else groups.filter(C("split") == reason)["n"].sum()
        )
        funnel.append(dict(reason=reason, before=n, removed=removed, after=n - removed))
        n -= removed
    main_groups = groups.filter(C("split").is_in(DEV + TEST))
    require(n == main_groups["n"].sum(), "Funnel does not reconcile")
    delays = main_groups["delays"].sum()
    primary = manifest.filter(C("primary") == 1)
    require(primary["n"].sum() == 3 * n, "Unexpected horizon size")
    site_counts = summarize(
        origins.filter(C("hours") == 6), ["split", "origin"], ["n", "delays", "matched"]
    )
    site_counts = with_rates(
        site_counts.join(sites, left_on="origin", right_on="airport_id", validate="m:1")
    )
    airport_rows = []
    for site in sites.to_dicts():
        aid = site["airport_id"]
        sub = site_counts.filter(C("origin") == aid)
        airport_rows.append(
            {
                **site,
                "refit_origin": aid in refit,
                **{k: sub.filter(C("split") == k)["n"].sum() for k in DEV + TEST + ["test_other"]},
            }
        )
    partitions = []
    for s in DEV + TEST + ["refit"]:
        stages = REFIT if s == "refit" else [s]
        g = groups.filter(C("split").is_in(stages))
        count = g["n"].sum()
        positive = g["delays"].sum()
        partitions.append(
            dict(
                split=s,
                start=g["month"].min(),
                end=g["month"].max(),
                n=count,
                delays=positive,
                negatives=count - positive,
                delay_rate=positive / count,
                origins=site_counts.filter(C("split").is_in(stages))["origin"].n_unique(),
                all_leads=g["all_leads"].sum(),
                all_leads_delays=g["all_leads_delays"].sum(),
            )
        )
    wx_main = wx.filter(C("split").is_in(DEV + TEST))
    metrics = ["n", "matched", "complete", "delays", "delays_matched", "delays_complete", *CORE]
    wx_total = with_rates(summarize(wx_main, ["hours", "lag"], metrics)).with_columns(
        (C("complete") / C("n")).alias("complete_rate"),
        (C("delays_complete") / C("complete")).alias("complete_delay_rate"),
    )
    annual = with_rates(
        summarize(
            wx.with_columns(C("month").str.slice(0, 4).alias("year")),
            ["year", "split", "hours", "lag"],
            metrics,
        )
    )
    missing = []
    for r in wx_total.to_dicts():
        for k in F + W:
            count = r[k] if k in CORE else r["n"] - r["matched"] if k == "age_min" else 0
            missing.append(
                dict(
                    hours=r["hours"],
                    lag=r["lag"],
                    feature=k,
                    n=r["n"],
                    missing=count,
                    missing_rate=count / r["n"],
                )
            )
    outage = []
    for s in TEST:
        for h in HOURS:
            x = pl.scan_parquet(
                OUTPUT / f"split={s}" / f"h={h}" / "*.parquet", hive_partitioning=False
            )
            by_day = (
                x.group_by("service_date")
                .agg(
                    pl.len().alias("n"),
                    C("obs_utc").count().alias("matched"),
                    C("y").sum().alias("delays"),
                )
                .sort("service_date")
                .collect()
            )
            outage.extend(dict(split=s, hours=h, **r) for r in with_rates(by_day).to_dicts())
    daily = pl.DataFrame(outage)
    gap = daily.filter(C("service_date").is_between(pl.date(2025, 8, 30), pl.date(2025, 9, 1)))
    require(
        gap["matched"].sum() == 0 and gap["n"].sum() > 0, "Changed outage; reassess interpretation"
    )
    raw_sites = sites.filter(C("holdout") == 1)
    inactive = set(raw_sites["airport_id"]) - set(
        site_counts.filter(C("split") == "test_unseen")["origin"]
    )
    inactive_codes = sorted(sites.filter(C("airport_id").is_in(list(inactive)))["iata"].to_list())
    comparison = read("comparison")
    summary = dict(
        primary_flights=n,
        delayed=delays,
        primary_files=len(primary),
        primary_bytes=primary["bytes"].sum(),
        auxiliary_bytes=manifest["bytes"].sum() - primary["bytes"].sum(),
        refit_origins=len(refit),
        reserved=len(raw_sites),
        inputs_A=len(F),
        inputs_B=len(F + W),
        main_lag_min=30,
        verified_files=len(check),
        checked_primary_choices=n * 9,
    )
    book(
        "PREPROCESSING_AUDIT.xlsx",
        {
            "Summary": [dict(metric=k, value=v) for k, v in summary.items()],
            "Flow": funnel,
            "Monthly flow": flow.to_dicts(),
            "Clock cases": clocks.to_dicts(),
            "Splits": partitions,
            "Monthly groups": groups.to_dicts(),
            "Airport roles": airport_rows,
            "Origin H6": site_counts.to_dicts(),
            "Year split horizon": annual.to_dicts(),
            "Weather primary": wx_total.to_dicts(),
            "Missing primary": missing,
            "Monthly weather": wx.to_dicts(),
            "Test daily": outage,
            "Archive comparison": comparison.to_dicts(),
            "BTS revisions": read("release").to_dicts(),
            "Verification": check.to_dicts(),
        },
    )
    dictionary(config)
    split_lines = [
        f"| {p['split']} | {p['start']} / {p['end']} | {number(p['n'])} | {number(p['delays'])} | {rate(p['delays'],p['n'])} | {p['origins']} |"
        for p in partitions
    ]
    flow_lines = [
        f"| {r['reason']} | {number(r['before'])} | {number(r['removed'])} | {number(r['after'])} |"
        for r in funnel
    ]
    wx_lines = [
        f"| H−{r['hours']} | {r['lag']} | {number(r['matched'])} | {rate(r['matched'],n)} | {rate(r['complete'],n)} | {rate(r['delays_complete'],r['complete'])} |"
        for r in wx_total.sort("hours", "lag", descending=[True, False]).to_dicts()
    ]

    def save(name, lines):
        (ROOT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    save(
        "PREPROCESSING_REPORT.md",
        [
            "# Prapemrosesan dan rekayasa fitur penerbangan",
            "",
            f"Keputusan: GO untuk pelatihan retrospektif. Dari {number(totals['raw'])} baris BTS, {number(n)} penerbangan berbeda masuk partisi utama pada setiap horizon. Sebanyak {number(delays)} terlambat sedikitnya 15 menit ({rate(delays,n)}). Hasil ini mengukur komposisi sampel, bukan kinerja prediksi.",
            "",
            "## Rekonsiliasi populasi",
            "",
            "Urutan berikut menetapkan satu alasan eksklusi per baris. Tiga baris terakhir memisahkan desain eksperimen dari kelayakan data.",
            "",
            "| Alasan | Sebelum | Keluar | Sesudah |",
            "|---|---:|---:|---:|",
            *flow_lines,
            "",
            "Kedua ujung rute harus berada di 50 negara bagian AS atau DC. Label harus sesuai dengan DepDelay ≥ 15 dan DepDel15. Pembatalan tidak memiliki hasil keberangkatan yang relevan. Nomor kosong MIA–ATL dan kedua baris konflik DEN–XNA dikarantina. Audit akuisisi tidak menemukan salinan identik.",
            "",
            f"Dua jadwal 2400 tidak memiliki tanggal yang dapat dipastikan. Untuk jam aktual 2400, penjumlahan keterlambatan bertanda pada jadwal UTC harus menghasilkan 00.00 lokal. Dari 188 ketidaksesuaian aritmetika lokal, satu berada di luar wilayah, 126 cocok setelah konversi zona, satu jadwal ambigu, dan 60 tetap berbeda. Pemeriksaan UTC penuh menemukan 174 perbedaan tambahan di luar 60 kasus itu. Jangan menjumlahkan kembali 188 dengan eksklusi pada tabel. Kohort sebelum pembagian mempertahankan {number(totals['overnight'])} penerbangan yang berganti tanggal dan {number(totals['diverted'])} pengalihan.",
            "",
            "## Pembagian yang dikunci",
            "",
            "| Partisi | Bulan inklusif | Penerbangan | Terlambat | Prevalensi | Asal |",
            "|---|---|---:|---:|---:|---:|",
            *split_lines,
            "",
            "Refit merupakan gabungan train, refit_bridge dan tune, bukan sampel tambahan. Oktober–Desember 2021 hanya masuk refit. Jeda lain mencakup Oktober–Desember 2022, Juli–September 2023 dan Oktober–Desember 2024. Tanggal layanan lokal menentukan partisi. Tanggal jadwal UTC menentukan blok bootstrap.",
            "",
            f"Undian mencakup 350 asal aktif pada 2018, termasuk penerbangan batal. Tertil berisi 117, 117 dan 116 bandara. Pembulatan ke atas memilih 24 per tertil. Sebanyak {len(refit)} bandara muncul sebagai asal pada refit. Kelompok K mensyaratkan kedua ujung rute termasuk dalam himpunan itu. Kelompok U mencakup seluruh keberangkatan dari asal yang disisihkan. Bandara undian tanpa sampel U pada 2025 adalah {', '.join(inactive_codes)}. Tertil 0 menandakan tidak ada keberangkatan dalam cakupan pada 2018.",
            "",
            "Kelompok test_other tetap tersimpan terpisah. Sebanyak 1.175.153 penerbangan dalam kelompok ini menuju bandara holdout. Untuk sensitivitas pada batas masing-masing, tambahkan berkas own_test sesuai kelompok dan horizon hanya saat evaluasi. Jangan masukkan ke kohort utama. Daftar per bandara ada di lembar Airport roles.",
            "",
            "## Informasi yang tersedia",
            "",
            "Sesuai Bagian III.E, A memakai delapan prediktor sebelum pengodean, yaitu maskapai, jarak, serta pasangan sinus dan kosinus untuk menit lokal, hari dalam minggu dan bulan. B menambah enam nilai cuaca, usia laporan dan tujuh indikator kehilangan. Kontrol coverage_only memakai 16 prediktor. Model A dan ambangnya sama pada semua horizon. B menggunakan model terpisah per horizon. Kalender, label dan identitas baris A dan B sama.",
            "",
            "Identitas lokasi, kepadatan jaringan, rotasi pesawat dan statistik keterlambatan berjalan tidak masuk fitur. Arsip tidak memberikan versi jadwal jaringan atau waktu rilis per kejadian. Riwayat keterlambatan hanya masuk pembanding statistik pada saat pelatihan. Kelompoknya adalah maskapai, bulan dan blok enam jam lokal. Bobot penyusutan setara 100 penerbangan menuju prevalensi partisi fitting. Kelompok baru menerima prevalensi itu. Perubahan cuaca tidak masuk eksperimen utama karena persamaan (4) dan (5) memakai satu laporan.",
            "",
            "## Cakupan cuaca dan seleksi sampel",
            "",
            "Cocok berarti sedikitnya satu elemen lolos pemeriksaan. Lengkap mensyaratkan keenam elemen pada satu laporan. Penyebut setiap baris adalah seluruh partisi utama, kecuali kolom terakhir yang hanya memakai penerbangan dengan laporan lengkap.",
            "",
            "| Horizon | Jeda (menit) | Cocok | Cakupan | Lengkap | Prevalensi jika lengkap |",
            "|---|---:|---:|---:|---:|---:|",
            *wx_lines,
            "",
            f"Pada jeda 30 menit, {number(main_groups['all_leads'].sum())} penerbangan memiliki laporan di ketiga horizon. Memilih hanya laporan lengkap menaikkan prevalensi teramati dibandingkan kohort utama. Embusan angin kosong pada 87,53% observasi mentah. Nilai kosong tidak berarti nol. Simpan kolom indikator dan pelajari median hanya saat fitting.",
            "",
            f"Pada 30 Agustus hingga 1 September 2025, {number(gap['n'].sum()//3)} penerbangan uji K dan U tidak memperoleh cuaca di setiap horizon utama. Semua tetap masuk analisis. Kebijakan QC yang sama berlaku untuk seluruh tahun. Metadata SGU bertentangan, HDN tidak memiliki laporan pada Mei–Juni 2025, dan XWA kehilangan November 2019. Gunakan hitungan fisik 40.051.152 baris GHCNh, bukan inventaris yang lebih rendah 78.282 baris. Sebanyak 35.899.819 waktu stasiun memiliki elemen yang lolos sebelum pemeriksaan lokasi. Berkas batas UTC menyumbang hanya tanggal 31 Desember 2017 dan 1 Januari 2026.",
            "",
            "Audit pembanding mencocokkan identitas stasiun dan menit UTC. IEM memiliki 4.358 pasangan waktu dengan GHCNh yang lolos setidaknya satu elemen. Hanya 515 pasangan menyediakan suhu pada kedua sisi. Konversi memakai (°F − 32) × 5/9, 0,514444 m/s per knot, dan 1,609344 km per mil. Tinggi lapisan awan tidak setara langsung dengan plafon. Audit suhu ISD memakai persepuluhan °C dan menahan timestamp ganda. Riwayat koreksi dan mutu lintas arsip belum setara. Jangan mengisi sumber secara selektif pada tahun uji. Skenario dengan sumber tambahan ditunda sampai ada aturan harmonisasi tervalidasi lintas tahun.",
            "",
            "## Persiapan pelatihan",
            "",
            f"[Partisi utama](data/processed/) terdiri atas {len(primary)} Parquet ({number(summary['primary_bytes'])} byte), dipisahkan menurut partisi, horizon dan bulan. [Partisi tambahan](data/preprocessing/auxiliary/) memakai {number(summary['auxiliary_bytes'])} byte. Gunakan [manifest](DATASET_SPLIT_MANIFEST.csv) dan [kamus fitur](FEATURE_DICTIONARY.xlsx), bukan semua kolom Parquet sebagai prediktor. Akhiran _15 dan _60 menandai sensitivitas. Fungsi pembaca menghitung ulang indikatornya.",
            "",
            "Gunakan `fitting_view('train', 6, 'B', 30)` dari [features.py](scripts/features.py) untuk memperoleh LazyFrame. Pisahkan `y` sebagai label. Gunakan `training_view` untuk proyeksi evaluasi. Jangan mempelajari transformasi pada gabungan partisi. Estimasi median, kategori, skala dan basis spline pada train, lalu ulangi dari awal pada refit. Pertahankan prevalensi alami tanpa bobot kelas. Kalibrasi logistik tanpa bobot memakai Januari–Juni 2023. Validasi memilih ambang global per aturan dengan FPR ≤10%.",
            "",
            f"Pada batas 16 vCPU dan RAM 64 GiB, matriks refit dengan 22 kolom float32 memerlukan sekitar {partitions[-1]['n']*22*4/2**30:.2f} GiB sebelum pengodean, salinan dan struktur model. Jalankan satu pencarian model pada satu waktu. Gunakan batch untuk MLP dan akumulasi per blok untuk spline. Profilkan memori hutan acak 300 pohon dan ekspansi kategori terlebih dahulu. GPU L40S terdeteksi, tetapi kompatibilitas pustaka dan alokasi saat training belum diuji. Tidak ada model yang dilatih.",
            "",
            "## Reproduksi",
            "",
            "Dari akar proyek, jalankan `python3 scripts/preprocess.py` dengan [dependensi](scripts/requirements.txt). Pertahankan arsip, hasil akuisisi dan versi masukan. Jangan menimpa kunci untuk mencoba undian alternatif. [Audit kebocoran](DATA_LEAKAGE_AUDIT.md) menjelaskan batas interpretasi. [Buku kerja](PREPROCESSING_AUDIT.xlsx) memuat jumlah per bulan dan kelompok. Di lembar cuaca, kolom bernama variabel meteorologi menghitung nilai kosong.",
        ],
    )
    save(
        "DATA_LEAKAGE_AUDIT.md",
        [
            "# Audit kebocoran informasi",
            "",
            f"Seluruh {len(check)} berkas pada [manifest](DATASET_SPLIT_MANIFEST.csv) lolos pemeriksaan ulang. Audit utama mencakup {number(n)} identitas dan {number(n*9)} kombinasi penerbangan, horizon dan jeda. Hasil ini berlaku pada simulasi retrospektif, bukan pada riwayat penerimaan pesan aktual.",
            "",
            "## Pemeriksaan yang dijalankan",
            "",
            "| Pemeriksaan | Hasil |",
            "|---|---|",
            "| Kunci dan label | Tidak ada duplikasi kunci normalisasi per bulan. Tanggal layanan bagian dari kunci. Setiap file sesuai dengan himpunan asal, tujuan dan bulan yang dihitung ulang. |",
            "| Perbandingan A dan B | Baris, label dan fitur jadwal sama pada tiga horizon. Kedua konfigurasi memakai proyeksi dari berkas yang sama. |",
            "| Holdout | Nol ujung rute holdout dalam train, refit_bridge, tune, calibration dan validation. Tanpa agregat lalu lintas, pengodean target atau statistik berjalan. |",
            "| Cuaca | Pencarian biner independen berdasarkan stasiun dan menit UTC cocok dengan join mundur, termasuk hasil kosong dan nilai keenam elemen di ketiga jeda. Tidak ada data yang tersedia setelah cutoff menurut asumsi simulasi. |",
            "| Transformasi | Tidak ada fitting, pemilihan model, kalibrasi atau penguncian nilai ambang pada tahap ini. Proyeksi fitting menolak partisi selain train dan refit. |",
            "| Hasil 2025 | Hanya untuk deskripsi dan audit. Tidak ada akses label oleh algoritma pemilihan bandara, fitur cuaca atau aturan evaluasi. |",
            "",
            "## Ketersediaan arsip dan batas klaim",
            "",
            "Pembagian asal dihitung ulang dari empat kolom jadwal BTS 2018 tanpa memuat label ke tabel penentuan volume. Audit akuisisi sebelumnya telah melihat ringkasan label, termasuk tahun 2025. Jangan menyebut penelitian ini sepenuhnya buta terhadap outcome. Urutan undian dan konfigurasi mengikuti manuskrip yang mendahului audit tersebut.",
            "",
            "Untuk jadwal UTC S dan horizon h, cutoff C = S − h jam. Pengamatan O harus memenuhi O + jeda ≤ C dan C − O ≤ 120 menit. Batas inklusif. Jeda 30 menit adalah asumsi, dengan sensitivitas 15 dan 60 menit. Pilihan penerbangan yang belum berangkat pada H−1 berlaku retrospektif dan tidak muncul dalam fitur.",
            "",
            "Last-Modified untuk September 2021, September 2022, Juni 2023 dan September 2024 masing-masing 10 Desember 2021, 2 Desember 2022, 27 September 2023 dan 11 Desember 2024. Semua mendahului awal tahap berikutnya. Namun, 12 berkas 2018 bertanggal revisi April 2023 dan berkas Desember 2019 bertanggal Desember 2022. Last-Modified bukan bukti tanggal publikasi pertama. Versi GHCNh juga dapat memuat koreksi kemudian.",
            "",
            "Perubahan terhadap III.F: analisis utama mempertahankan arsip final dalam simulasi retrospektif. Sebelum menarik kesimpulan, ulangi fitting tanpa 13 bulan yang direvisi setelah batas train, dan tanpa 12 bulan yang direvisi setelah batas refit. Lihat lembar BTS revisions. Sensitivitas ini tidak memulihkan versi jadwal atau laporan cuaca asli. NO-GO untuk klaim simulasi real-time yang terverifikasi.",
            "",
            "## Penggunaan pada tahap berikutnya",
            "",
            "Undian 72 asal mengeluarkan 15.201.920 segmen dari jendela pengembangan. Sebanyak 8.535.753 menyentuh asal holdout, 8.537.081 menyentuh tujuan holdout dan 1.870.914 menyentuh keduanya. Refit menggunakan ulang train dan tune dengan sengaja tanpa menyalin baris. Pemisahan ini menguji transfer ke lokasi mapan yang disisihkan, bukan pengaruh kausal lokasi atau bandara yang baru dibuka.",
            "",
            "Gunakan enam grid dan baseline dalam [konfigurasi](EXPERIMENT_CONFIGURATION.json). Bekukan preprocessing, model, kalibrasi dan ambang sebelum membaca hasil uji untuk penilaian. LightGBM dengan cuaca merupakan model utama. Pilih horizon paling awal yang memenuhi batas simultan recall ≥20% dan FPR ≤12% di U. Angka ini adalah kriteria, bukan hasil. Audit pemakaian data oleh kode training harus diulang saat kode itu tersedia.",
        ],
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
