"""Reconcile the experiment outputs and publish tables, reports and file digests."""

import csv
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version

from analyze import MAIN, PRIMARY, H, SUMMARY, SAMPLES, read_predictions
from calibrate import LOCKED
from experiment import (
    ALG,
    CASES,
    CORE,
    MODELS,
    OUT,
    PRED,
    ROOT,
    RUNS,
    SEED,
    load,
    save,
    checksum,
    require,
    joblib,
    np,
    pl,
)
from run_experiment import audit_lock
from report import tab
from openpyxl import Workbook, load_workbook

BOOK = ROOT / "EXPERIMENT_RESULTS.xlsx"
MANIFEST = ROOT / "FINAL_EXPERIMENT_MANIFEST.json"
FIG = OUT / "figures"
V, K, U = SAMPLES


def table(header, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *[line(r) for r in rows]])


def flatten(r):
    return {
        k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v for k, v in r.items()
    }


def workbook(sheets):
    book = Workbook()
    book.remove(book.active)
    for name, rows in sheets.items():
        tab(book, name, [flatten(r) for r in rows])
        sheet = book[name]
        for col in sheet.iter_cols(min_row=2):
            k = sheet.cell(1, col[0].column).value
            for cell in col:
                if isinstance(cell.value, float):
                    cell.number_format = "0.000000000000" if k == "threshold" else "0.000000"
    book.save(BOOK)
    check = load_workbook(BOOK, read_only=True)
    require(check.sheetnames == list(sheets), "Workbook sheets")
    for name, rows in sheets.items():
        read = list(check[name].values)
        require(len(read) == len(rows) + 1 and list(read[0]) == list(rows[0]), name)
        for r, values in zip(rows, read[1:]):
            for k, v in zip(read[0], values):
                expected = flatten(r)[k]
                require(
                    (
                        np.isclose(v, expected, rtol=1e-13, atol=1e-15)
                        if isinstance(expected, float)
                        else v == expected
                    ),
                    f"{name}: {k}",
                )
    check.close()


def airport_summary(sites):
    result = []
    for split in SAMPLES:
        for tag in PRIMARY:
            rows = [r for r in sites if r["split"] == split and r["tag"] == tag]
            for tier in [None, 0, 1, 2, 3]:
                subset = [r for r in rows if tier is None or r["tier"] == tier]
                if not subset:
                    continue
                entry = dict(
                    split=split,
                    tag=tag,
                    tier="all" if tier is None else tier,
                    airports=len(subset),
                    flights=sum(r["n"] for r in subset),
                )
                for k in ["recall", "fpr"]:
                    values = [r[k] for r in subset if r[k] is not None]
                    entry[k] = float(np.mean(values)) if values else None
                    entry[k + "_undefined"] = len(subset) - len(values)
                result.append(entry)
    return result


def settings(rules):
    grid = [load(path) for path in sorted(RUNS.glob("*_[0-9].json"))]
    require(len(grid) == 154, "Grid count")
    timings = []
    best = []
    for a in ALG + ["LightGBM_vintage"]:
        selected = (
            load(RUNS / f"{a}_best.json") if a != "baseline" else {"A": {"prior_weight": 100}}
        )
        candidates = [r for r in grid if r["model"] == a]
        for variant, params in selected.items():
            scores = [
                r["loss"]
                for r in candidates
                if (r["case"] == "A") == (variant == "A") and r["params"] == params
            ]
            best.append(
                dict(
                    model=a,
                    variant=variant,
                    params=params,
                    mean_tune_loss=float(np.mean(scores)) if scores else None,
                )
            )
        main = [r for tag, r in rules.items() if tag in MAIN and r["model"] == a]
        other = [
            r
            for tag, r in rules.items()
            if tag not in MAIN
            and ("LightGBM_vintage" if r["case"].startswith("vintage") else r["model"]) == a
        ]
        timings.append(
            dict(
                model=a,
                candidates=len(candidates),
                screen_s=sum(r["seconds"] for r in candidates),
                main_refit_s=sum(r["seconds"] for r in main),
                sensitivity_refit_s=sum(r["seconds"] for r in other),
                calibration_validation_s=sum(r["validation_seconds"] for r in main + other),
            )
        )
    return grid, best, timings


def verify(rules, results, stats, xai):
    require(
        len(rules) == 40 and len(stats["bounds"]) == 9 and len(stats["all_intervals"]) == 360,
        "Incomplete analysis",
    )
    inputs = load(OUT / "input_audit.json")
    carriers = joblib.load(MODELS / "LightGBM_A.joblib")[0]["carriers"]
    for split, data in results.items():
        require(
            data["lock"] == checksum(LOCKED) and len(data["metrics"]) == 40, "Analysis mismatch"
        )
        part = next(r for r in inputs["partitions"] if r["split"] == split)
        index = pl.read_parquet(PRED / split / "flights.parquet")
        part["unknown_carrier_n"] = int((~index["carrier"].is_in(carriers)).sum())
        part["unknown_carrier_share"] = part["unknown_carrier_n"] / len(index)
        for metric in data["metrics"]:
            tag = metric["tag"]
            df = read_predictions(split, tag, rules[tag])
            require(
                len(df) == metric["n"] == part["n"]
                and metric["tp"] + metric["fn"] == part["delays"]
                and metric["tn"] + metric["fp"] == part["n"] - part["delays"]
                and metric["tp"] + metric["fp"] == df["alert"].sum(),
                tag,
            )
            for k in ["recall", "fpr", "brier"]:
                value = next(
                    r["estimate"]
                    for r in stats["all_intervals"]
                    if r["tag"] == tag and r["split"] == split and r["metric"] == k
                )
                require(abs(metric[k] - value) < 1e-10, k)
        if split != V:
            ids = None
            for tag in PRIMARY[1:]:
                shap = pl.read_parquet(SUMMARY / f"shap_{split}_{tag}.parquet")
                require(
                    len(shap) == shap["row"].n_unique() == 5000 and shap["row"].max() < len(index),
                    "SHAP sample",
                )
                if ids is not None:
                    require(ids.equals(shap["row"]), "Different SHAP samples")
                ids = shap["row"]
                cols = [c for c in shap.columns if c not in ["row", "raw_logit"]]
                require(
                    np.allclose(
                        shap.select(pl.sum_horizontal(cols)).to_series().to_numpy(),
                        shap["raw_logit"].to_numpy(),
                        atol=1e-7,
                        rtol=0,
                    ),
                    "SHAP sum",
                )
    require(len(xai) == 132, "SHAP summaries")
    return inputs["partitions"]


def publish():
    audit_lock()
    rules = load(LOCKED)["rules"]
    decision = load(OUT / "decision.json")
    leader = decision["validation_leader"]
    results = {s: load(SUMMARY / f"{s}.json") for s in SAMPLES}
    stats = load(SUMMARY / "inference.json")
    xai = load(SUMMARY / "shap.json")
    partitions = verify(rules, results, stats, xai)
    grid, best, timings = settings(rules)
    rows = [r for d in results.values() for r in d["metrics"]]
    metrics = {(r["split"], r["tag"]): r for r in rows}
    main = [
        dict(
            algorithm=a,
            features=variant,
            hours=h,
            **metrics[s, a + "_" + ("A" if variant == "A" else f"B{h}")],
        )
        for s in SAMPLES
        for a in ALG[1:]
        for h in H
        for variant in ["A", "B"]
    ]
    history = [dict(hours=h, **metrics[s, "baseline_A"]) for s in SAMPLES for h in H]
    sites = [r for d in results.values() for r in d["sites"]]
    macro = airport_summary(sites)
    subsets = [r for d in results.values() for r in d["subsets"]]
    thresholds = [
        dict(tag=t, intercept=r["coef"][0], slope=r["coef"][1], **r) for t, r in rules.items()
    ]
    for filename, records in [("BEST_HYPERPARAMETERS", best), ("LOCKED_THRESHOLDS", thresholds)]:
        with (OUT / f"{filename}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(map(flatten, records))
    events = [json.loads(line) for line in (OUT / "events.jsonl").read_text().splitlines()]
    frozen = next(e for e in events if e["event"] == "frozen")
    scored = [e for e in events if e["event"] == "scored"]
    require(
        frozen["sha"] == checksum(LOCKED)
        and {e["tag"] for e in scored} == set(rules)
        and all(e["utc"] > frozen["utc"] for e in scored),
        "Test chronology",
    )
    hardware = {
        "CPU": "Intel Xeon Gold 5418Y, 64 visible threads, 16 vCPU quota",
        "RAM": "64 GiB quota",
        "GPU": "NVIDIA L40S, 46068 MiB physical, 10240 MiB account limit",
        "Initial free storage": "282 GiB",
        "Training B read": "14150176 rows, 0.442 s, warm cache",
        "CatBoost GPU pilot": "200000 development rows, 40 iterations, about 5.10 s",
        "Environment": "Shared host. Timings are not exclusive throughput benchmarks.",
    }

    def supported(block, key="qualifies"):
        candidates = [r["hours"] for r in stats["bounds"] if r["block"] == block and r[key]]
        return f"H-{max(candidates)}" if candidates else "none"

    summary = {
        "Validation leader": leader,
        "Primary model": "LightGBM B, held-out origins",
        "Earliest qualifying lead": supported("7"),
        "Strict 10% ceiling": supported("7", "strict"),
        "Lock UTC": frozen["utc"],
        "Decisions": "p >= threshold. A and history repeat at all leads.",
        "Groups": "V = validation, K = test_seen, U = test_unseen",
        "Scale": "Rates are fractions unless labeled pp or per 1000. PR AUC is average precision.",
        "Missing entries": "Undefined estimates or tests outside the prespecified family.",
    }
    sheets = {
        "Overview": [dict(item=k, value=v) for k, v in summary.items()],
        "Partitions": partitions,
        "Benchmark": [dict(item=k, value=v) for k, v in hardware.items()],
        "Times": timings,
        "Grid": grid,
        "Best": best,
        "Thresholds": thresholds,
        "Main": main,
        "Baseline": history,
        "Validation": results[V]["metrics"],
        "Seen": results[K]["metrics"],
        "Unseen": results[U]["metrics"],
        "Reliability": [r for d in results.values() for r in d["reliability"]],
        "Bounds": stats["bounds"],
        "Intervals": stats["all_intervals"],
        "All contrasts": stats["all_contrasts"],
        "Primary contrasts": stats["contrasts"],
        "Primary intervals": stats["intervals"],
        "Warning changes": stats["decisions"],
        "Refits": [r for r in rows if r["tag"] not in MAIN],
        "Subsets": subsets,
        "Airport macro": macro,
        "Airports": sites,
        "TreeSHAP": xai,
    }
    workbook(sheets)
    reports = {}
    total = sum(r["seconds"] for r in rules.values())
    reports["MODEL_TRAINING"] = f"""# Pelatihan dan audit akhir

Enam algoritma menghasilkan 24 model utama untuk 36 konfigurasi. Setiap algoritma memakai satu model jadwal (A) pada tiga horizon dan tiga model jadwal dengan cuaca (B). Satu pembanding historis dan 15 model sensitivitas LightGBM melengkapi 40 aturan. Berdasarkan recall validasi tertinggi pada FPR maksimal 10%, {leader} menempati urutan pertama. Model primer tetap LightGBM B.

## Populasi dan waktu

{table(["Partisi","Penerbangan","Terlambat","Asal","Pelanggaran pemisahan"],[[r["split"],r["n"],r["delays"],r["origins"],r["violations"]] for r in partitions])}

Pencarian memakai sampel acak tanpa pengembalian dengan seed 2718. Setiap kandidat utama memakai 200.000 baris latih dan 250.000 baris tuning yang sama lintas horizon. Pencarian mencakup 136 kandidat utama dan 18 kandidat tambahan untuk membatasi revisi BTS. Untuk A, kami memilih log loss tuning terkecil. Untuk B, kami memakai rata-rata log loss dengan bobot sama pada tiga horizon. Jika nilainya sama, kandidat pertama dalam urutan kisi menang.

{table(["Model","Fitur","Parameter","Log loss tuning"],[[r["model"],r["variant"],json.dumps(r["params"]),f'{r["mean_tune_loss"]:.6f}' if r["mean_tune_loss"] is not None else "Tidak berlaku"] for r in best])}

Model utama memakai seluruh 18.094.828 baris yang memenuhi syarat untuk pelatihan ulang hingga September 2022. Median, kategori, skala, dan basis spline hanya memakai partisi pelatihan masing-masing. Tidak ada pembobotan kelas. Pembanding historis mengelompokkan maskapai, bulan, dan interval enam jam. Estimasi tiap kelompok menyertakan 100 pengamatan semu pada prevalensi global pelatihan ulang. Kelompok baru memakai prevalensi global tersebut.

## Biaya dan perubahan implementasi

{table(["Model","Pencarian (s)","Pelatihan ulang utama (s)","Sensitivitas (s)","Kalibrasi dan validasi (s)"],[[r["model"],*[round(r[k],2) for k in ("screen_s","main_refit_s","sensitivity_refit_s","calibration_validation_s")]] for r in timings])}

Total durasi pelatihan ulang mencapai {total:.1f} detik jika dijumlahkan. Proses berjalan paralel sehingga jumlah ini berbeda dari waktu nyata. Durasi pelatihan ulang mencakup pembacaan, transformasi, dan penyimpanan. Pencarian mencakup fitting dan prediksi kandidat. Lembar Benchmark memuat hasil uji awal pada mesin bersama dengan kuota 16 vCPU, RAM 64 GiB, dan VRAM 10 GiB. Pembacaan 14.150.176 baris B memerlukan sekitar 0,442 detik saat data tersedia di cache.

Random Forest memakai 48 pohon selama pencarian dan 300 pada pelatihan ulang. Setiap pohon mengambil 120.000 sampel dengan pengembalian dari populasi tahap itu. LightGBM memakai seluruh sampel saat pencarian dan 10% populasi tanpa pengembalian per iterasi saat pelatihan ulang (400 pohon). Perbedaan anggaran dapat memengaruhi urutan model. CatBoost memakai 400 pohon simetris dan maskapai kategorikal. MLP memakai 20 epoch, Adam 0,001, dan batch 1.024. Regresi logistik dan GAM memakai IRLS dengan penalti. Semua model selain CatBoost memakai indikator maskapai jika memerlukan pengodean.

## Integritas dan reproduksi

Seluruh 339 checksum Parquet cocok dengan manifest yang lolos audit temporal. Pemeriksaan kedua ujung penerbangan tidak menemukan bandara cadangan pada pengembangan. Indeks, label, dan waktu jadwal sama di ketiga horizon. Pemeriksaan ulang mencakup 120 berkas prediksi, ambang, koefisien, probabilitas, keputusan, dan jumlah sampel. Rekaman penguncian global bertanggal {frozen["utc"]}. Prediksi uji pertama selesai pada {scored[0]["utc"]} dan yang terakhir pada {scored[-1]["utc"]}.

Jalankan `FLIGHT_THREADS=16 /usr/bin/python3 scripts/run_experiment.py` dari direktori proyek dengan dependensi dalam [experiment_requirements.txt](scripts/experiment_requirements.txt) dan GPU CUDA. Proses melanjutkan checkpoint yang valid. Untuk replikasi baru, gunakan salinan proyek dengan direktori eksperimen kosong. Hasil GPU dapat berbeda sedikit meski seed sama. Gunakan [manifest](FINAL_EXPERIMENT_MANIFEST.json) untuk memeriksa artefak asli. Gabungkan prediksi dengan `flights.parquet` pada kolom `row` di partisi yang sama.

Analisis ini merekonstruksi jadwal arsip dan mengasumsikan jeda laporan. Ketersediaan jadwal saat keputusan dan waktu penerimaan cuaca sebenarnya tidak diketahui. Sampel hanya mencakup penerbangan yang beroperasi dan belum berangkat pada H-1. Hasil tidak mengukur kesiapan operasi langsung.
"""
    reports["THRESHOLD_CALIBRATION"] = f"""# Kalibrasi dan penguncian ambang

Kalibrasi logistik memakai 1.937.788 penerbangan Januari hingga Juni 2023. Untuk setiap aturan, kami membatasi probabilitas mentah pada [0,000001, 0,999999] lalu mempelajari intersep dan kemiringan logit. Seluruh kemiringan positif. Sesuai protokol, regresi isotonik hanya menggambarkan reliabilitas. Kami tidak memilih ulang kalibrator berdasarkan skor uji.

Pada 4.137.708 penerbangan validasi, semua skor sama menerima keputusan yang sama. Peringatan berlaku jika probabilitas mencapai ambang. Kami memaksimalkan recall dengan syarat 10 FP tidak melebihi jumlah negatif, lalu meminimalkan FPR dan memilih ambang tertinggi. Bila tidak ada deteksi yang memenuhi batas, ambang di atas satu meniadakan peringatan. Seluruh 40 aturan memenuhi anggaran. FPR validasi tertinggi mencapai {max(r["fpr"] for r in rules.values()):.8%}.

{table(["Aturan","Ambang","Recall V","FPR V","Brier mentah V","Brier kalibrasi V"],[[t,f'{r["threshold"]:.9f}',f'{r["recall"]:.4%}',f'{r["fpr"]:.6%}',f'{r["brier_raw"]:.6f}',f'{r["brier"]:.6f}'] for t,r in rules.items()])}

Gunakan nilai lengkap dalam [locked.json](experiments/locked.json) untuk klasifikasi. Tabel di atas membulatkan angka. Lembar Reliability memuat jumlah penerbangan tiap desil dengan batas validasi unik. Nilai tepat pada batas masuk kelompok bawah. ECE adalah rata-rata selisih absolut frekuensi dan prediksi per kelompok dengan bobot jumlah penerbangan. Lembar Seen dan Unseen mencantumkan perubahan FPR terhadap 10% dalam poin persentase serta Brier dan log loss sebelum dan sesudah kalibrasi.
"""
    bounds = stats["bounds"]
    paired = [r for r in stats["contrasts"] if r["block"] == "7" and r["split"] == U]
    reports["STATISTICAL_ANALYSIS"] = f"""# Ketidakpastian estimasi

Dengan blok tujuh hari, horizon paling awal yang memenuhi kedua syarat adalah `{supported("7")}`. Dengan blok 14 hari hasilnya `{supported("14")}` dan dengan pengambilan ulang bandara hasilnya `{supported("airport")}`. Jika batas atas FPR harus mencapai paling tinggi 10%, hasil utama menjadi `{supported("7","strict")}`. Nilai `none` berarti tidak ada horizon yang memenuhi syarat.

{table(["Blok","Jam","Recall U","Batas bawah","FPR U","Batas atas","Lolos"],[[r["block"],r["hours"],*[f'{r[k]:.3%}' for k in ("recall","lower","fpr","upper")],r["qualifies"]] for r in bounds])}

Kami mengambil 2.000 sampel bootstrap blok tanggal jadwal UTC yang tumpang tindih dengan pengembalian. Tiap sampel mencakup semua bandara pada tanggal terpilih. K dan U memakai undian tanggal yang sama untuk semua model. Validasi memakai undian terpisah. Analisis bandara mengambil ulang seluruh asal dalam tiap tertil volume 2018, dengan kelompok tersendiri untuk asal tanpa data 2018. Analisis tersebut mengukur sumber ketidakpastian yang berbeda dan tidak menggabungkan kedua dimensi pengelompokan.

Batas satu sisi simultan 95% memakai persentil ke-95 dari maksimum galat bertanda untuk tiga horizon dan dua metrik di U, dengan nilai minimum nol. Kami mengurangi recall dan menambah FPR dengan besaran yang sama. Ambang tetap selama resampling. Interval tidak mencakup variasi akibat pelatihan ulang atau undian baru kelompok cadangan.

## Kontras berpasangan LightGBM di U

{table(["Kontras","Metrik","Selisih (pp)","IK marginal 95% (pp)","p terkoreksi","Tolak nol"],[[r["comparison"],r["metric"],f'{r["delta_pp"]:.3f}',f'{r["low_pp"]:.3f} hingga {r["high_pp"]:.3f}',f'{r["maxT_p"]:.5f}',r["reject"]] for r in paired])}

Setiap selisih memakai urutan kiri dikurangi kanan. Interval persentil bersifat marginal. Keputusan uji memakai persentil ke-95 dari maksimum deviasi absolut terpusat atas sepuluh kontras, tanpa standardisasi. Nilai p memakai koreksi satu tambahan pada pembilang dan penyebut. Kontras lain bersifat eksploratif. K dan U berbagi tanggal, bukan identitas penerbangan. Lembar Warning changes mencatat peringatan yang bertambah dan hilang per kelas.
"""

    def rate(t, s, k):
        return metrics[s, t][k]

    def pair(t, s):
        return f'{rate(t,s,"recall"):.3%} / {rate(t,s,"fpr"):.3%}'

    def diff(t, s, b, u):
        return " / ".join(f"{100*(rate(t,s,k)-rate(b,u,k)):+.3f}" for k in ["recall", "fpr"])

    earliest = next(r for r in bounds if r["block"] == "7" and r["hours"] == 6)
    one = PRIMARY[-1]
    macro_u = next(r for r in macro if r["tag"] == one and r["split"] == U and r["tier"] == "all")

    def change(case, metric):
        return next(
            r["net_per_1000"]
            for r in stats["decisions"]
            if r["split"] == U and r["comparison"] == case and r["metric"] == metric
        )

    def contrast(group, case, metric):
        return next(
            r
            for r in stats["contrasts"]
            if r["block"] == "7"
            and r["split"] == group
            and r["comparison"] == case
            and r["metric"] == metric
        )

    def interval(group, case, metric):
        r = contrast(group, case, metric)
        return f'{r["delta_pp"]:+.2f} poin persentase (IK 95% {r["low_pp"]:+.2f} hingga {r["high_pp"]:+.2f})'

    reports["RQ_ANALYSIS"] = f"""# Hasil pengujian 2025

## RQ5. Ketahanan aturan peringatan

Hasil primer untuk LightGBM B pada bandara cadangan adalah `{supported("7")}`. Keputusan mensyaratkan batas bawah recall minimal 20% dan batas atas FPR maksimal 12% secara simultan. Nilai `none` berarti tidak ada horizon yang memenuhi keduanya. Batas 12% adalah toleransi penelitian, bukan anggaran validasi atau standar industri.

Pada H-6, batas bawah recall mencapai {earliest["lower"]:.2%} dan batas atas FPR mencapai {earliest["upper"]:.2%}. Dari tiga horizon, {sum(r["upper"]>.12 for r in bounds if r["block"]=="7")} melampaui batas atas FPR yang diizinkan. Hasil ini membatasi klaim bahwa aturan yang sama dapat mempertahankan anggaran peringatan palsu pada bandara baru.

{table(["Aturan","Recall / FPR validasi","Recall / FPR K","Recall / FPR U"],[[t,*[pair(t,s) for s in SAMPLES]] for t in PRIMARY])}

K mencakup 4.106.781 penerbangan dari 270 asal yang dikenal. U mencakup 1.523.559 penerbangan dari 66 asal yang aktif di antara 72 bandara cadangan. Proporsi keterlambatan masing-masing mencapai {rate(leader,K,"prevalence"):.3%} dan {rate(leader,U,"prevalence"):.3%}.

## RQ1. Algoritma dan horizon

{leader} mencapai recall validasi tertinggi di antara aturan utama. Tabel memakai urutan recall lalu FPR. Pembanding historis dan A tidak berubah menurut horizon.

{table(["Aturan","Validasi","K","U"],[[t,*[pair(t,s) for s in SAMPLES]] for t in MAIN])}

## RQ2 sampai RQ4. Perubahan recall dan FPR

Semua selisih berikut memakai poin persentase, berurutan untuk recall dan FPR. B menambahkan cuaca ke A pada penerbangan yang sama. K dikurangi validasi membandingkan periode. U dikurangi K membandingkan kelompok bandara pada 2025. Perbedaan maskapai dan rute membatasi interpretasi perbandingan lokasi.

{table(["Jam","Cuaca K","Cuaca U","Temporal K-V","Lokasi U-K"],[[h,diff(t,K,PRIMARY[0],K),diff(t,U,PRIMARY[0],U),diff(t,K,t,V),diff(t,U,t,K)] for h,t in zip(H,PRIMARY[1:])])}

Pada H-1 di U, perubahan recall setelah penambahan cuaca mencapai {interval(U,"B1-A","recall")}. Per 1.000 penerbangan, selisih bersihnya {change("B1-A","recall"):+.2f} deteksi benar dan {change("B1-A","fpr"):+.2f} peringatan palsu. Setelah koreksi untuk sepuluh kontras, {sum(r["reject"] for r in paired if r["comparison"].endswith("-A") and r["metric"]=="recall")} dari tiga perbandingan recall terhadap jadwal saja menolak hipotesis nol. Untuk keputusan menunggu, {sum(r["reject"] for r in paired if not r["comparison"].endswith("-A"))} dari empat kontras menolak hipotesis nol.

Perubahan FPR H-1 di K sejak validasi mencapai {interval("time","B1","fpr")}. Pada tahun uji yang sama, selisih FPR U terhadap K mencapai {interval("site","B1","fpr")}. Jika setiap bandara U mendapat bobot sama, recall H-1 menjadi {macro_u["recall"]:.2%} dan FPR menjadi {macro_u["fpr"]:.2%}. Perbedaan dengan hasil per penerbangan menunjukkan bahwa bandara bertrafik tinggi memengaruhi estimasi gabungan.

## Sensitivitas

{table(["Aturan","Recall / FPR K","Recall / FPR U"],[[t,pair(t,K),pair(t,U)] for t in rules if t not in MAIN])}

Angka terakhir menunjukkan jam sebelum jadwal. Lag15 dan lag60 mengubah jeda pelaporan. Coverage hanya menambahkan usia laporan dan indikator data hilang. No2020_21 mengeluarkan 2020 dan 2021 dari pelatihan ulang. Vintage menyaring arsip BTS dengan revisi setelah batas tahap dan mengulangi pencarian. Skenario lain memakai parameter B utama. Setiap skenario memiliki kalibrasi dan ambang validasi sendiri.

{table(["Kelompok","Subset","n","Recall H-1","FPR H-1"],[[r["split"],r["subset"],r["n"],f'{r["recall"]:.3%}',f'{r["fpr"]:.3%}'] for r in subsets if r["split"]!=V and r["tag"]==PRIMARY[-1] and r["subset"] in ["weather_all","weather_incomplete","outage","outside_outage","shared_destinations"]])}

Weather_all mensyaratkan laporan pada semua horizon, bukan semua variabel lengkap. Outage mencakup tanggal layanan 30 Agustus hingga 1 September 2025. Lembar Subsets juga memuat jendela 29 Agustus hingga 2 September, tujuan bersama, tertil, dan kohort yang masih menunggu pada tiap cutoff. Semua analisis subset mempertahankan ambang. Lembar Airport macro memberi bobot sama untuk setiap asal dengan penyebut yang tersedia. Estimasi utama memberi bobot sama untuk setiap penerbangan.

## Gambar untuk Bagian IV

Gunakan [Gambar 4](experiments/figures/Fig4_transfer.pdf) untuk batas simultan, [Gambar 5](experiments/figures/Fig5_paired.pdf) untuk kontras berpasangan, [Gambar 6](experiments/figures/Fig6_workload.pdf) untuk beban peringatan, dan [Gambar 7](experiments/figures/Fig7_sensitivity.pdf) untuk kalibrasi serta sensitivitas. Simpan kurva diskriminasi, peta panas, dan grafik SHAP sebagai materi pendukung. Sebelum pengiriman, selaraskan Bagian III dengan anggaran pencarian dan pengambilan sampel pohon dalam [laporan pelatihan](MODEL_TRAINING_REPORT.md).
"""
    top = []
    for split in [K, U]:
        for tag in PRIMARY[1:]:
            sub = sorted(
                [r for r in xai if r["tag"] == tag and r["split"] == split],
                key=lambda r: -r["mean_abs_shap"],
            )
            met = [r for r in sub if r["feature"] in CORE]
            flags = [r for r in sub if r["feature"].endswith("_missing")]
            top.append(
                [
                    split,
                    tag,
                    ", ".join(r["feature"] for r in sub[:3]),
                    met[0]["feature"],
                    *[f'{sum(r["mean_abs_shap"] for r in group):.5f}' for group in [met, flags]],
                ]
            )
    reports["XAI_ANALYSIS"] = f"""# Interpretasi LightGBM B

Kami mengambil 5.000 penerbangan secara acak tanpa pengembalian dari K dan 5.000 dari U dengan generator NumPy seed 2718. Ketiga horizon memakai penerbangan yang sama dalam tiap kelompok. TreeSHAP bawaan LightGBM menghitung kontribusi pada skala log odds sebelum kalibrasi. Jumlah kontribusi dan intersep cocok dengan skor mentah dalam toleransi absolut 0,0000001 untuk seluruh 30.000 penjelasan.

{table(["Kelompok","Aturan","Tiga fitur teratas","Cuaca teratas","Jumlah nilai cuaca","Jumlah indikator"],top)}

Peringkat memakai rata-rata nilai absolut kontribusi. Kami menjumlahkan kontribusi bertanda indikator maskapai per penerbangan sebelum menghitung nilai absolut. Dua kolom terakhir menjumlahkan rata-rata absolut enam variabel meteorologis dan tujuh indikator data hilang secara terpisah. Usia laporan merupakan fitur tersendiri. Kontribusi ini tidak menunjukkan efek kausal atau kenaikan recall. Gunakan perbandingan A dan B untuk mengukur perubahan keputusan.

Pada grafik sebar, biru dan merah menandakan nilai masukan rendah dan tinggi setelah imputasi, dengan skala persentil ke-5 hingga ke-95 per fitur. Warna abu-abu menandakan maskapai. Berkas `shap_*.parquet` dalam [direktori analisis](experiments/analysis/) menyimpan kontribusi dan indeks baris sampel.
"""
    paths = [BOOK]
    for name, text in reports.items():
        path = ROOT / f"{name}_REPORT.md"
        path.write_text(text)
        paths.append(path)
    figures = list(FIG.glob("*.pdf"))
    require(
        len(figures) == 12 and all(p.read_bytes().startswith(b"%PDF") for p in figures),
        "Figure inventory",
    )
    paths.extend(
        p
        for p in OUT.rglob("*")
        if p.is_file() and p.suffix in {".pdf", ".csv", ".json", ".jsonl", ".parquet", ".joblib"}
    )
    paths.extend((ROOT / "scripts").glob("*.py"))
    paths.extend((ROOT / "scripts").glob("*requirements.txt"))
    paths.extend(
        ROOT / name
        for name in [
            "EXPERIMENT_CONFIGURATION.json",
            "DATASET_SPLIT_MANIFEST.csv",
            "AIRPORT_HOLDOUT_MANIFEST.csv",
            "DATA_LEAKAGE_AUDIT.md",
            "03_IEEE_Manuscript_Abstract_Sections_I_III.docx",
        ]
    )
    inventory = [
        dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=checksum(p))
        for p in sorted(paths)
    ]
    save(
        MANIFEST,
        dict(
            utc=datetime.now(timezone.utc).isoformat(),
            seed=SEED,
            hardware=hardware,
            python=platform.python_version(),
            packages={
                name: version(name)
                for name in [
                    "scikit-learn",
                    "lightgbm",
                    "catboost",
                    "torch",
                    "triton",
                    "numpy",
                    "scipy",
                    "pandas",
                    "polars",
                    "pyarrow",
                    "openpyxl",
                    "matplotlib",
                    "joblib",
                ]
            },
            decision=decision,
            summary=summary,
            partitions=partitions,
            grid=len(grid),
            rules=len(rules),
            main_configurations=36,
            unique_main=24,
            sensitivity=15,
            baseline=1,
            refit_seconds_sum=total,
            lock_utc=frozen["utc"],
            first_test_completion=scored[0]["utc"],
            last_test_completion=scored[-1]["utc"],
            sheets={k: len(v) for k, v in sheets.items()},
            figures=len(figures),
            files=inventory,
        ),
    )
    print(summary, timings, len(inventory), flush=True)


if __name__ == "__main__":
    publish()
