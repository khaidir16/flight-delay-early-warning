"""Flight-level metrics and paired, date-block inference for locked warning rules."""

from calibrate import LOCKED, SAMPLES, apply_cal, raw
from experiment import (
    CASES,
    ALG,
    OUT,
    MODELS,
    RUNS,
    PRED,
    SEED,
    ROOT,
    C,
    ID,
    files,
    np,
    pl,
    checksum,
    load,
    save,
    progress,
    joblib,
    dataset,
    loss,
    require,
)
from sklearn.isotonic import IsotonicRegression

SUMMARY = OUT / "analysis"
SUMMARY.mkdir(exist_ok=True)
MAIN = ["baseline_A"] + [a + "_" + v for a in ALG[1:] for v in CASES]
PRIMARY = ["LightGBM_" + v for v in CASES]
H = [6, 3, 1]
REPS = 2000


def divide(a, b):
    return float(a / b) if b else None


def rates(y, z):
    pos = int(y.sum())
    neg = len(y) - pos
    tp = int(np.sum(y & z))
    fp = int(z.sum()) - tp
    tn = neg - fp
    fn = pos - tp
    return dict(
        n=len(y),
        prevalence=divide(pos, len(y)),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        recall=divide(tp, pos),
        fpr=divide(fp, neg),
        precision=divide(tp, tp + fp),
        specificity=divide(tn, neg),
        fnr=divide(fn, pos),
        accuracy=divide(tp + tn, len(y)),
        balanced_accuracy=float((tp / pos + tn / neg) / 2) if pos and neg else None,
        f1=divide(2 * tp, 2 * tp + fp + fn),
        detected_1000=divide(1000 * tp, len(y)),
        false_1000=divide(1000 * fp, len(y)),
    )


def curves(y, p):
    if not len(y) or y.min() == y.max():
        return None, None, {}
    idx = np.argsort(-p, kind="stable")
    s = p[idx]
    ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(y) - 1]
    tp = np.cumsum(y[idx], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    recall = np.r_[0.0, tp / tp[-1]]
    fpr = np.r_[0.0, fp / fp[-1]]
    precision = np.r_[1.0, tp / (ends + 1)]
    area = float(np.trapezoid(recall, fpr))
    ap = float(np.dot(np.diff(recall), precision[1:]))
    sub = np.unique(np.linspace(0, len(tp), 1001).astype(int))
    return (
        area,
        ap,
        dict(fpr=fpr[sub].tolist(), recall=recall[sub].tolist(), precision=precision[sub].tolist()),
    )


def reliability(y, p, bounds):
    idx = np.searchsorted(bounds, p, side="left")
    n = np.bincount(idx)
    a = np.bincount(idx, weights=p)
    b = np.bincount(idx, weights=y)
    return [
        dict(bin=int(i + 1), n=int(n[i]), predicted=float(a[i] / n[i]), observed=float(b[i] / n[i]))
        for i in np.flatnonzero(n)
    ]


def read_predictions(split, tag, rule):
    file = PRED / split / (tag + ".parquet")
    if split == "validation":
        require(checksum(file) == rule["validation_sha"], "Validation predictions changed")
    else:
        require(
            load(RUNS / f"{split}_{tag}.json")
            == dict(locked=checksum(LOCKED), sha256=checksum(file)),
            "Results do not match lock",
        )
    data = pl.read_parquet(file)
    require(np.array_equal(data["row"].to_numpy(), np.arange(len(data))), "Row IDs")
    return data


def compute(split):
    rules = load(LOCKED)["rules"]
    index = pl.read_parquet(PRED / split / "flights.parquet")
    y = index["y"].to_numpy()
    require(np.array_equal(index["row"].to_numpy(), np.arange(len(y))), "Index order")
    for h in H:
        expected = (
            pl.scan_parquet([ROOT / r["path"] for r in files(split, h)], hive_partitioning=False)
            .select(
                *ID,
                "scheduled_utc",
                "y",
                "k_endpoints",
                C("obs_utc").is_not_null().alias(f"weather{h}"),
            )
            .collect()
        )
        require(index.select(expected.columns).equals(expected), "Prediction index mismatch")
    groups = index["origin"].to_numpy()
    airports = pl.read_csv(ROOT / "AIRPORT_HOLDOUT_MANIFEST.csv")
    codes = {r["airport_id"]: r for r in airports.to_dicts()}
    date = index["service_date"].to_numpy()
    in_gap = (date >= np.datetime64("2025-08-29")) & (date <= np.datetime64("2025-09-02"))
    outage = (date >= np.datetime64("2025-08-30")) & (date <= np.datetime64("2025-09-01"))
    utc_days, day = np.unique(index["scheduled_utc"].dt.date().to_numpy(), return_inverse=True)
    daily = {
        "dates": utc_days.astype(str).tolist(),
        "n": np.bincount(day).tolist(),
        "pos": np.bincount(day, weights=y).tolist(),
        "scores": {},
    }
    missing = (
        index.select(~pl.all_horizontal("weather6", "weather3", "weather1")).to_series().to_numpy()
    )
    results = []
    metrics = []
    reliability_rows = []
    traces = {}
    site_rows = []
    shared = None
    if split != "validation":
        other = SAMPLES[2] if split == SAMPLES[1] else SAMPLES[1]
        dest = pl.read_parquet(PRED / other / "flights.parquet", columns=["dest"])
        shared = index["dest"].is_in(dest["dest"].unique().to_list()).to_numpy()
    for tag, r in rules.items():
        data = read_predictions(split, tag, r)
        p = data["p"].to_numpy()
        z = data["alert"].to_numpy()
        q = data["raw"].to_numpy()
        require(np.all((q >= 0) & (q <= 1)) and np.all((p >= 0) & (p <= 1)), "Invalid probability")
        require(
            np.array_equal(y, data["y"].to_numpy()) and np.array_equal(z, p >= r["threshold"]),
            "Label or decision disagreement",
        )
        require(np.allclose(p, apply_cal(q, r["coef"]), rtol=0, atol=1e-14), "Calibration mismatch")
        metric = rates(y, z)
        if split == "validation":
            require(
                metric["fpr"] == r["fpr"] <= 0.10 and metric["recall"] == r["recall"],
                "Validation mismatch",
            )
        daily["scores"][tag] = [
            np.bincount(day, weights=v).tolist() for v in (z & (y == 1), z & (y == 0), (p - y) ** 2)
        ]
        roc, ap, trace = curves(y, p)
        bins = reliability(y, p, r["deciles"])
        ece = sum(a["n"] * abs(a["predicted"] - a["observed"]) for a in bins) / len(y)
        metrics.append(
            dict(
                split=split,
                tag=tag,
                **metric,
                fpr_drift_pp=100 * (metric["fpr"] - 0.1),
                roc_auc=roc,
                pr_auc=ap,
                brier=float(np.mean((y - p) ** 2)),
                raw_brier=float(np.mean((y - q) ** 2)),
                raw_loss=loss(y, q),
                log_loss=loss(y, p),
                ece=ece,
            )
        )
        reliability_rows.extend(dict(split=split, tag=tag, **b) for b in bins)
        if tag in MAIN:
            traces[tag] = trace
        if tag in PRIMARY:
            iso = IsotonicRegression().fit(p, y)
            trace.update(iso_x=iso.X_thresholds_.tolist(), iso_y=iso.y_thresholds_.tolist())
            for name, mask in [("weather_all", ~missing), ("weather_incomplete", missing)]:
                results.append(dict(split=split, tag=tag, subset=name, **rates(y[mask], z[mask])))
            if split != "validation":
                for name, mask in [
                    ("outage_window", in_gap),
                    ("outside_window", ~in_gap),
                    ("outage", outage),
                    ("outside_outage", ~outage),
                    ("shared_destinations", shared),
                ]:
                    results.append(
                        dict(split=split, tag=tag, subset=name, **rates(y[mask], z[mask]))
                    )
                for h in H:
                    if tag not in ("LightGBM_A", f"LightGBM_B{h}"):
                        continue
                    y0, z0 = y, z
                    if h != 1:
                        extra = dataset("own_" + split, f"B{h}")
                        prep, m = joblib.load(MODELS / f"{tag}.joblib")
                        more = (
                            apply_cal(raw("LightGBM", m, prep, extra), r["coef"]) >= r["threshold"]
                        )
                        y0 = np.r_[y, extra["y"].to_numpy()]
                        z0 = np.r_[z, more]
                    results.append(dict(split=split, tag=tag, subset=f"own_H{h}", **rates(y0, z0)))
            site = (
                pl.DataFrame(dict(airport=groups, y=y, z=z))
                .group_by("airport")
                .agg(
                    pl.len().alias("n"),
                    C("y").sum().alias("pos"),
                    C("z").sum().alias("warnings"),
                    (C("z") & C("y").cast(pl.Boolean)).sum().alias("tp"),
                )
            )
            for aid, total, pos, warnings, tp in site.sort("airport").iter_rows():
                r0 = codes[aid]
                site_rows.append(
                    dict(
                        split=split,
                        tag=tag,
                        iata=r0["iata"],
                        airport=aid,
                        tier=r0["tertile"],
                        n=total,
                        pos=pos,
                        tp=tp,
                        fp=warnings - tp,
                        recall=divide(tp, pos),
                        fpr=divide(warnings - tp, total - pos),
                    )
                )
            for tier in range(4):
                ids = [a for a, v in codes.items() if v["tertile"] == tier]
                mask = np.isin(groups, ids)
                if mask.any():
                    results.append(
                        dict(split=split, tag=tag, subset=f"tier_{tier}", **rates(y[mask], z[mask]))
                    )
    save(
        SUMMARY / f"{split}.json",
        dict(
            metrics=metrics,
            reliability=reliability_rows,
            curves=traces,
            sites=site_rows,
            subsets=results,
            daily=daily,
            lock=checksum(LOCKED),
        ),
    )
    progress("metrics", split=split)


def blocks(n, width, seed):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - width + 1, size=(REPS, (n + width - 1) // width))
    draw = (starts[:, :, None] + np.arange(width)).reshape(REPS, -1)[:, :n]
    return np.asarray([np.bincount(x, minlength=n) for x in draw], dtype=float)


def estimates(y, alerts, idx, weights):
    obs = []
    replicas = []
    for cls in (1, 0):
        mask = y == cls
        den = np.bincount(idx[mask], minlength=weights.shape[1])
        counts = np.stack(
            [np.bincount(idx[mask], weights=alert[mask], minlength=len(den)) for alert in alerts],
            axis=1,
        )
        obs.append(counts.sum(0) / den.sum())
        replicas.append((weights @ counts) / (weights @ den)[:, None])
    return np.stack(obs, axis=-1), np.stack(replicas, axis=-1)


def secondary():
    data = [load(SUMMARY / f"{s}.json")["daily"] for s in SAMPLES]
    calendar = np.union1d(data[1]["dates"], data[2]["dates"])
    draws = blocks(len(calendar), 7, SEED)
    summary = []
    comparisons = []
    reps = []
    for j, (split, d) in enumerate(zip(SAMPLES, data)):
        w = (
            draws[:, np.searchsorted(calendar, d["dates"])]
            if j
            else blocks(len(d["n"]), 7, SEED + 1)
        )
        n = np.array(d["n"])
        pos = np.array(d["pos"])
        denom = np.column_stack((pos, n - pos, n))
        sample = w @ denom
        reps.append({})
        for tag, counts in d["scores"].items():
            mat = np.array(counts).T
            rates0 = mat.sum(0) / denom.sum(0)
            boot = (w @ mat) / sample
            reps[j][tag] = rates0, boot
            for m, k in enumerate(("recall", "fpr", "brier")):
                lo, hi = np.quantile(boot[:, m], [0.025, 0.975])
                summary.append(
                    dict(split=split, tag=tag, metric=k, estimate=rates0[m], low=lo, high=hi)
                )

    def compare(name, group, i, a, j, b):
        x, bx = reps[i][a]
        y, by = reps[j][b]
        for m, k in enumerate(("recall", "fpr", "brier")):
            lo, hi = np.quantile(bx[:, m] - by[:, m], [0.025, 0.975])
            comparisons.append(
                dict(
                    contrast=name,
                    group=group,
                    left=a,
                    right=b,
                    metric=k,
                    difference=x[m] - y[m],
                    low=lo,
                    high=hi,
                )
            )

    for tag in data[0]["scores"]:
        compare("time", "K-V", 1, tag, 0, tag)
        compare("site", "U-K", 2, tag, 1, tag)
    for alg in ALG[1:]:
        for j in [1, 2]:
            for a, b in [("B6", "A"), ("B3", "A"), ("B1", "A"), ("B3", "B6"), ("B1", "B3")]:
                compare(
                    "weather" if b == "A" else "waiting",
                    SAMPLES[j],
                    j,
                    alg + "_" + a,
                    j,
                    alg + "_" + b,
                )
    return summary, comparisons


def inference():
    dates = {}
    labels = {}
    alerts = {}
    origins = {}
    for split in SAMPLES:
        x = pl.read_parquet(PRED / split / "flights.parquet")
        dates[split] = x["scheduled_utc"].dt.date().to_numpy()
        origins[split] = x["origin"].to_numpy()
        labels[split] = x["y"].to_numpy()
        alerts[split] = [
            pl.read_parquet(PRED / split / f"{tag}.parquet", columns=["alert"])["alert"].to_numpy()
            for tag in PRIMARY
        ]
    common = np.unique(np.r_[dates["test_seen"], dates["test_unseen"]])
    held = pl.read_csv(ROOT / "AIRPORT_HOLDOUT_MANIFEST.csv")
    intervals = []
    contrasts = []
    bounds = []
    decisions = []
    for width in [7, 14, "airport"]:
        observations = {}
        replicas = {}
        if width != "airport":
            shared = blocks(len(common), width, SEED)
        for j, split in enumerate(SAMPLES):
            if width == "airport":
                val, idx = np.unique(origins[split], return_inverse=True)
                rng = np.random.default_rng(SEED + j)
                tiers = (
                    held.filter(C("airport_id").is_in(val.tolist()))
                    .sort("airport_id")["tertile"]
                    .to_numpy()
                )
                weights = np.zeros((REPS, len(val)))
                for tier in np.unique(tiers):
                    q = np.flatnonzero(tiers == tier)
                    weights[:, q] = rng.multinomial(len(q), np.full(len(q), 1 / len(q)), size=REPS)
            else:
                calendar = common if j else np.unique(dates[split])
                idx = np.searchsorted(calendar, dates[split])
                weights = shared if j else blocks(len(calendar), width, SEED + 1)
            point, boot = estimates(labels[split], alerts[split], idx, weights)
            observations[split] = point
            replicas[split] = boot
            for i, tag in enumerate(PRIMARY):
                for m, k in enumerate(["recall", "fpr"]):
                    lo, hi = np.quantile(boot[:, i, m], [0.025, 0.975])
                    intervals.append(
                        dict(
                            block=str(width),
                            split=split,
                            tag=tag,
                            metric=k,
                            estimate=point[i, m],
                            low=lo,
                            high=hi,
                        )
                    )
            if split == "test_unseen":
                errors = (boot[:, 1:] - point[1:]) * np.array([1, -1])
                critical = max(0.0, float(np.quantile(errors.max(axis=(1, 2)), 0.95)))
                for i, h in enumerate(H, 1):
                    lower = max(0.0, point[i, 0] - critical)
                    upper = min(1.0, point[i, 1] + critical)
                    bounds.append(
                        dict(
                            block=str(width),
                            hours=h,
                            recall=point[i, 0],
                            fpr=point[i, 1],
                            critical=critical,
                            lower=lower,
                            upper=upper,
                            qualifies=bool(lower >= 0.2 and upper <= 0.12),
                            strict=bool(lower >= 0.2 and upper <= 0.10),
                        )
                    )
        pairs = [(1, 0), (2, 0), (3, 0), (2, 1), (3, 2)]
        for split in SAMPLES[1:]:
            p, b = observations[split], replicas[split]
            err = np.stack([(b[:, i] - b[:, j]) - (p[i] - p[j]) for i, j in pairs], axis=1)
            maximum = np.abs(err).max(axis=(1, 2))
            for i, j in pairs:
                for m, k in enumerate(["recall", "fpr"]):
                    delta = p[i, m] - p[j, m]
                    lo, hi = np.quantile(b[:, i, m] - b[:, j, m], [0.025, 0.975])
                    adj = float((1 + (maximum >= abs(delta)).sum()) / (REPS + 1))
                    contrasts.append(
                        dict(
                            block=str(width),
                            split=split,
                            comparison=f"{CASES[i]}-{CASES[j]}",
                            metric=k,
                            delta_pp=100 * delta,
                            low_pp=100 * lo,
                            high_pp=100 * hi,
                            maxT_p=adj if split == "test_unseen" else None,
                            reject=(
                                bool(abs(delta) > np.quantile(maximum, 0.95))
                                if split == "test_unseen"
                                else None
                            ),
                        )
                    )
                    if width == 7:
                        y = labels[split]
                        a = alerts[split][i]
                        b0 = alerts[split][j]
                        g = int(np.sum((y == 1 - m) & a & ~b0))
                        l = int(np.sum((y == 1 - m) & ~a & b0))
                        decisions.append(
                            dict(
                                split=split,
                                comparison=f"{CASES[i]}-{CASES[j]}",
                                metric=k,
                                gained=g,
                                lost=l,
                                net_per_1000=1000 * (g - l) / len(y),
                            )
                        )
        for i, tag in enumerate(CASES):
            for k, s, t in [
                ("time", "test_seen", "validation"),
                ("site", "test_unseen", "test_seen"),
            ]:
                for m, label in enumerate(["recall", "fpr"]):
                    delta = observations[s][i, m] - observations[t][i, m]
                    lo, hi = np.quantile(
                        replicas[s][:, i, m] - replicas[t][:, i, m], [0.025, 0.975]
                    )
                    contrasts.append(
                        dict(
                            block=str(width),
                            split=k,
                            comparison=tag,
                            metric=label,
                            delta_pp=100 * delta,
                            low_pp=100 * lo,
                            high_pp=100 * hi,
                            maxT_p=None,
                            reject=None,
                        )
                    )
    all_intervals, all_contrasts = secondary()
    save(
        SUMMARY / "inference.json",
        dict(
            intervals=intervals,
            contrasts=contrasts,
            bounds=bounds,
            decisions=decisions,
            all_intervals=all_intervals,
            all_contrasts=all_contrasts,
        ),
    )


if __name__ == "__main__":
    for s in SAMPLES:
        compute(s)
    inference()
