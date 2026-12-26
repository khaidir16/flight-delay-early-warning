"""Reproduce the locked LightGBM decisions, flight weighting, and held-out inference."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
CASES = ("A", "B6", "B3", "B1")
REPS = 2000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(file):
    with (ROOT / file).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def checksum(file):
    digest = hashlib.sha256()
    with (ROOT / file).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validation_threshold(y, score):
    order = np.argsort(-score, kind="stable")
    s = score[order]
    ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    tp = y[order].cumsum(dtype=np.int64)[ends]
    fp = ends + 1 - tp
    eligible = np.flatnonzero(10 * fp <= len(y) - int(y.sum()))
    if not len(eligible) or not tp[eligible[-1]]:
        return np.nextafter(1.0, 2.0)
    # The first maximizing block also minimizes FP and maximizes the threshold.
    best = eligible[tp[eligible].argmax()]
    return s[ends[best]]


def replay(group, frame, rules, expected):
    y = frame["y"].to_numpy()
    n = len(y)
    pos = int(y.sum())
    require(0 < pos < n and np.isin(y, [0, 1]).all(), group + ": invalid labels")
    require(np.array_equal(frame["row"].to_numpy(), np.arange(n)), group + ": row mismatch")
    alerts = []
    for case in CASES:
        rule = rules["LightGBM_" + case]
        alpha, slope = rule["coef"]
        q = frame[case].to_numpy()
        require(q.dtype == np.float64 and ((q >= 0) & (q <= 1)).all(), "Invalid raw scores")
        p = expit(alpha + slope * logit(np.clip(q, 1e-6, 1 - 1e-6)))
        threshold = rule["threshold"]
        if group == "V":
            require(validation_threshold(y, p) == threshold, case + ": validation threshold mismatch")
        z = p >= threshold
        alerts.append(z)
        tp = int(y[z].sum())
        fp = int(z.sum()) - tp
        ref = expected[group, case]
        target = tuple(int(ref[k]) for k in ("n", "positive", "tp", "fp"))
        require((n, pos, tp, fp) == target, f"{group} {case}: {tp}/{fp} vs {target}")
        print(f"{group} {case:2} TP={tp} FP={fp} recall={tp/pos:.8%} FPR={fp/(n-pos):.8%}")
        if case == "B1":
            auc = (rankdata(p)[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (n - pos))
            np.testing.assert_allclose(auc, float(ref["auc"]), rtol=0, atol=1e-12)
            print(f"  ROC-AUC={auc:.8f}  alerts/1000={1000*z.mean():.4f}")
    return y, np.column_stack(alerts)


def counts(y, alerts, idx, size):
    totals = []
    for label in (1, 0):
        mask = y == label
        key = idx[mask]
        totals.append(np.column_stack([
            np.bincount(key, minlength=size),
            *(np.bincount(key, weights=z[mask], minlength=size) for z in alerts.T)
        ]))
    return np.stack(totals, axis=-1)


def rates(totals):
    den = totals[..., :1, :]
    require(np.all(den > 0), "Missing class in rate denominator")
    return totals[..., 1:, :] / den


def weights(width, tiers, n):
    if width == "airport":
        rng = np.random.default_rng(2720)
        w = np.zeros((REPS, len(tiers)))
        for tier in np.unique(tiers):
            ids = np.flatnonzero(tiers == tier)
            k = len(ids)
            w[:, ids] = rng.multinomial(k, np.full(k, 1 / k), size=REPS)
        return w
    rng = np.random.default_rng(2718)
    starts = rng.integers(0, n - width + 1, (REPS, (n + width - 1) // width))
    days = (starts[:, :, None] + np.arange(width)).reshape(REPS, -1)[:, :n]
    return np.stack([np.bincount(d, minlength=n) for d in days]).astype(float)


def inference(width, w, totals, decision):
    point = rates(totals.sum(0))
    boot = rates((w @ totals.reshape(len(totals), -1)).reshape(REPS, 5, 2))
    error = (boot[:, 1:] - point[1:]) * [1, -1]
    c = max(0.0, np.quantile(error.max(axis=(1, 2)), .95))
    eligible = []
    bounds = {r["hours"]: r for r in rows("expected_bounds.csv") if r["block"] == str(width)}
    for i, case in enumerate(CASES[1:], 1):
        lower, upper = np.clip(point[i] + [-c, c], 0, 1)
        ref = bounds[case[1]]
        np.testing.assert_allclose([c, lower, upper], [float(ref[k]) for k in
                                   ("critical", "lower", "upper")], rtol=0, atol=1e-12)
        if lower >= decision["recall_lower"] and upper <= decision["fpr_upper"]:
            eligible.append(int(case[1]))
        lo, hi = np.quantile(boot[:, i, 1], [.025, .975])
        print(f"{width} {case} lower R={lower:.6%} upper FPR={upper:.6%} marginal FPR=[{lo:.4%}, {hi:.4%}]")
    print("RQ5:", max(eligible) if eligible else "none supported")
    pairs = [(1, 0), (2, 0), (3, 0), (2, 1), (3, 2)]
    errors = np.stack([boot[:, a] - boot[:, b] - (point[a] - point[b]) for a, b in pairs], axis=1)
    maxima = np.abs(errors).max(axis=(1, 2))
    refs = {(r["comparison"], r["metric"]): r for r in rows("expected_contrasts.csv")
            if r["block"] == str(width)}
    for a, b in pairs:
        for m, metric in enumerate(("recall", "fpr")):
            delta = point[a, m] - point[b, m]
            p = (1 + (maxima >= abs(delta)).sum()) / (REPS + 1)
            name = CASES[a] + "-" + CASES[b]
            ref = refs[name, metric]
            np.testing.assert_allclose([delta * 100, p], [float(ref["delta_pp"]), float(ref["maxT_p"])],
                                       rtol=0, atol=1e-12)
            if name == "B1-A":
                print(f"  {name} {metric} {100*delta:+.5f} pp, adjusted p={p:.8f}")


def held_out(frame, y, alerts, calendar, airports, decision):
    origins, idx = np.unique(frame["origin"].to_numpy(), return_inverse=True)
    tiers = np.array([int(airports[o]["tertile"]) for o in origins])
    by_site = counts(y, alerts, idx, len(origins))
    local = rates(by_site)
    for label, values in [("pooled", rates(by_site.sum(0))), ("equal", local.mean(0)),
                          ("median", np.median(local, axis=0)),
                          ("top", rates(by_site[tiers == 3].sum(0))),
                          ("other", rates(by_site[tiers != 3].sum(0)))]:
        print(label, " ".join(f"{r:.4%}/{f:.4%}" for r, f in values[1:]))
    print("Top origins, flights:", (tiers == 3).sum(), by_site[tiers == 3, 0].sum())
    print("H-1 U origins above 12%:", (local[:, 3, 1] > .12).sum())
    change = (by_site[:, 4].sum(0) - by_site[:, 1].sum(0)) * 1000 / len(y)
    print("Net TP and FP per 1000 for B1-A:", change)
    by_day = counts(y, alerts, np.searchsorted(calendar, frame["utc_day"].to_numpy()), len(calendar))
    for width in (7, 14, "airport"):
        w = weights(width, tiers, len(calendar))
        inference(width, w, by_site if width == "airport" else by_day, decision)


def main():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        require(checksum(path) == digest, "Checksum mismatch: " + path)
    lock = json.loads((ROOT / "locked.json").read_text())
    decision = json.loads((ROOT / "decision.json").read_text())
    require(checksum("locked.json") == decision["lock"], "Lock mismatch")
    expected = {(r["group"], r["case"]): r for r in rows("expected.csv")}
    airports = {int(r["airport_id"]): r for r in rows("airports.csv")}
    active = {}
    days = {}
    for group in ("V", "K", "U"):
        frame = pl.read_parquet(ROOT / (group + ".parquet"))
        active[group] = set(frame["origin"].unique().to_list())
        require(active[group] == {k for k, r in airports.items() if int(r[group+"_flights"])},
                group + ": airport mismatch")
        days[group] = frame["utc_day"].unique().to_numpy()
        y, alerts = replay(group, frame, lock["rules"], expected)
        if group == "U":
            print("Active V/K intersection:", len(active["V"] & active["K"]))
            held_out(frame, y, alerts, np.union1d(days["K"], days["U"]), airports, decision["primary"])
    print("PASS: 9 primary pairs, 3 schedule pairs, 4 validation thresholds, 9 bound pairs and 30 contrasts.")


if __name__ == "__main__":
    main()
