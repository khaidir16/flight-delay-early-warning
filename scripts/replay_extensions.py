"""Run at the root of supplement 11 with the original replay dependencies."""

import csv
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit

from primary.replay import counts, require, rows, validation_threshold, weights

ROOT = Path(__file__).resolve().parent
PRIMARY = ROOT / "primary"
S5 = ROOT / "S5"


def write(name, records):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def analysis():
    data = pl.read_parquet(PRIMARY / "U.parquet")
    rules = json.loads((PRIMARY / "locked.json").read_text())["rules"]
    airports = {int(a["airport_id"]): a for a in rows("airports.csv")}
    origins, idx = np.unique(data["origin"].to_numpy(), return_inverse=True)
    calendar = np.union1d(data["utc_day"].to_numpy(),
                          pl.read_parquet(PRIMARY / "K.parquet", columns=["utc_day"])["utc_day"].to_numpy())
    day = np.searchsorted(calendar, data["utc_day"].to_numpy())
    y = data["y"].to_numpy()
    alerts = []
    expected = {r["case"]: r for r in rows("expected.csv") if r["group"] == "U"}
    for case in ["A", "B6", "B3", "B1"]:
        rule = rules["LightGBM_" + case]
        alpha, beta = rule["coef"]
        p = expit(alpha + beta * logit(np.clip(data[case].to_numpy(), 1e-6, 1 - 1e-6)))
        z = p >= rule["threshold"]
        ref = expected[case]
        require((z[y == 1].sum(), z[y == 0].sum()) == (int(ref["tp"]), int(ref["fp"])), case)
        alerts.append(z)
    sites = counts(y, np.column_stack(alerts), idx, len(origins)).astype(np.int64)
    daily = counts(y, np.column_stack(alerts), day, len(calendar))
    boot = (weights(7, None, len(calendar)) @ daily.reshape(len(calendar), -1)).reshape(-1, 5, 2)
    point = daily.sum(axis=0)
    require(np.array_equal(sites.sum(axis=0), point), "Aggregation mismatch")
    local, costs, flags = [], [], []
    for j, h in enumerate((6, 3, 1), 2):
        pos, neg = sites[:, 0, :].T
        require(np.all((pos > 0) & (neg > 0)), "Undefined airport rate")
        tp, fp = sites[:, j, :].T
        ok = (5 * tp >= pos) & (25 * fp <= 3 * neg)
        flags.append(ok)
        for i, origin in enumerate(origins):
            a = airports[origin]
            local.append(dict(hours=h, origin=origin, iata=a["iata"], tier=a["tertile"],
                              positive=pos[i], negative=neg[i], tp=tp[i], fp=fp[i],
                              recall=tp[i]/pos[i], fpr=fp[i]/neg[i], point_only=int(ok[i])))
        dtp, dfp = point[j] - point[1]
        bt, bf = (boot[:, j] - boot[:, 1]).T
        require(dtp > 0, "Undefined break-even comparison")
        print("H", h, "joint point count", ok.sum(), "break-even", dfp / dtp)
        for ratio in (.5, 1., 2., 5.):
            delta = 1000 * (dfp - ratio * dtp) / len(data)
            dist = 1000 * (bf - ratio * bt) / boot[:, 0].sum(axis=1)
            low, high = np.quantile(dist, [.025, .975])
            costs.append(dict(hours=h, miss_to_false_alarm=ratio, break_even=dfp/dtp,
                              delta_per_1000=delta, lower=low, upper=high))
            print(h, ratio, np.round([delta, low, high], 4))
    print("All leads:", np.all(flags, axis=0).sum(), "No lead:", (~np.any(flags, axis=0)).sum())
    write("origins.csv", local)
    write("costs.csv", costs)


def verify_test(d, column, threshold, ref, held, file):
    require(d["origin"].n_unique() == int(ref["origins"]) and
            set(d["origin"].unique().to_list()) <= set(held), file)
    p, y = d[column].to_numpy(), d["y"].to_numpy()
    require(np.all((p >= 0) & (p <= 1)) and np.isin(y, [0, 1]).all(), file)
    z = p >= threshold
    require((len(y), y.sum(), z[y == 1].sum(), z[y == 0].sum()) ==
            tuple(int(ref[k]) for k in ("n", "positive", "tp", "fp")), file)
    np.testing.assert_allclose([z[y == 1].mean(), z[y == 0].mean()],
                               [float(ref["recall"]), float(ref["fpr"])], rtol=0, atol=1e-12)
    return z


def spatial_bounds(seed):
    data = pl.read_parquet(S5 / f"spatial_{seed}.parquet")
    high = [int(r["airport_id"]) for r in rows("airports.csv") if r["tertile"] == "3"]
    top_share = data["origin"].is_in(high).mean()
    days, idx = np.unique(data["utc_day"].to_numpy(), return_inverse=True)
    require(np.all(np.diff(days) == np.timedelta64(1, "D")), "Nonconsecutive test calendar")
    alerts = []
    records = []
    for h in (6, 3, 1):
        tag = f"{seed}_B{h}"
        rule = json.loads((S5 / f"rule_{tag}.json").read_text())
        ref = json.loads((S5 / f"test_{tag}.json").read_text())
        require(rule["validation"]["fpr"] <= .10 and len(set(rule["held"])) == 72, tag)
        alerts.append(verify_test(data, f"B{h}", rule["threshold"], ref, rule["held"], tag))
        records.append(dict(seed=seed, hours=h, threshold=rule["threshold"], top_share=top_share, **ref))
    daily = counts(data["y"].to_numpy(), np.column_stack(alerts), idx, len(days))
    boot = (weights(7, None, len(days)) @ daily.reshape(len(days), -1)).reshape(-1, 4, 2)
    totals = daily.sum(axis=0)
    point = totals[1:] / totals[0]
    deviation = (boot[:, 1:] / boot[:, :1] - point) * [1, -1]
    margin = max(0., np.quantile(deviation.max(axis=(1, 2)), .95))
    for row, (recall, fpr) in zip(records, point):
        lower, upper = max(0., recall - margin), min(1., fpr + margin)
        row.update(days=len(days), recall_lower=lower, fpr_upper=upper,
                   within_draw=int(lower >= .20 and upper <= .12))
        print(seed, row["hours"], "lower recall, upper FPR", lower, upper)
    return records


def verify_extensions():
    held = [int(r["airport_id"]) for r in rows("airports.csv") if r["holdout"] == "1"]
    lock = json.loads((PRIMARY / "locked.json").read_text())["rules"]
    # The primary validation rows are concatenated by local service month, not UTC date.
    n = sum(int(r["n"]) for r in rows("DATASET_SPLIT_MANIFEST.csv")
            if r["split"] == "validation" and r["month"] <= "2023-12" and r["hours"] == "6")
    val = pl.read_parquet(PRIMARY / "V.parquet", n_rows=n)
    for tag in ("B6", "B3", "B1"):
        rule = json.loads((S5 / f"early_{tag}.json").read_text())
        original = lock["LightGBM_" + tag]
        require(n == rule["validation"]["n"] and original["sha256"] == rule["model"], tag)
        a, b = original["coef"]
        p = expit(a + b * logit(np.clip(val[tag].to_numpy(), 1e-6, 1 - 1e-6)))
        require(validation_threshold(val["y"].to_numpy(), p) == rule["threshold"], tag)
    with (S5 / "temporal.csv").open() as f:
        records = list(csv.DictReader(f))
    require(len(records) == 6 and {(int(r["year"]), int(r["hours"])) for r in records} ==
            {(y, h) for y in [2024, 2025] for h in [6, 3, 1]}, "Missing temporal comparison")
    matched = []
    for r in records:
        tag = "B" + r["hours"]
        rule = json.loads((S5 / f"early_{tag}.json").read_text())
        require(rule["validation"]["fpr"] <= .10 and float(r["threshold"]) == rule["threshold"], tag)
        test = pl.read_parquet(S5 / f"U_{r['year']}_{tag}.parquet")
        verify_test(test, "p", rule["threshold"], r, held, tag)
        if r["year"] == "2025":
            t = lock["LightGBM_" + tag]["threshold"]
            z = test["p"].to_numpy() >= t
            y = test["y"].to_numpy()
            matched.append(dict(hours=r["hours"], n=len(y), threshold=t, positive=int(y.sum()),
                                tp=int(z[y == 1].sum()), fp=int(z[y == 0].sum()),
                                recall=z[y == 1].mean(), fpr=z[y == 0].mean()))
    write("matched_2025.csv", matched)
    write("spatial.csv", spatial_bounds(2719) + spatial_bounds(2720))
    print("PASS: six temporal and six spatial test comparisons")


if __name__ == "__main__":
    verify_extensions()
    analysis()
