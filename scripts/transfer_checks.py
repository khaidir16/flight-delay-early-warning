"""Post hoc spatial refits and a common-period temporal replay. Run from the project root."""

import argparse
from datetime import timedelta

from experiment import (
    C, LGB, MODELS, OUT, P, PRED, checksum, encode, encode_fit, fit_model,
    joblib, load, np, pl, require, save,
)
from calibrate import LOCKED, apply_cal, calibrate, raw, threshold
from features import calendar, mask, select_reports, verify_times, window
from prepare import HOLD, HOURS, ID, MONTHS, REFIT, WORK, phase

RESULT = OUT / "transfer_v11"
FEATURES = P["features"]["B"]
SEEDS = (2719, 2720)


def draw(seed):
    airports = pl.read_csv(HOLD)
    rng = np.random.Generator(np.random.PCG64(seed))
    held = []
    for tier in (1, 2, 3):
        ids = airports.filter(C("tertile") == tier)["airport_id"].sort().to_numpy()
        held.extend(rng.permutation(ids)[:24].tolist())
    require(len(set(held)) == 72, "Airport draw")
    return sorted(held)


def cohort(months, h, held, test):
    frames = []
    for year in sorted({m[:4] for m in months}):
        reports = window(int(year))
        for m in (m for m in months if m.startswith(year)):
            x = pl.read_parquet(WORK / "cohort" / f"{m}.parquet")
            u = C("origin").is_in(held)
            keep = u if test else ~u & ~C("dest").is_in(held)
            x = x.filter(C("early_delay").is_null() & keep)
            require(x.height and x["scheduled_utc"].is_sorted(), m)
            x = calendar(x).with_columns(
                (C("scheduled_utc") - timedelta(hours=h)).alias("cutoff_utc")
            )
            obs = reports.filter(C("obs").is_between(
                x["cutoff_utc"].min() - timedelta(minutes=120), x["cutoff_utc"].max()
            )).with_columns(C("obs").shift(-1).over("station").alias("next_obs"))
            x = x.hstack(mask(select_reports(x, obs, 30)))
            verify_times(x, 30)
            frames.append(x.select(*FEATURES, "y", *[k for k in ID if k != "carrier"],
                                   C("scheduled_utc").dt.date().alias("utc_day")))
    frame = pl.concat(frames)
    if not test:
        require(not set(held).intersection(frame["origin"].unique().to_list()), "Origin overlap")
        require(not set(held).intersection(frame["dest"].unique().to_list()), "Destination overlap")
    return frame


def scores(frame, model, prep, coef):
    q = raw(LGB, model, prep, frame.select(*FEATURES, "y"))
    return apply_cal(q, coef)


def counts(frame, prob, t):
    y = frame["y"].to_numpy()
    hit = prob >= t
    tp, fp = int(hit[y == 1].sum()), int(hit[y == 0].sum())
    pos = int(y.sum())
    return dict(n=len(y), origins=frame["origin"].n_unique(), positive=pos, tp=tp, fp=fp,
                recall=tp / pos, fpr=fp / (len(y) - pos))


def spatial(seed, h, rule):
    held = draw(seed)
    tag = f"{seed}_B{h}"
    print("Building", tag, flush=True)
    train = cohort([m for m in MONTHS if phase(m) in REFIT], h, held, False)
    train = train.select(*FEATURES, "y")
    prep = encode_fit(train)
    n = len(train)
    print("Fitting", seed, n, flush=True)
    model = fit_model(LGB, encode(train, prep), train["y"].to_numpy(), rule["params"], False)
    del train
    cal = cohort([m for m in MONTHS if phase(m) == "calibration"], h, held, False)
    coef = calibrate(cal["y"].to_numpy(), raw(LGB, model, prep, cal.select(*FEATURES, "y")))
    val = cohort([m for m in MONTHS if phase(m) == "validation"], h, held, False)
    prob = scores(val, model, prep, coef)
    t = threshold(val["y"].to_numpy(), prob)
    v = counts(val, prob, t)
    require(v["fpr"] <= .10, "Validation ceiling")
    record = dict(seed=seed, held=held, fit_n=n, calibration_n=len(cal), coef=coef,
                  threshold=t, validation=v, params=rule["params"], prep=prep)
    save(RESULT / f"rule_{tag}.json", record)
    model.save_model(str(RESULT / f"model_{tag}.txt"))
    test = cohort([m for m in MONTHS if phase(m) == "test"], h, held, True)
    scores_u = scores(test, model, prep, coef)
    result = counts(test, scores_u, t)
    save(RESULT / f"test_{tag}.json", result)
    print(tag, result, flush=True)
    return test.select(*ID, "utc_day", "y").with_columns(pl.Series(f"B{h}", scores_u))


def temporal(rules):
    held = draw(2718)
    rows = []
    for h in HOURS:
        tag = f"LightGBM_B{h}"
        rule = rules[tag]
        file = MODELS / f"{tag}.joblib"
        require(checksum(file) == rule["sha256"], tag)
        prep, model = joblib.load(file)
        val = cohort(["2023-10", "2023-11", "2023-12"], h, held, False)
        p = scores(val, model, prep, rule["coef"])
        t = threshold(val["y"].to_numpy(), p)
        v = counts(val, p, t)
        require(v["fpr"] <= .10 and v["n"] < rule["val_n"], "Temporal validation")
        save(RESULT / f"early_B{h}.json", dict(threshold=t, validation=v, model=rule["sha256"]))
        for year in [2024, 2025]:
            test = cohort([f"{year}-{m:02}" for m in range(4, 13)], h, held, True)
            p = scores(test, model, prep, rule["coef"])
            if year == 2025:
                source = PRED / "test_unseen"
                idx = pl.read_parquet(source / "flights.parquet")
                original = pl.read_parquet(source / f"{tag}.parquet")
                require(original.select("row", "y").equals(idx.select("row", "y")), "Rows")
                subset = idx.with_columns(original["p"]).filter(C("service_date").dt.month() >= 4)
                require(subset.select(*ID, "y").equals(test.select(*ID, "y")), "Flight keys")
                np.testing.assert_allclose(p, subset["p"].to_numpy(), rtol=0, atol=1e-11)
            test.select("origin", "y").with_columns(pl.Series("p", p)).write_parquet(
                RESULT / f"U_{year}_B{h}.parquet"
            )
            rows.append(dict(hours=h, year=year, threshold=t, **counts(test, p, t)))
            print(rows[-1], flush=True)
    pl.DataFrame(rows).write_csv(RESULT / "temporal.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["temporal", "spatial"])
    args = parser.parse_args()
    RESULT.mkdir(exist_ok=True)
    require(checksum(LOCKED) == load(OUT / "decision.json")["lock"], "Primary lock changed")
    require(draw(2718) == sorted(P["holdout"]), "Reference draw mismatch")
    rules = load(LOCKED)["rules"]
    if args.check == "temporal":
        temporal(rules)
    else:
        for seed in SEEDS:
            joined = spatial(seed, 6, rules["LightGBM_B6"])
            for h in (3, 1):
                other = spatial(seed, h, rules[f"LightGBM_B{h}"])
                keys = [*ID, "utc_day", "y"]
                require(joined.select(keys).equals(other.select(keys)), "Unpaired refit scores")
                joined = joined.with_columns(other[f"B{h}"])
            joined.select("origin", "utc_day", "y", "B6", "B3", "B1").write_parquet(
                RESULT / f"spatial_{seed}.parquet"
            )
