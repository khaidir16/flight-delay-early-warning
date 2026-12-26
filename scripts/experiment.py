"""Development-only search, refitting and checkpoint management."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("POLARS_MAX_THREADS", "6")

import csv
import itertools
import json
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
from scipy.special import expit, logit

from features import fitting_view, training_view, require, lock, mask
from prepare import (
    ROOT,
    CONFIG,
    SPLITS,
    HOURS,
    ID,
    REFIT,
    CORE,
    F,
    MASKS,
    W,
    C,
    SEED,
    checksum,
    np,
    pl,
)

P = lock()
OUT = ROOT / "experiments"
MODELS = OUT / "models"
RUNS = OUT / "checkpoints"
PRED = OUT / "predictions"
for folder in [MODELS, RUNS, PRED]:
    folder.mkdir(parents=True, exist_ok=True)
with SPLITS.open() as file:
    PARTS = list(csv.DictReader(file))
ALG = list(P["models"])
CASES = ["A", "B6", "B3", "B1"]
SENS = ["lag15", "lag60", "coverage", "no2020_21", "vintage"]
LGB = "LightGBM"
CPU = int(os.environ.get("FLIGHT_THREADS", "16"))
SEARCH_N = 200000
TUNE_N = 250000
PLAN = dict(
    seed=SEED,
    search_n=SEARCH_N,
    tune_n=TUNE_N,
    search_sampling="uniform without replacement, same indices across variants",
    refit="all eligible rows",
    calibration="logistic intercept and positive slope",
    LightGBM="400 trees, 10% row subsample without replacement per tree at refit",
    RandomForest="48 trees during screening, 300 at refit, 120000 bootstrap draws/tree",
    sensitivity="reuse selected primary settings, train anew; vintage also retunes excluding late train revisions",
    CatBoost="GPU, single device, categorical carrier",
    GAM="cubic B-splines, penalized second differences",
    benchmark="dev only, no test model selection",
    config=checksum(CONFIG),
    splits=checksum(SPLITS),
)


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text())


def progress(name, **values):
    line = dict(utc=datetime.now(timezone.utc).isoformat(), event=name, **values)
    with (OUT / "events.jsonl").open("a") as f:
        f.write(json.dumps(line) + "\n")
    print(line, flush=True)


def check_plan():
    path = OUT / "design.json"
    if path.exists():
        require(load(path) == PLAN, "Experiment settings changed")
    else:
        save(path, PLAN)


def grid(alg):
    params = P["models"][alg]
    keys = [k for k, v in params.items() if isinstance(v, list)]
    return [dict(zip(keys, vals)) for vals in itertools.product(*[params[k] for k in keys])]


def case_info(case):
    return (
        6 if case == "A" else int(case[-1]),
        "A" if case == "A" else "coverage_only" if case.startswith("coverage") else "B",
        15 if case.startswith("lag15") else 60 if case.startswith("lag60") else 30,
    )


def files(split, h):
    stages = REFIT if split == "refit" else [split]
    return [r for r in PARTS if r["split"] in stages and int(r["hours"]) == h]


def dataset(split, case, limit=None, baseline=False):
    h, variant, lag = case_info(case)
    fit = split in ("train", "refit")
    if split.startswith("test") or split.startswith("own_"):
        require((OUT / "locked.json").exists(), "Test blocked until all rules are locked")
    special = fit and case.startswith(("vintage", "no2020_21"))
    if baseline or special or split.startswith("own_"):
        records = files(split, h)
        if special:
            late = {r["month"] for r in P["revision_exceptions"] if r["stage"] == split}
            records = [
                r
                for r in records
                if (
                    r["month"] not in late
                    if case.startswith("vintage")
                    else r["month"][:4] not in ("2020", "2021")
                )
            ]
        x = pl.scan_parquet([ROOT / r["path"] for r in records], hive_partitioning=False)
        if lag != 30:
            x = mask(x.with_columns([C(f"{k}_{lag}").alias(k) for k in [*CORE, "age_min"]]))
        x = (
            x.select(
                "carrier",
                C("service_date").dt.month().alias("month"),
                (C("minute") // 360).alias("band"),
                "y",
            )
            if baseline
            else x.select(*P["features"][variant], "y")
        )
    else:
        x = (fitting_view if fit else training_view)(split, h, variant, lag)
    frame = x.collect()
    if limit:
        require(split in ("train", "tune"), "No outcome partition sampling")
        frame = frame.sample(n=limit, seed=SEED)
    return frame


def encode_fit(frame):
    cols = [
        k for k in frame.columns if k not in ("carrier", "y") and frame[k].null_count() < len(frame)
    ]
    return dict(
        cols=cols,
        medians={k: float(frame[k].median()) for k in cols if k not in MASKS},
        carriers=frame["carrier"].unique().sort().to_list(),
    )


def encode(frame, prep, cat=False):
    cols = prep["cols"]
    data = frame.select([C(k).cast(pl.Float32).fill_null(prep["medians"].get(k, 0)) for k in cols])
    if cat:
        return data.with_columns(frame["carrier"].alias("carrier")).to_pandas()
    data = data.with_columns(
        [(frame["carrier"] == c).cast(pl.Float32).alias(f"carrier_{c}") for c in prep["carriers"]],
    )
    data = data.with_columns(
        (~frame["carrier"].is_in(prep["carriers"])).cast(pl.Float32).alias("unknown")
    )
    return data.to_numpy(order="fortran")


def fit_model(alg, x, y, params, search):
    if alg == LGB:
        model = lgb.LGBMClassifier(
            **params,
            n_estimators=400,
            min_child_samples=100,
            random_state=SEED,
            n_jobs=CPU,
            verbosity=-1,
            force_col_wise=True,
            deterministic=True,
            subsample=1.0 if search else 0.1,
            subsample_freq=0 if search else 1,
        )
        return model.fit(x, y).booster_
    from learners import fit

    return fit(alg, x, y, params, search)


def predict(alg, model, x):
    if alg == LGB:
        return model.predict(x, num_threads=CPU)
    from learners import score

    return score(alg, model, x)


def loss(y, p):
    q = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    return float(-np.mean(np.where(y, np.log(q), np.log1p(-q))))


def search(alg, vintage=False):
    tag = alg + ("_vintage" if vintage else "")
    best = RUNS / f"{tag}_best.json"
    if best.exists():
        return load(best)
    results = []
    for case in (["vintage6", "vintage3", "vintage1"] if vintage else CASES):
        train = dataset("train", case, SEARCH_N)
        tune = dataset("tune", case, TUNE_N)
        prep = encode_fit(train)
        x = encode(train, prep, alg == "CatBoost")
        z = encode(tune, prep, alg == "CatBoost")
        y = train["y"].to_numpy()
        for i, params in enumerate(grid(alg)):
            file = RUNS / f"{tag}_{case}_{i}.json"
            if not file.exists():
                t = time.monotonic()
                model = fit_model(alg, x, y, params, True)
                elapsed = time.monotonic() - t
                pred = predict(alg, model, z)
                val = loss(tune["y"].to_numpy(), pred)
                save(
                    file,
                    dict(
                        model=tag,
                        case=case,
                        index=i,
                        params=params,
                        train_n=len(train),
                        tune_n=len(tune),
                        loss=val,
                        fit_seconds=elapsed,
                        seconds=time.monotonic() - t,
                        seed=SEED,
                    ),
                )
                del model
            results.append(load(file))
        progress("screen", model=tag, case=case)
    winners = {}
    for variant in (["B"] if vintage else ["A", "B"]):
        scores = [
            np.mean(
                [
                    r["loss"]
                    for r in results
                    if r["index"] == i and (r["case"] == "A") == (variant == "A")
                ]
            )
            for i in range(len(grid(alg)))
        ]
        winners[variant] = grid(alg)[int(np.argmin(scores))]
    save(best, winners)
    progress("best", model=tag, settings=winners)
    return winners


def baseline_fit(frame):
    prior = float(frame["y"].mean())
    keys = ["carrier", "month", "band"]
    stats = frame.group_by(keys).agg(
        ((C("y").sum() + 100 * prior) / (pl.len() + 100)).alias("risk")
    )
    return prior, stats


def baseline_score(frame, model):
    prior, stats = model
    return (
        frame.join(
            stats,
            on=["carrier", "month", "band"],
            how="left",
            validate="m:1",
            maintain_order="left",
        )["risk"]
        .fill_null(prior)
        .to_numpy()
    )


def refit(alg, case, params):
    tag = alg + "_" + case
    path = MODELS / (tag + ".joblib")
    rec = RUNS / (tag + "_fit.json")
    if rec.exists():
        require(checksum(path) == load(rec)["sha256"] and load(rec)["params"] == params, tag)
        return
    t = time.monotonic()
    train = dataset("refit", case, baseline=alg == "baseline")
    n = len(train)
    if alg == "baseline":
        prep = None
        model = baseline_fit(train)
    else:
        prep = encode_fit(train)
        x = encode(train, prep, alg == "CatBoost")
        y = train["y"].to_numpy()
        del train
        model = fit_model(alg, x, y, params, False)
    tmp = path.with_suffix(".tmp")
    joblib.dump((prep, model), tmp)
    tmp.replace(path)
    record = dict(
        model=alg,
        case=case,
        params=params,
        fit_n=n,
        seconds=time.monotonic() - t,
        seed=SEED,
        sha256=checksum(path),
    )
    save(rec, record)
    progress("fit", **record)


def tasks():
    yield "baseline", "A"
    for alg in ALG[1:]:
        for case in CASES:
            yield alg, case
    for name in SENS:
        for h in HOURS:
            yield LGB, name + str(h)


def develop(alg):
    check_plan()
    if alg == "baseline":
        refit(alg, "A", {"prior_weight": 100})
        return
    best = search(alg)
    for case in CASES:
        refit(alg, case, best[case[0]])
    if alg == LGB:
        for scenario in SENS:
            params = search(alg, True)["B"] if scenario == "vintage" else best["B"]
            for h in HOURS:
                refit(alg, scenario + str(h), params)


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:] or ALG:
        develop(name)
