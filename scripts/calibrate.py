"""Separate chronological calibration, budget validation and locked prediction."""

import argparse
import time
from experiment import (
    ALG,
    CASES,
    LGB,
    MODELS,
    OUT,
    PRED,
    RUNS,
    PLAN,
    P,
    PARTS,
    C,
    ROOT,
    ID,
    SEED,
    baseline_score,
    case_info,
    check_plan,
    checksum,
    dataset,
    encode,
    expit,
    files,
    joblib,
    load,
    logit,
    loss,
    np,
    pl,
    predict,
    progress,
    require,
    save,
    tasks,
)

LOCKED = OUT / "locked.json"
SAMPLES = ["validation", "test_seen", "test_unseen"]


def calibrate(y, q):
    x = logit(np.clip(q, 1e-6, 1 - 1e-6))
    beta = np.array([0.0, 1.0])
    require(np.isfinite(x).all() and y.min() == 0 and y.max() == 1, "Calibration data")
    for _ in range(40):
        p = expit(beta[0] + beta[1] * x)
        w = p * (1 - p)
        h01 = np.dot(w, x)
        g = np.array([(p - y).sum(), np.dot(p - y, x)])
        step = np.linalg.solve([[w.sum(), h01], [h01, np.dot(w, x * x)]], g)
        beta -= step
        if abs(step).max() < 1e-9:
            require(beta[1] > 0, "Nonpositive slope")
            return beta.tolist()
    raise ArithmeticError("Calibration failed")


def apply_cal(q, coef):
    return expit(coef[0] + coef[1] * logit(np.clip(q, 1e-6, 1 - 1e-6)))


def threshold(y, p):
    require(np.isfinite(p).all() and y.min() == 0 and y.max() == 1, "Validation data")
    order = np.argsort(-p, kind="stable")
    s = p[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    pos = int(y.sum())
    neg = len(y) - pos
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    eligible = np.flatnonzero(fp * 10 <= neg)
    if len(eligible) == 0 or tp[eligible[-1]] == 0:
        return float(np.nextafter(1.0, 2.0))
    # Cumulative TP and FP cannot decrease. The first maximizing block wins both ties.
    return float(s[ends[eligible[tp[eligible].argmax()]]])


def raw(alg, model, prep, frame):
    if alg == "baseline":
        return baseline_score(frame, model)
    x = encode(frame, prep, alg == "CatBoost")
    if alg in [LGB, "RandomForest"] and len(x) > 4096:
        from tree_score import tree_predict

        q = tree_predict(model, x, alg == LGB)
        idx = np.random.default_rng(SEED).choice(len(x), 4096, replace=False)
        require(
            np.allclose(predict(alg, model, x[idx]), q[idx], rtol=0, atol=1e-11),
            f"Accelerated tree scores do not match native {alg}",
        )
        return q
    return predict(alg, model, x)


def export(path, y, q, p, t):
    require(
        len(y) == len(q) and np.isfinite(p).all() and np.isfinite(q).all(), "Prediction failure"
    )
    result = pl.DataFrame(
        dict(row=np.arange(len(y), dtype=np.uint32), y=y, raw=q, p=p, alert=p >= t)
    )
    tmp = path.with_suffix(".tmp")
    result.write_parquet(tmp, compression="zstd", compression_level=1)
    tmp.replace(path)


def index(split):
    path = PRED / split / "flights.parquet"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        return
    shared = None
    for h in [6, 3, 1]:
        paths = [ROOT / r["path"] for r in files(split, h)]
        x = (
            pl.scan_parquet(paths, hive_partitioning=False)
            .select(
                *ID,
                "scheduled_utc",
                "y",
                "k_endpoints",
                C("obs_utc").is_not_null().alias(f"weather{h}"),
            )
            .collect()
        )
        if shared is None:
            shared = x
        else:
            require(shared.select(*ID, "y").equals(x.select(*ID, "y")), "Unpaired flights")
            shared = shared.with_columns(x[f"weather{h}"])
    if split in ["validation", "test_seen"]:
        require(shared["k_endpoints"].all(), "Validation differs from V_K; compute separate V_K")
    shared.with_row_index("row").write_parquet(path)


def develop_rule(alg, case):
    tag = f"{alg}_{case}"
    path = RUNS / f"{tag}_rule.json"
    output = PRED / "validation" / f"{tag}.parquet"
    fit = load(RUNS / f"{tag}_fit.json")
    artifact = MODELS / f"{tag}.joblib"
    require(checksum(artifact) == fit["sha256"], tag)
    if path.exists():
        rule = load(path)
        require(rule["sha256"] == fit["sha256"] and checksum(output) == rule["validation_sha"], tag)
        return rule
    start = time.monotonic()
    prep, model = joblib.load(artifact)
    frame = dataset("calibration", case, baseline=alg == "baseline")
    q = raw(alg, model, prep, frame)
    y = frame["y"].to_numpy()
    coef = calibrate(y, q)
    cal_n = len(y)
    frame = dataset("validation", case, baseline=alg == "baseline")
    y = frame["y"].to_numpy()
    q = raw(alg, model, prep, frame)
    p = apply_cal(q, coef)
    t = threshold(y, p)
    alert = p >= t
    fpr = float(alert[y == 0].mean())
    require(fpr <= 0.1, tag)
    export(output, y, q, p, t)
    rule = dict(
        **fit,
        coef=coef,
        cal_n=cal_n,
        val_n=len(y),
        threshold=t,
        recall=float(alert[y == 1].mean()),
        fpr=fpr,
        brier_raw=float(np.mean((q - y) ** 2)),
        brier=float(np.mean((p - y) ** 2)),
        logloss=loss(y, p),
        deciles=np.unique(np.quantile(p, np.arange(1, 10) / 10)).tolist(),
        validation_sha=checksum(output),
        validation_seconds=time.monotonic() - start,
    )
    save(path, rule)
    progress("rule", tag=tag, recall=rule["recall"], fpr=fpr, seconds=rule["validation_seconds"])
    return rule


def freeze(only=None):
    check_plan()
    index("validation")
    rules = {}
    for alg, case in tasks():
        if only and alg not in only:
            continue
        if only and not (RUNS / f"{alg}_{case}_fit.json").exists():
            continue
        rules[f"{alg}_{case}"] = develop_rule(alg, case)
    if only:
        return
    require(len(rules) == 40, "Incomplete rule set")
    record = dict(plan=PLAN, rules=rules, feature_map=P["features"], primary=P["primary"])
    if LOCKED.exists():
        require(load(LOCKED) == record, "Locked rules changed")
    else:
        save(LOCKED, record)
        progress("frozen", sha=checksum(LOCKED))


def evaluate():
    locked = load(LOCKED)
    require(locked["plan"] == PLAN and len(locked["rules"]) == 40, "Missing locks")
    for split in SAMPLES[1:]:
        index(split)
    for tag, r in locked["rules"].items():
        alg, case = r["model"], r["case"]
        path = MODELS / f"{tag}.joblib"
        require(checksum(path) == r["sha256"], "Changed fitted model")
        prep, model = joblib.load(path)
        for split in SAMPLES[1:]:
            result = PRED / split / f"{tag}.parquet"
            done = RUNS / f"{split}_{tag}.json"
            if done.exists():
                require(load(done) == dict(locked=checksum(LOCKED), sha256=checksum(result)), tag)
                continue
            frame = dataset(split, case, baseline=alg == "baseline")
            q = raw(alg, model, prep, frame)
            export(result, frame["y"].to_numpy(), q, apply_cal(q, r["coef"]), r["threshold"])
            save(done, dict(locked=checksum(LOCKED), sha256=checksum(result)))
        progress("scored", tag=tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=ALG)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        evaluate()
    else:
        freeze(args.only)
