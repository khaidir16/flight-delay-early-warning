"""Resume the development pipeline, verify the lock, and score the two test groups."""

import subprocess
import sys
from pathlib import Path

from experiment import (
    ALG,
    CASES,
    PARTS,
    OUT,
    ROOT,
    MODELS,
    RUNS,
    SEED,
    PLAN,
    P,
    C,
    grid,
    load,
    save,
    pl,
    checksum,
    require,
    files,
    check_plan,
    tasks,
    np,
)
from calibrate import LOCKED
from prepare import DEV, TEST


def inputs():
    check_plan()
    stamp = ROOT / "data/preprocessing/verified.sha256"
    require(
        stamp.read_text().splitlines() == [PLAN["splits"], PLAN["config"]],
        "Invalid preprocessing stamp",
    )
    for r in PARTS:
        require(checksum(ROOT / r["path"]) == r["sha256"], r["path"])
    require(len(PARTS) == 339, "Incomplete split manifest")
    seen = load(ROOT / "data/preprocessing/refit_origins.json")
    held = P["holdout"]
    require(len(set(held)) == 72 and not set(seen).intersection(held), "Airport partition")
    counts = []
    months = set()
    for split in DEV + TEST:
        records = files(split, 6)
        calendar = {r["month"] for r in records}
        if split in DEV:
            require(
                not months.intersection(calendar) and max(calendar) < "2025-01", "Development dates"
            )
            months.update(calendar)
        else:
            require(calendar == {f"2025-{m:02}" for m in range(1, 13)}, "Test calendar")
        frame = pl.scan_parquet([ROOT / r["path"] for r in records], hive_partitioning=False)
        endpoints = C("origin").is_in(held) | C("dest").is_in(held)
        invalid = (
            endpoints
            if split in DEV
            else (
                ~C("origin").is_in(held)
                if split == "test_unseen"
                else ~(C("origin").is_in(seen) & C("dest").is_in(seen))
            )
        )
        row = (
            frame.select(
                pl.len().alias("n"),
                C("y").sum().alias("delays"),
                C("origin").n_unique().alias("origins"),
                invalid.sum().alias("violations"),
                C("service_date")
                .dt.strftime("%Y-%m")
                .is_in(list(calendar))
                .all()
                .alias("calendar_ok"),
            )
            .collect()
            .row(0, named=True)
        )
        require(row["calendar_ok"] and row["violations"] == 0, split)
        for h in P["horizons"]:
            require(
                all(row[k] == sum(int(r[k]) for r in files(split, h)) for k in ("n", "delays")),
                split,
            )
        counts.append(dict(split=split, **row))
    require(sum(r["n"] for r in counts) == 29800664, "Cohort mismatch")
    save(
        OUT / "input_audit.json", dict(partitions=counts, parquet=len(PARTS), stamp=checksum(stamp))
    )


def search_audit():
    for name in ALG[1:] + ["LightGBM_vintage"]:
        vintage = name.endswith("_vintage")
        params = grid(name.split("_")[0])
        best = load(RUNS / f"{name}_best.json")
        for variant in (["B"] if vintage else ["A", "B"]):
            cases = (
                ["A"]
                if variant == "A"
                else [("vintage" if vintage else "B") + str(h) for h in P["horizons"]]
            )
            scores = []
            for i, p in enumerate(params):
                rows = [load(RUNS / f"{name}_{case}_{i}.json") for case in cases]
                for c, r in zip(cases, rows):
                    require(
                        r["case"] == c
                        and r["model"] == name
                        and r["index"] == i
                        and r["params"] == p
                        and r["train_n"] == PLAN["search_n"]
                        and r["tune_n"] == PLAN["tune_n"]
                        and r["seed"] == SEED
                        and np.isfinite(r["loss"]),
                        f"Grid mismatch: {name} {c}",
                    )
                scores.append(np.mean([r["loss"] for r in rows]))
            require(params[int(np.argmin(scores))] == best[variant], name)


def audit_lock():
    search_audit()
    lock = load(LOCKED)
    rules = lock["rules"]
    require(
        lock["plan"] == PLAN
        and lock["primary"] == P["primary"]
        and lock["feature_map"] == P["features"]
        and set(rules) == {a + "_" + c for a, c in tasks()},
        "Lock mismatch",
    )
    main = {}
    for tag, r in rules.items():
        name, case = r["model"], r["case"]
        vintage = case.startswith("vintage")
        expected = (
            {"prior_weight": 100}
            if name == "baseline"
            else load(RUNS / (name + ("_vintage" if vintage else "") + "_best.json"))[
                "A" if case == "A" else "B"
            ]
        )
        train = files("refit", 6)
        if vintage:
            late = {x["month"] for x in P["revision_exceptions"] if x["stage"] == "refit"}
            train = [item for item in train if item["month"] not in late]
        if case.startswith("no2020_21"):
            train = [item for item in train if item["month"][:4] not in ("2020", "2021")]
        require(
            r["fit_n"] == sum(int(v["n"]) for v in train)
            and r["params"] == expected
            and r["seed"] == SEED
            and r["cal_n"] == 1937788
            and r["val_n"] == 4137708
            and 0 <= r["threshold"] <= np.nextafter(1.0, 2.0)
            and r["coef"][1] > 0
            and 0 <= r["fpr"] <= 0.10
            and checksum(MODELS / f"{tag}.joblib") == r["sha256"],
            tag,
        )
        if case in CASES:
            main[tag] = r
    champion = max(main, key=lambda key: (main[key]["recall"], -main[key]["fpr"]))
    decision = dict(
        lock=checksum(LOCKED),
        validation_leader=champion,
        selection="highest validation recall, then lowest FPR, then task order",
        primary=lock["primary"],
    )
    path = OUT / "decision.json"
    if path.exists():
        require(load(path) == decision, "Changed decision")
    else:
        save(path, decision)
    print("Verified lock", decision, flush=True)


def run(script, *args):
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name(script + ".py")), *args], check=True, cwd=ROOT
    )


if __name__ == "__main__":
    inputs()
    run("experiment")
    run("calibrate")
    audit_lock()
    run("calibrate", "--test")
    run("analyze")
    run("figures")
    run("experiment_report")
