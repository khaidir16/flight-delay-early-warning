"""Vector figures and matched TreeSHAP summaries for the locked analysis."""

from analyze import PRIMARY, H, SUMMARY, SAMPLES
from calibrate import LOCKED
from experiment import (
    ALG,
    CASES,
    MODELS,
    OUT,
    PRED,
    SEED,
    load,
    save,
    encode,
    joblib,
    dataset,
    require,
    checksum,
    np,
    pl,
)
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt

FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.grid": True,
        "grid.alpha": 0.2,
        "axes.axisbelow": True,
    }
)
COLORS = ["#566573", "#0E7490", "#E29225", "#B04157"]
SHORT = ["History", "Logistic", "GAM", "Forest", "LightGBM", "CatBoost", "MLP"]
labels = ["Schedule", "6 h", "3 h", "1 h"]


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight", dpi=400)
    plt.close(fig)


def xai():
    rng = np.random.default_rng(SEED)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), sharey=True)
    for split in SAMPLES[1:]:
        frame = pl.read_parquet(PRED / split / "flights.parquet", columns=["row"])
        ids = np.sort(rng.choice(len(frame), 5000, replace=False))
        store = {}
        for tag in PRIMARY[1:]:
            prep, model = joblib.load(MODELS / f"{tag}.joblib")
            sub = dataset(split, tag.split("_")[-1])[ids]
            x = encode(sub, prep)
            vals = model.predict(x, pred_contrib=True, num_threads=12)
            raw = model.predict(x, raw_score=True, num_threads=12)
            require(np.allclose(vals.sum(1), raw, atol=1e-7, rtol=0), "SHAP additivity")
            names = prep["cols"] + ["carrier"]
            n = len(names) - 1
            shap = np.column_stack([vals[:, :n], vals[:, n:-1].sum(1)])
            features = np.column_stack([x[:, :n], sub["carrier"].to_numpy()])
            store[tag] = (shap, features)
            summary = pl.DataFrame(shap, schema=names, orient="row").with_columns(
                pl.Series("row", ids), pl.Series("bias", vals[:, -1]), pl.Series("raw_logit", raw)
            )
            summary.write_parquet(SUMMARY / f"shap_{split}_{tag}.parquet")
            for k, importance in zip(names, np.abs(shap).mean(0)):
                rows.append(
                    dict(
                        split=split,
                        tag=tag,
                        feature=k,
                        mean_abs_shap=float(importance),
                        sample=len(ids),
                    )
                )
        if split == "test_unseen":
            order = np.argsort(np.mean([np.abs(v[0]).mean(0) for v in store.values()], 0))[-12:]
            for ax, (tag, (shap, x)) in zip(axes, store.items()):
                for j, k in enumerate(order):
                    v = shap[:, k]
                    a, b = np.quantile(x[:, k], [0.05, 0.95])
                    color = np.clip((x[:, k] - a) / max(b - a, 1e-8), 0, 1)
                    bins = np.floor((v - v.min()) / max(np.ptp(v), 1e-8) * 70).astype(int)
                    rank = np.zeros(len(v))
                    for r in np.unique(bins):
                        ix = np.flatnonzero(bins == r)
                        rank[ix] = rng.permutation(len(ix)) - (len(ix) - 1) / 2
                    jitter = rank / max(abs(rank).max(), 1) * 0.37
                    style = (
                        dict(c=color, cmap="coolwarm", vmin=0, vmax=1)
                        if names[k] != "carrier"
                        else dict(color="#596675")
                    )
                    ax.scatter(v, j + jitter, s=0.6, alpha=0.62, lw=0, rasterized=True, **style)
                ax.axvline(0, color="#475569", lw=0.6)
                ax.set(
                    yticks=range(len(order)),
                    yticklabels=[names[i].replace("_", " ") for i in order],
                    xlabel="SHAP (log odds)",
                    title=f"H−{tag[-1]}",
                )
    fig.suptitle("Held-out origins  ·  blue: low, red: high, gray: carrier", fontsize=9)
    finish(fig, "SHAP_beeswarm")
    save(SUMMARY / "shap.json", rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    names = sorted(names, key=lambda k: sum(r["mean_abs_shap"] for r in rows if r["feature"] == k))[
        -12:
    ]
    for ax, split in zip(axes, SAMPLES[1:]):
        for i, h in enumerate(H):
            sub = {
                r["feature"]: r["mean_abs_shap"]
                for r in rows
                if r["split"] == split and r["tag"] == PRIMARY[i + 1]
            }
            ax.barh(
                np.arange(len(names)) + 0.24 * (i - 1),
                [sub[k] for k in names],
                0.24,
                label=f"H−{h}",
                color=COLORS[i + 1],
            )
        ax.set(
            yticks=np.arange(len(names)),
            yticklabels=[k.replace("_", " ") for k in names],
            xlabel="Mean absolute SHAP (log odds)",
            title=split.split("_")[1].capitalize(),
        )
        ax.legend(frameon=False)
    finish(fig, "SHAP_importance")


def plot():
    results = [load(SUMMARY / f"{s}.json") for s in SAMPLES]
    stats = load(SUMMARY / "inference.json")
    tests = results[1:]
    metrics = [{r["tag"]: r for r in res["metrics"]} for res in results]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, d, group in zip(axes, metrics[1:], ["Seen", "Held-out"]):
        for i, c in enumerate(CASES):
            for j, a in enumerate(ALG):
                if not j and i:
                    continue
                r = d[a + "_" + c]
                ax.scatter(
                    100 * r["recall"],
                    j + 0.17 * (i - 1.5),
                    s=18,
                    c=COLORS[i],
                    marker="os^D"[i],
                    label=labels[i] if j == 1 else None,
                )
        ax.set(yticks=range(7), yticklabels=SHORT, xlabel="Recall (%)", title=group)
    axes[1].legend(fontsize=7, frameon=False, ncol=2)
    finish(fig, "model_comparison")
    for kind, xlabel, ylabel in [
        ("ROC", "False-positive rate", "Recall"),
        ("PR", "Recall", "Precision"),
        ("calibration", "Mean forecast", "Observed frequency"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
        for ax, res, title in zip(axes, tests, ["Seen", "Held-out"]):
            for a, label in zip(ALG, SHORT):
                tag = "baseline_A" if a == "baseline" else a + "_B1"
                trace = res["curves"][tag]
                if kind == "calibration":
                    bins = [r for r in res["reliability"] if r["tag"] == tag]
                    x = [r["predicted"] for r in bins]
                    y = [r["observed"] for r in bins]
                else:
                    x = trace["fpr" if kind == "ROC" else "recall"]
                    y = trace["recall" if kind == "ROC" else "precision"]
                ax.plot(x, y, label=label, lw=1, marker="." if kind == "calibration" else None)
            if kind == "PR":
                ax.axhline(res["metrics"][0]["prevalence"], ls=":", color="k")
            else:
                lim = 0.6 if kind == "calibration" else 1
                ax.plot([0, lim], [0, lim], ":", color="k", lw=0.8)
            ax.set(xlabel=xlabel, title=f"{title} · H−1")
        axes[0].set_ylabel(ylabel)
        axes[1].legend(frameon=False, fontsize=6, loc="best", ncol=2)
        finish(fig, kind + "_H1")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, k, limit in zip(axes, ["recall", "fpr"], [20, 12]):
        for i, split in enumerate(SAMPLES):
            data = [
                r
                for r in stats["intervals"]
                if r["split"] == split and r["block"] == "7" and r["metric"] == k
            ]
            mid = np.array([r["estimate"] for r in data]) * 100
            err = [
                mid - np.array([r["low"] for r in data]) * 100,
                np.array([r["high"] for r in data]) * 100 - mid,
            ]
            ax.errorbar(
                np.arange(4) + 0.13 * (i - 1),
                mid,
                err,
                capsize=2,
                marker="os^"[i],
                color=COLORS[i],
                ms=3,
                lw=1,
                label=["Validation", "Seen", "Held-out"][i],
            )
        ax.axhline(limit, color=COLORS[3], ls="--", lw=0.8)
        if k == "fpr":
            ax.axhline(10, color="gray", ls=":", lw=0.8)
        for i, r in enumerate([r for r in stats["bounds"] if r["block"] == "7"], 1):
            ax.scatter(
                i + 0.13,
                100 * r["lower" if k == "recall" else "upper"],
                c=COLORS[3],
                marker="_",
                s=70,
                label="Simultaneous bound" if i == 1 else None,
            )
        ax.set(
            xticks=range(4),
            xticklabels=labels,
            ylabel=("Recall" if k == "recall" else "FPR") + " (%)",
        )
    axes[0].legend(
        frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.28)
    )
    finish(fig, "Fig4_transfer")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharex=True, sharey=True)
    for ax, d, title in zip(axes, metrics, ["Validation", "Seen", "Held-out"]):
        for j, tag in enumerate(PRIMARY):
            ax.scatter(
                d[tag]["fpr"] * 100,
                d[tag]["recall"] * 100,
                s=25,
                marker="os^D"[j],
                color=COLORS[j],
                label=labels[j],
            )
        ax.axvline(10, ls=":", color="gray")
        ax.axvline(12, ls="--", color=COLORS[3], lw=0.7)
        ax.axhline(20, ls="--", color=COLORS[3], lw=0.7)
        ax.set(title=title, xlabel="FPR (%)")
    axes[0].set_ylabel("Recall (%)")
    axes[1].legend(frameon=False, fontsize=6, ncol=2)
    finish(fig, "operating_points")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, metric in zip(axes, ["recall", "fpr"]):
        for j, split in enumerate(SAMPLES[1:]):
            sub = [
                r
                for r in stats["contrasts"]
                if r["block"] == "7" and r["metric"] == metric and r["split"] == split
            ]
            for i, r in enumerate(sub):
                ax.plot([r["low_pp"], r["high_pp"]], [i + j * 0.19] * 2, c=COLORS[j + 1])
                ax.scatter(
                    r["delta_pp"],
                    i + j * 0.19,
                    s=15,
                    c=COLORS[j + 1],
                    label=["Seen", "Held-out"][j] if i == 0 else None,
                )
        ax.axvline(0, color="k", lw=0.7)
        ax.set(
            yticks=range(5),
            yticklabels=["6 h − A", "3 h − A", "1 h − A", "3 h − 6 h", "1 h − 3 h"],
            xlabel=metric.upper() + " change (percentage points)",
        )
    axes[1].legend(frameon=False, fontsize=7)
    finish(fig, "Fig5_paired")
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4), sharey="row", sharex=True)
    for row, key in zip(axes, ["detected_1000", "false_1000"]):
        for j, (ax, res) in enumerate(zip(row, results)):
            for i, tier in enumerate([1, 2, 3]):
                rows = [r for r in res["subsets"] if r["subset"] == f"tier_{tier}"]
                ax.plot(
                    range(4),
                    [r[key] for r in rows],
                    color=COLORS[i],
                    marker="os^"[i],
                    ms=3,
                    label=f"T{tier}",
                )
            ax.set(xticks=range(4), xticklabels=["A", "6 h", "3 h", "1 h"])
            if key == "detected_1000":
                ax.set_title(["Validation", "Seen", "Held-out"][j])
        row[0].set_ylabel(
            ("Detected delays" if key == "detected_1000" else "False alarms") + " per 1,000"
        )
    axes[0, 0].legend(frameon=False, fontsize=6, ncol=3)
    finish(fig, "Fig6_workload")
    fig, grid = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for ax, res, title in zip(grid[0], tests, ["Seen", "Held-out"]):
        ax.plot([0, 0.6], [0, 0.6], ls=":", color="gray", lw=0.8)
        for i, tag in enumerate(PRIMARY[1:], 1):
            bins = [r for r in res["reliability"] if r["tag"] == tag]
            ax.plot(
                [r["predicted"] for r in bins],
                [r["observed"] for r in bins],
                color=COLORS[i],
                marker="os^"[i - 1],
                ms=3,
                lw=0.9,
                label=labels[i],
            )
        iso = res["curves"][PRIMARY[-1]]
        ax.step(
            iso["iso_x"], iso["iso_y"], where="post", color=COLORS[0], lw=0.7, label="1 h isotonic"
        )
        ax.set(
            title=title,
            xlim=(0, 0.6),
            ylim=(0, 0.6),
            xlabel="Predicted probability",
            ylabel="Observed frequency",
        )
        ax.legend(frameon=False, fontsize=6)
    axes = grid[1]
    for ax, key in zip(axes, ["recall", "fpr"]):
        for j, d in enumerate(metrics[1:]):
            for i, prefix in enumerate(["B", "lag15", "lag60", "coverage", "no2020_21", "vintage"]):
                for k, h in enumerate(H):
                    ax.scatter(
                        d[f"LightGBM_{prefix}{h}"][key] * 100,
                        i + 0.15 * (k - 1),
                        marker="os"[j],
                        facecolors=COLORS[k + 1] if j else "none",
                        edgecolors=COLORS[k + 1],
                        s=18,
                        label=f"{['K','U'][j]} H−{h}" if i == 0 else None,
                    )
        ax.set(
            yticks=range(6),
            yticklabels=[
                "30 min",
                "15 min",
                "60 min",
                "Coverage only",
                "Omit 2020–21",
                "Revision filter",
            ],
            xlabel=key.upper() + " (%)",
        )
    axes[0].legend(
        frameon=False, ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.26)
    )
    finish(fig, "Fig7_sensitivity")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.8))
    for ax, res, title in zip(axes, tests, ["Seen", "Held-out"]):
        rows = res["sites"]
        order = sorted(
            [r for r in rows if r["tag"] == PRIMARY[0] and r["pos"] and r["pos"] < r["n"]],
            key=lambda r: -r["n"],
        )[:30]
        table = {(r["iata"], r["tag"]): r for r in rows}
        values = [
            [100 * table[r["iata"], t][k] for k in ("recall", "fpr") for t in PRIMARY]
            for r in order
        ]
        image = ax.imshow(values, vmin=0, vmax=40, cmap="viridis", aspect="auto")
        ax.grid(False)
        ax.set(
            xticks=range(8),
            xticklabels=["A", "6", "3", "1"] * 2,
            yticks=range(len(order)),
            yticklabels=[r["iata"] for r in order],
            title=f"{title} · 30 busiest origins",
            xlabel="Recall (%)                 FPR (%)",
        )
        ax.axvline(3.5, color="white", lw=2)
        fig.colorbar(image, ax=ax, shrink=0.55, extend="max")
    finish(fig, "airport_heatmap")


if __name__ == "__main__":
    require(load(SUMMARY / "test_unseen.json")["lock"] == checksum(LOCKED), "Invalid analysis")
    xai()
    plot()
