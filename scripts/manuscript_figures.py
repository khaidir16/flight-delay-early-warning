"""Render the two-column manuscript figures from the locked experiment summaries.

The state boundaries in data/raw/metadata come from
https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_state_20m.zip.
"""

import hashlib
import json
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import patches
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATA = EXP / "analysis"
OUT = EXP / "figures" / "manuscript_10"
HOURS = (6, 3, 1)
SEEN, HELD = "test_seen", "test_unseen"
INK, MUTED, LINE = "#152B43", "#405871", "#CBD8E3"
BLUE, TEAL, ORANGE, PURPLE = "#2059A6", "#007668", "#BC4819", "#6446A0"
ICE, MINT, PEACH, LILAC = "#EBF3FF", "#E3F5F1", "#FFF0E5", "#F1EDFC"
WHITE, CLOUD = "#FFFFFF", "#F3F7FA"
GROUPS = [(SEEN, BLUE, "o", "Seen (K)"), (HELD, ORANGE, "D", "Held-out (U)")]
mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "text.color": INK,
        "font.size": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "flight09",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": LINE,
        "axes.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": LINE,
        "grid.linewidth": 0.45,
    }
)


def load(name):
    return json.loads((DATA / (name + ".json")).read_text())


def canvas(height, width=484):
    fig = plt.figure(figsize=(width / 72, height / 72), dpi=144)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    return ax


def finish(ax, name):
    fig = ax.figure
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, facecolor=WHITE)
    plt.close(fig)


def text(a, x, y, label, size=8, color=INK, bold=False, align="center"):
    return a.text(
        x,
        y,
        label,
        fontsize=size,
        color=color,
        ha=align,
        va="center",
        weight="bold" if bold else "normal",
        linespacing=1.18,
        zorder=6,
    )


def box(a, x, y, w, h, fill, edge="none", r=3, lw=0.65, z=1):
    a.add_patch(
        patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fill,
            ec=edge,
            lw=lw,
            zorder=z,
        )
    )


def line(a, x, y, x2, y2, c=LINE, lw=0.65, **kwargs):
    a.plot([x, x2], [y, y2], color=c, lw=lw, zorder=2, **kwargs)


def arrow(a, x, y, x2, y2, color=MUTED):
    a.add_patch(
        patches.FancyArrowPatch(
            (x, y),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=7,
            color=color,
            lw=1.05,
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
    )


def dot(a, x, y, color, shape="o", size=4):
    a.plot(x, y, marker=shape, ms=size, color=color, mec=WHITE, mew=0.5, zorder=5)


def panel(a, x, y, letter, title, color=INK):
    box(a, x, y, 14, 14, color, r=3)
    text(a, x + 7, y + 7, letter, 8.5, WHITE, True)
    text(a, x + 19, y + 7, title, 9.4, INK, True, "left")


def plane(a, x, y, scale, color):
    outline = np.array(
        [
            (12, 0),
            (10, 1.3),
            (3, 1.5),
            (-3, 10),
            (-5, 10),
            (-2, 1.5),
            (-8, 1),
            (-10, 4),
            (-11, 4),
            (-10, 0),
            (-11, -4),
            (-10, -4),
            (-8, -1),
            (-2, -1.5),
            (-5, -10),
            (-3, -10),
            (3, -1.5),
            (10, -1.3),
        ]
    )
    a.add_patch(patches.Polygon(outline * scale + [x, y], color=color, lw=0.35, zorder=5))


def symbol(a, n, x, y, c):
    def path(points):
        xx, yy = np.array(points).T
        a.plot(xx + x, yy + y, color=c, lw=1, solid_capstyle="round", zorder=5)

    def circle(dx, dy, radius):
        a.add_patch(patches.Circle((x + dx, y + dy), radius, ec=c, fc=WHITE, lw=1, zorder=4))

    if n == 1:
        for dy in (3, 0, -3):
            a.add_patch(patches.Ellipse((x, y + dy), 10, 4, fc=WHITE, ec=c, lw=0.9, zorder=4))
    elif n == 2:
        plane(a, x, y, 0.53, c)
    elif n == 3:
        path([(-5, 0), (-1, 0), (2, 4), (5, 4)])
        path([(-1, 0), (2, -4), (5, -4)])
        for dx, dy in [(-5, 0), (5, 4), (5, -4)]:
            circle(dx, dy, 1.3)
    elif n == 4:
        circle(0, 0, 5.6)
        path([(0, -3.4), (0, 0), (3, 1.5)])
    elif n == 5:
        for dy in (-4, 0, 4):
            path([(-5, dy), (5, dy)])
            circle(-2 if dy else 2, dy, 1.25)
    elif n == 6:
        for dx in (-5, 0, 5):
            path([(0, -4), (0, 0), (dx, 0), (dx, 4)])
            circle(dx, 4, 1.2)
        circle(0, -4, 1.5)
    elif n == 7:
        path([(-5, -5), (-5, 5), (6, 5)])
        path([(-4, 3), (0, 0), (2, 0), (5, -5)])
    elif n == 8:
        path([(-3, -1), (-3, -4), (-1, -6), (1, -6), (3, -4), (3, -1)])
        box(a, x - 4.5, y - 1, 9, 6.5, WHITE, c, 1, 1)
        path([(0, 1), (0, 3)])
    elif n == 9:
        circle(0, 0, 5.8)
        path([(-3, 0), (-1, 2.5), (3, -2.5)])


def study_regions(results):
    fields = ["airport_id", "iata", "year", "state", "longitude", "latitude"]
    coordinates = pd.read_csv(ROOT / "AIRPORT_WEATHER_STATION_MAPPING.csv", usecols=fields)
    reserved = pd.read_csv(ROOT / "AIRPORT_HOLDOUT_MANIFEST.csv")
    airports = pd.DataFrame(
        (row["airport"], row["iata"], split)
        for split in (SEEN, HELD)
        for row in results[split]["origins"]
    )
    airports.columns = ["airport_id", "iata", "split"]
    airports = airports.merge(
        coordinates[coordinates.year == 2025],
        how="left",
        on=["airport_id", "iata"],
        validate="one_to_one",
    )
    if airports.isna().any().any() or not airports.airport_id.is_unique:
        raise ValueError("Missing or duplicate airport coordinates for the test year")
    held = airports.airport_id.isin(reserved.loc[reserved.holdout == 1, "airport_id"])
    if not held.equals(airports.split == HELD):
        raise ValueError("Airport membership disagrees with the holdout manifest")
    points = gpd.GeoDataFrame(
        airports, geometry=gpd.points_from_xy(airports.longitude, airports.latitude), crs=4326
    )
    states = gpd.read_file(ROOT / "data/raw/metadata/cb_2024_us_state_20m.zip")
    mainland = states[~states.STUSPS.isin(["AK", "HI", "PR", "AS", "GU", "MP", "VI"])]
    regions = []
    for name, land, epsg in [
        ("Contiguous U.S.", mainland, 5070),
        ("Alaska", states[states.STUSPS == "AK"], 3338),
        ("Hawaii", states[states.STUSPS == "HI"], 32604),
    ]:
        subset = points[points.state.isin(land.STUSPS)]
        regions.append((name, land.to_crs(epsg), subset.to_crs(epsg)))
    if sum(len(sites) for _, _, sites in regions) != len(airports):
        raise ValueError("Not all test origins have a map region")
    return regions


def draw_region(a, region, rect, miniature=False):
    _, land, sites = region
    x, y, w, h = rect
    width, height = a.get_xlim()[1], a.get_ylim()[0]
    ax = a.figure.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])
    ax.set_axis_off()
    ax.margins(0.015)
    land.plot(
        ax=ax,
        color="#85B2DF" if miniature else "#E6EFF5",
        edgecolor=WHITE if miniature else "#90AABD",
        linewidth=0.14 if miniature else 0.45,
    )
    if not miniature:
        for split, color, shape, _ in GROUPS:
            subset = sites[sites.split == split]
            ax.scatter(
                subset.geometry.x,
                subset.geometry.y,
                marker=shape,
                color=color,
                s=18 if split == HELD else 11,
                edgecolor=WHITE,
                linewidth=0.45,
                zorder=3,
            )


def study_area(regions):
    a = canvas(424)
    sites = pd.concat([r[2].drop(columns="geometry") for r in regions])
    text(a, 3, 10, "U.S. origin airports in the 2025 test", 11.5, INK, True, "left")
    text(
        a,
        481,
        10,
        f"{len(sites)} origins across {sites.state.nunique()} states",
        9,
        MUTED,
        True,
        "right",
    )
    line(a, 3, 22, 481, 22)
    draw_region(a, regions[0], (2, 25, 480, 277))
    for i, (_, color, shape, label) in enumerate(GROUPS):
        dot(a, 19, 230 + 16 * i, color, shape, 5.5)
        text(a, 27, 230 + 16 * i, label, 8.4, color, True, "left")
    for region, x, w in [(regions[1], 2, 147), (regions[2], 155, 110)]:
        box(a, x, 306, w, 97, WHITE, LINE, 4)
        text(a, x + 8, 316, region[0], 8.5, INK, True, "left")
        draw_region(a, region, (x + 4, 324, w - 8, 75))
    box(a, 271, 306, 211, 97, CLOUD, r=4)
    for x, label, color in [
        (279, "Region", INK),
        (397, "K", BLUE),
        (431, "U", ORANGE),
        (473, "Total", INK),
    ]:
        text(a, x, 318, label, 8.4, color, True, "left" if x == 279 else "right")
    line(a, 278, 327, 474, 327)
    line(a, 278, 379, 474, 379)
    for i, (name, _, rows) in enumerate([*regions, ("All origins", None, sites)]):
        y = 337 + i * 17
        text(a, 279, y, name, 8.2, INK, i == 3, "left")
        for x, split, c in [(397, SEEN, BLUE), (431, HELD, ORANGE)]:
            text(a, x, y, str((rows.split == split).sum()), 8.2, c, True, "right")
        text(a, 473, y, str(len(rows)), 8.2, INK, True, "right")
    text(
        a,
        242,
        415,
        "Airport coordinates: OurAirports. State boundaries: U.S. Census Bureau, 2024 (1:20,000,000).",
        7.8,
        MUTED,
    )
    finish(a, "Fig2_study_area")


def workflow(results, regions):
    a = canvas(338)
    stages = [
        ("Data sources", "2018–2025", "BTS flight records", "NOAA observations"),
        ("Study area", "U.S. domestic flights", "", ""),
        (
            "Airport split",
            "72 origins reserved",
            "24 per 2018 volume tier",
            "Check both endpoints¹",
        ),
        ("Lead times", "H−6  /  H−3  /  H−1", "Final archived schedule", "Assumed lag: 30 min"),
        ("Feature sets", "Matched flights", "F: schedule only", "W: F + weather reports"),
        ("Model fitting", "Six classifiers", "Tune, then refit", "Add a historical baseline"),
        ("Calibration", "Jan–Jun 2023", "Calibrate each model", "by logistic regression"),
        ("Validation", "Oct 2023–Sep 2024", "Maximize recall", "Lock at FPR ≤ 10%"),
        (
            "2025 test",
            "Apply frozen rules",
            f"{len(results[SEEN]['origins'])} seen origins (K)",
            f"{len(results[HELD]['origins'])} held-out origins (U)",
        ),
    ]
    for i, (title, key, l1, l2) in enumerate(stages):
        row, col = divmod(i, 3)
        c, tint = [(BLUE, ICE), (TEAL, MINT), (PURPLE, LILAC)][row]
        x, y = 1 + 119 * col, 2 + 105 * row
        box(a, x, y, 105, 91, WHITE, c, 6, 0.8)
        box(a, x + 4, y + 4, 97, 23, tint, r=4)
        a.add_patch(patches.Circle((x + 14, y + 15.5), 7.4, fc=c, zorder=3))
        text(a, x + 14, y + 15.5, str(i + 1), 8.8, WHITE, True)
        text(a, x + 25, y + 15.5, title, 8.6, INK, True, "left")
        symbol(a, i + 1, x + 92, y + 15.5, c)
        if title == "Study area":
            draw_region(a, regions[0], (x + 23, y + 29, 72, 44), miniature=True)
            draw_region(a, regions[1], (x + 4, y + 51, 29, 16), miniature=True)
            draw_region(a, regions[2], (x + 29, y + 64, 15, 9), miniature=True)
            text(a, x + 52.5, y + 81, key, 8.1, c, True)
        else:
            text(a, x + 52.5, y + 40, key, 8.1, c, True)
            line(a, x + 9, y + 51, x + 96, y + 51)
            text(a, x + 52.5, y + 63, l1, 7.85)
            text(a, x + 52.5, y + 78, l2, 7.85)
        if col < 2:
            arrow(a, x + 106, y + 45, x + 118, y + 45, c)
        elif row < 2:
            line(a, x + 52.5, y + 91, x + 52.5, y + 98, MUTED, 1)
            line(a, x + 52.5, y + 98, 53.5, y + 98, MUTED, 1)
            arrow(a, 53.5, y + 98, 53.5, y + 105)
    arrow(a, 345, 257, 357, 257, ORANGE)
    box(a, 358, 2, 125, 301, "#FFF6EC", ORANGE, 6, 0.85)
    box(a, 362, 6, 117, 23, ORANGE, r=4)
    a.add_patch(patches.Circle((374, 17.5), 7.6, fc=WHITE, zorder=3))
    text(a, 374, 17.5, "10", 8, ORANGE, True)
    text(a, 429, 17.5, "Evaluation", 10, WHITE, True)
    t = np.linspace(0, 1, 90)
    a.plot(372 + 80 * t, 57 - 12 * np.sin(t * np.pi * 0.82), color=ORANGE, lw=1, ls=(0, (2, 2)))
    dot(a, 372, 57, ORANGE, size=5)
    plane(a, 461, 50, 0.85, INK)
    for i, (title, desc) in enumerate(
        [
            ("Locked LightGBM", "Recall and FPR by lead"),
            ("Weather contribution", "Paired changes vs. F"),
            ("Transfer to new origins", "Calibration and site FPR"),
            ("Model interpretation", "TreeSHAP and sensitivity"),
        ]
    ):
        y = 68 + i * 39
        box(a, 364, y, 113, 35, WHITE, "#F2CCAC", 3)
        text(a, 420.5, y + 10.5, title, 8.1, INK, True)
        text(a, 420.5, y + 24, desc, 7.75, MUTED)
    box(a, 364, 227, 113, 70, INK, r=4)
    text(a, 420.5, 239, "Held-out decision rule", 8.3, WHITE, True)
    text(a, 420.5, 253, "Joint 95% bounds", 8, WHITE)
    line(a, 372, 262, 469, 262, "#63819A")
    text(a, 420.5, 272, "Lower recall bound ≥ 20%", 8.15, "#AFF3DE", True)
    text(a, 420.5, 286, "Upper FPR bound ≤ 12%", 8.15, "#FFD9AB", True)
    text(
        a,
        242,
        328,
        "Flights must still be at the gate at H−1. A delay means departure at least 15 minutes late.",
        8.2,
        INK,
    )
    text(
        a,
        242,
        316,
        "¹ Development excludes flights with a reserved airport at either endpoint.",
        8.2,
        INK,
    )
    finish(a, "Fig1_workflow")


def timing():
    a = canvas(151)
    symbol(a, 4, 8, 8, TEAL)
    text(a, 20, 8, "Eligible weather observations (UTC)", 9.4, INK, True, "left")
    plane(a, 355, 8, 0.55, BLUE)
    text(a, 482, 8, "Scheduled departure: 15:00", 8.5, INK, True, "right")
    x = lambda h: 57 + (h - 7) * 50.5
    for h in range(7, 16):
        line(a, x(h), 37, x(h), 115, LINE if h != 15 else INK, 0.55 if h != 15 else 1.2)
        text(a, x(h), 28, f"{h:02}:00", 8, INK if h == 15 else MUTED, h == 15)
    for i, h in enumerate(HOURS):
        y = 50 + 26 * i
        stop = x(15 - h)
        begin = x(13 - h)
        end = x(14.5 - h)
        box(a, 2, y - 9, 32, 18, ICE)
        text(a, 18, y, f"H−{h}", 8.6, BLUE, True)
        line(a, 40, y, x(15), y)
        box(a, begin, y - 8, end - begin, 16, MINT, TEAL, 3, z=3)
        text(a, (begin + end) / 2, y, f"{13-h:02}:00–{14-h:02}:30", 8, TEAL, True)
        arrow(a, end + 1, y, stop - 1, y, ORANGE)
        line(a, stop, y - 9, stop, y + 9, INK, 1.4)
        text(a, stop + 5, y, f"{15-h:02}:00", 8.4, INK, True, "left")
    line(a, 2, 120, 482, 120)
    box(a, 5, 130, 14, 10, MINT, TEAL, 2)
    text(a, 24, 135, "Observation window", 8, INK, False, "left")
    arrow(a, 133, 135, 151, 135, ORANGE)
    text(a, 156, 135, "30 min reporting lag", 8, INK, False, "left")
    line(a, 269, 129, 269, 141, INK, 1.4)
    text(a, 275, 135, "Decision time", 8, INK, False, "left")
    text(a, 481, 135, "Maximum age: 120 min", 8, MUTED, True, "right")
    finish(a, "Fig3_weather_timing")


def partitions():
    a = canvas(192, 442)
    panel(a, 1, 1, "a", "Training and test periods", BLUE)
    box(a, 310, 4, 12, 8, "#D8E1E9", r=1)
    text(a, 327, 8, "Months outside a stage", 8, MUTED, False, "left")
    x = lambda m: 69 + m * 3.85
    for i in range(8):
        text(a, x(i * 12 + 6), 26, str(2018 + i), 8, INK, True)
        line(a, x(i * 12), 31, x(i * 12), 34)
        line(a, x(i * 12), 52, x(i * 12), 57)
        line(a, x(i * 12), 75, x(i * 12), 78)
    for y, label in [(34, "Selection"), (57, "Final rule")]:
        text(a, 2, y + 9, label, 8.2, INK, True, "left")
        box(a, 69, y, 96 * 3.85, 18, "#D8E1E9", r=2)
    for start, end, y, lab, c in [
        (0, 45, 34, "Initial fit", BLUE),
        (48, 57, 34, "Tune", TEAL),
        (0, 57, 57, "Refit including tuning months", BLUE),
        (60, 66, 57, "Cal.", PURPLE),
        (69, 81, 57, "Validate", TEAL),
        (84, 96, 57, "Test", ORANGE),
    ]:
        box(a, x(start), y, x(end) - x(start), 18, c, r=1.5)
        text(a, (x(start) + x(end)) / 2, y + 9, lab, 8.1, WHITE, True)
    text(
        a,
        69,
        85,
        "Cal. = probability calibration. The 2025 test uses the locked rules.",
        7.9,
        MUTED,
        False,
        "left",
    )
    panel(a, 1, 99, "b", "Airport eligibility", BLUE)
    text(a, 267, 106, "Development", 8.3, INK, True)
    text(a, 383, 106, "2025 test", 8.3, INK, True)
    for i, (left, mid, right, c, tint) in enumerate(
        [
            ("Both endpoints seen as training origins", "Eligible by date", "Seen (K)", BLUE, ICE),
            ("Held-out origin, any destination", "Excluded", "Held-out (U)", ORANGE, PEACH),
            ("Other routes to a held-out airport", "Excluded", "Outside K and U", MUTED, CLOUD),
        ]
    ):
        y = 118 + i * 19
        box(a, 1, y, 209, 17, CLOUD, r=2)
        box(a, 212, y, 110, 17, MINT if not i else CLOUD, r=2)
        box(a, 324, y, 117, 17, tint, r=2)
        text(a, 6, y + 8.5, left, 8.1, INK, False, "left")
        text(a, 267, y + 8.5, mid, 8.1, TEAL if not i else MUTED, True)
        text(a, 383, y + 8.5, right, 8.1, c, True)
    text(
        a,
        221,
        184,
        "All remaining test routes fall outside K and U. Thresholds are fixed across airports.",
        7.85,
        MUTED,
    )
    finish(a, "Fig4_partitions")


def group_key(a, x, y):
    for i, (_, color, shape, label) in enumerate(GROUPS):
        xx = x + 65 * i
        dot(a, xx, y, color, shape, 5.5)
        text(a, xx + 7, y, label, 8, INK, True, "left")


def contrasts(stats):
    a = canvas(204)
    records = {
        (r["split"], r["metric"], r["comparison"]): r
        for r in stats["contrasts"]
        if r["block"] == "7" and r["split"] in (SEEN, HELD)
    }
    panel(a, 1, 1, "a", "Change in recall (pp)", TEAL)
    panel(a, 249, 1, "b", "Change in FPR (pp)", ORANGE)
    group_key(a, 90, 26)
    text(a, 480, 26, "Lines: marginal 95% intervals", 8, MUTED, False, "right")
    for yy, desc in [(36, "Weather vs. schedule only"), (128, "Later vs. earlier warning")]:
        box(a, 1, yy, 482, 14, CLOUD, r=2)
        text(a, 6, yy + 7, desc, 8, INK, True, "left")
    labels = ["H−6 vs. F", "H−3 vs. F", "H−1 vs. F", "H−3 vs. H−6", "H−1 vs. H−3"]
    pairs = ["B6-A", "B3-A", "B1-A", "B3-B6", "B1-B3"]
    rows = [62, 87, 112, 154, 179]
    for y, label in zip(rows, labels):
        text(a, 60, y, label, 8.25, INK, True, "right")
    for metric, left, width, limit, ticks in [
        ("recall", 73, 130, 6, [0, 1, 2, 3, 4, 5, 6]),
        ("fpr", 268, 167, 1.8, [0, 0.5, 1, 1.5]),
    ]:
        x = lambda v: left + v * width / limit
        for v in ticks:
            for lo, hi in [(51, 127), (143, 191)]:
                line(a, x(v), lo, x(v), hi, LINE if v else MUTED, 0.5 if v else 0.9)
            text(a, x(v), 198, f"{v:g}", 7.8, MUTED)
        for j, (split, c, shape, _) in enumerate(GROUPS):
            for y, key in zip(rows, pairs):
                r = records[split, metric, key]
                lo, mid, hi = [x(r[k]) for k in ("low_pp", "delta_pp", "high_pp")]
                y = y - 5 + j * 10
                line(a, lo, y, hi, y, c, 1.15)
                for cap in (lo, hi):
                    line(a, cap, y - 1.7, cap, y + 1.7, c, 0.85)
                dot(a, mid, y, c, shape, 5.4)
                text(a, left + width + 32, y, f"{r['delta_pp']:+.2f}", 8, c, True, "right")
    line(a, 247, 51, 247, 127)
    line(a, 247, 143, 247, 191)
    finish(a, "Fig5_paired_changes")


def calibration(results):
    a = canvas(196)
    panel(a, 1, 1, "a", "Observed minus predicted (pp)", BLUE)
    panel(a, 249, 1, "b", "Airport FPR (%)", ORANGE)
    group_key(a, 35, 28)
    line(a, 276, 28, 293, 28, INK, 1, ls=(0, (3, 2)))
    text(a, 298, 28, "12% pooled FPR tolerance", 8, MUTED, False, "left")
    left = a.figure.add_axes([24 / 484, 45 / 196, 202 / 484, 109 / 196])
    right = a.figure.add_axes([272 / 484, 45 / 196, 207 / 484, 109 / 196])
    left.set(xlim=(0.6, 10.4), ylim=(-2.35, 1.35), yticks=[-2, -1, 0, 1], xticks=range(1, 11))
    right.set(xscale="log", xlim=(2, 350000), ylim=(-4, 66), yticks=[0, 20, 40, 60])
    right.set_xticks([10, 100, 1000, 10000, 100000], ["10", "100", "1k", "10k", "100k"])
    right.minorticks_off()
    for ax in (left, right):
        ax.grid(axis="y")
        ax.spines["left"].set_visible(False)
    left.axhline(0, lw=0.8, color=MUTED)
    right.axhline(12, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=4)
    for i, (split, c, shape, label) in enumerate(GROUPS):
        rows = results[split]["origins"]
        bins = sorted(
            [r for r in results[split]["reliability"] if r["tag"] == "LightGBM_B1"],
            key=lambda r: r["bin"],
        )
        diff = [100 * (r["observed"] - r["predicted"]) for r in bins]
        left.plot(
            [r["bin"] for r in bins],
            diff,
            color=c,
            lw=1.45,
            marker=shape,
            ms=4.4,
            mec=WHITE,
            mew=0.45,
        )
        right.scatter(
            [r["n"] for r in rows],
            [100 * r["fpr"] for r in rows],
            s=12 if i else 11,
            marker=shape,
            edgecolors=c,
            linewidths=0.68,
            facecolors=mpl.colors.to_rgba(c, 0.18 if i else 0.07),
        )
        count = sum(r["fpr"] > 0.12 for r in rows)
        text(a, 269 + i * 111, 188, f"{label}: {count}/{len(rows)}", 7.9, c, True, "left")
    text(a, 125, 174, "Validation score bin (low to high)", 8.3, INK, True)
    text(a, 375, 174, "Test flights per origin (log scale)", 8.3, INK, True)
    text(a, 246, 188, "Origins above 12%", 8, MUTED, False, "right")
    finish(a, "Fig6_calibration_sites")


def bounds(stats):
    a = canvas(165)
    records = {r["hours"]: r for r in stats["bounds"] if r["block"] == "7"}
    panel(a, 1, 1, "a", "Recall (%)", TEAL)
    panel(a, 248, 1, "b", "False-positive rate (%)", ORANGE)
    dot(a, 111, 27, INK, size=5.6)
    text(a, 118, 27, "Held-out estimate", 8, INK, False, "left")
    for x, c, lab in [(210, TEAL, "Lower bound"), (300, ORANGE, "Upper bound")]:
        line(a, x, 23, x, 31, c, 1.8)
        text(a, x + 6, 27, lab, 8, INK, False, "left")
    for i, (metric, bound, offset, c, tint, lo, hi, limit, ticks) in enumerate(
        [
            ("recall", "lower", 0, TEAL, MINT, 18, 35, 20, [20, 24, 28, 32]),
            ("fpr", "upper", 246, ORANGE, PEACH, 10, 17, 12, [10, 12, 14, 16]),
        ]
    ):
        x = lambda v: offset + 37 + (v - lo) * 194 / (hi - lo)
        box(a, offset + 2, 37, 233, 16, tint, r=3)
        text(
            a,
            offset + 118,
            45,
            ("Lower bound ≥ 20%" if not i else "Upper bound ≤ 12%"),
            8.4,
            c,
            True,
        )
        for v in ticks:
            if v != limit:
                line(a, x(v), 58, x(v), 146, LINE, 0.45)
            text(a, x(v), 156, str(v), 8, INK if v == limit else MUTED, v == limit)
        line(a, x(limit), 58, x(limit), 146, INK, 1, ls=(0, (3, 2)))
        for row, h in enumerate(HOURS):
            y = 73 + row * 30
            val = 100 * records[h][metric]
            end = 100 * records[h][bound]
            text(a, offset + 15, y, f"H−{h}", 8.5, INK, True)
            line(a, x(val), y, x(end), y, c, 1.9)
            line(a, x(end), y - 4, x(end), y + 4, c, 1.65)
            dot(a, x(val), y, INK, size=6.2)
            for point, value, color in [(x(val), val, INK), (x(end), end, c)]:
                label = text(a, point, y - 8.5, f"{value:.2f}", 8.25, color, True)
                label.set_bbox({"fc": WHITE, "ec": "none", "pad": 0.25})
    line(a, 241, 37, 241, 149)
    finish(a, "Fig7_joint_bounds")


def sensitivity(results, shap):
    a = canvas(187)
    panel(a, 1, 1, "a", "Recall in U (%)", BLUE)
    panel(a, 247, 1, "b", "Mean |SHAP| in U (log odds)", PURPLE)
    tests = results[HELD]["metrics"]
    values = {(r["feature"], r["tag"]): r["mean_abs_shap"] for r in shap if r["split"] == HELD}
    rules = [
        ("30 min (main)", "B"),
        ("15 min", "lag15"),
        ("60 min", "lag60"),
        ("Coverage", "coverage"),
        ("Omit 2020–21", "no2020_21"),
        ("Revision filter", "vintage"),
    ]
    features = [
        ("Time (sin)", "minute_sin"),
        ("Carrier", "carrier"),
        ("Month (cos)", "month_cos"),
        ("Ceiling", "ceiling_height"),
        ("Dew point", "dew_point_temperature"),
        ("Report age", "age_min"),
    ]
    for i, (items, offset, low, high, col) in enumerate(
        [(rules, 0, 29, 33, BLUE), (features, 246, 0, 0.42, PURPLE)]
    ):
        for j, h in enumerate(HOURS):
            x = offset + 69 + 56 * j
            box(a, x, 23, 53, 17, INK, r=2)
            text(a, x + 26.5, 31.5, f"H−{h}", 8.3, WHITE, True)
            for k, (label, key) in enumerate(items):
                y = 43 + 21 * k
                if not j:
                    text(a, offset + 64, y + 9, label, 8.05, INK, not k, "right")
                v = (
                    values[key, f"LightGBM_B{h}"]
                    if i
                    else 100 * tests[f"LightGBM_{key}{h}"]["recall"]
                )
                if not low <= v <= high:
                    raise ValueError(f"Outside the plotted scale: {key} H-{h} = {v}")
                shade = (v - low) / (high - low)
                cmap = mpl.colormaps["Purples" if i else "Blues"]
                fill = cmap(0.06 + 0.85 * shade)
                rgb = np.array(fill[:3])
                linear = np.where(rgb < 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
                lum = np.dot(linear, [0.2126, 0.7152, 0.0722])
                box(a, x, y, 53, 18, fill, r=2)
                text(
                    a,
                    x + 26.5,
                    y + 9,
                    f"{v:.3f}" if i else f"{v:.2f}",
                    8.5,
                    WHITE if lum < 0.18 else "#071324",
                    True,
                )
        text(
            a,
            offset + 149,
            178,
            "Color scale: 0–0.42" if i else "Color scale: 29–33%",
            7.8,
            col,
            True,
        )
    line(a, 241, 23, 241, 166)
    finish(a, "Fig8_sensitivity_shap")


def comparison(results):
    """Standalone comparison of the seven rules, separate from the manuscript."""
    a = canvas(270)
    text(a, 2, 9, "Departure warnings at H−1", 12, INK, True, "left")
    text(a, 482, 9, "All rates in percent", 8.5, MUTED, False, "right")
    text(
        a,
        2,
        26,
        "Weather models use the latest eligible report. The historical baseline uses no weather.",
        8.4,
        MUTED,
        False,
        "left",
    )
    rows = [
        ("Historical", "baseline_A"),
        ("Logistic", "LogisticRegression_B1"),
        ("GAM", "GAM_B1"),
        ("Random forest", "RandomForest_B1"),
        ("LightGBM", "LightGBM_B1"),
        ("CatBoost", "CatBoost_B1"),
        ("MLP", "MLP_B1"),
    ]
    for i, (label, _) in enumerate(rows):
        y = 77 + 22 * i
        if i == 4:
            box(a, 1, y - 10, 482, 20, MINT, r=2)
        elif not i % 2:
            box(a, 1, y - 10, 482, 20, CLOUD, r=2)
        text(a, 5, y, label, 8.1, INK, i == 4, "left")
    for j, (split, c, title) in enumerate(
        [
            ("validation", PURPLE, "Validation (V)"),
            (SEEN, BLUE, "Seen origins (K)"),
            (HELD, ORANGE, "Held-out origins (U)"),
        ]
    ):
        left = 72 + 138 * j
        box(a, left, 38, 134, 16, c, r=3)
        text(a, left + 67, 46, title, 8.4, WHITE, True)
        for m, (key, maximum) in enumerate([("recall", 40), ("fpr", 20)]):
            x = left + m * 67
            text(a, x + 33, 60, ("Recall" if not m else "FPR"), 8, INK, True)
            for i, (_, tag) in enumerate(rows):
                v = 100 * results[split]["metrics"][tag][key]
                if not 0 <= v <= maximum:
                    raise ValueError(f"{key} outside comparison scale")
                y = 77 + 22 * i
                box(a, x + 3, y - 3, 34, 6, "#DBE5EF", r=1)
                box(a, x + 3, y - 3, 34 * v / maximum, 6, c, r=1)
                text(a, x + 63, y, f"{v:.2f}", 8.1, INK, i == 4, "right")
    line(a, 2, 214, 482, 214)
    text(
        a,
        3,
        225,
        "Bar scales: recall 0–40%, FPR 0–20%. Values are rounded after threshold selection.",
        8,
        MUTED,
        False,
        "left",
    )
    text(
        a,
        3,
        242,
        "LightGBM was the primary model. CatBoost led validation recall.",
        8.6,
        INK,
        True,
        "left",
    )
    text(
        a,
        3,
        256,
        "Each model retained its validation threshold in both 2025 test groups.",
        8.3,
        MUTED,
        False,
        "left",
    )
    finish(a, "Supplement_model_comparison")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = hashlib.sha256((EXP / "locked.json").read_bytes()).hexdigest()
    results = {}
    for split in ("validation", SEEN, HELD):
        d = load(split)
        if d["lock"] != lock:
            raise ValueError(f"{split} does not match the locked model configuration")
        sites = [r for r in d["sites"] if r["tag"] == "LightGBM_B1"]
        metrics = {r["tag"]: r for r in d["metrics"]}
        if sum(r["n"] for r in sites) != metrics["LightGBM_B1"]["n"]:
            raise ValueError(f"Airport counts differ from pooled count: {split}")
        results[split] = {"origins": sites, "metrics": metrics, "reliability": d["reliability"]}
    stats = load("inference")
    regions = study_regions(results)
    workflow(results, regions)
    study_area(regions)
    timing()
    partitions()
    contrasts(stats)
    calibration(results)
    bounds(stats)
    sensitivity(results, load("shap"))
    comparison(results)


if __name__ == "__main__":
    main()
