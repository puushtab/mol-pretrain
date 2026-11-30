"""Every figure and number behind docs/results/RESULTS.md.

    .venv/bin/python scripts/plot_results_report.py

Reads runs/finetune_a19 (biological origin) and runs/finetune_bench (vapour
pressure, PTP1B) and writes docs/figures/report_*.png plus
docs/results/report_numbers.md, the tables RESULTS.md quotes.

Conventions, identical in every figure:
- Every comparison is PAIRED on the frozen split: two encoders are compared on
  the same molecules, the same split and the same label budget. The split is the
  unit of replication (10 per benchmark) and intervals are 95% t-intervals on the
  10 split-level differences.
- Several pretraining draws of one condition are averaged inside a split first;
  they are draws of one condition, not extra replicates.
- The three origin tasks (plant, fungal, bacterial) share molecules and splits,
  so they are averaged inside a split. Vapour pressure and PTP1B share nothing
  and are never pooled with each other or with origin.
- Direction: AUROC is shown in points (x100), RMSE is negated in differences, so
  in every difference plot RIGHT / UP IS BETTER.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _figstyle import (  # noqa: E402
    BLUE,
    GREEN,
    GREY,
    HAIR,
    INK,
    MUTED,
    PAGE,
    VERMILLION,
    use,  # noqa: E402
)
from _figstyle import save as save_figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
NUMBERS = ROOT / "docs" / "results" / "report_numbers.md"

BLUE_SOFT, ORANGE, NEUTRAL = "#6FB2E4", VERMILLION, GREY
INK_SOFT, GRID, AXIS = MUTED, HAIR, "#9A9A9A"
ALL = -1.0  # the all-labels budget, which arrives as a null label_count

BENCHMARKS = {
    "origin": dict(
        title="Biological origin (plant / fungal / bacterial)",
        short="Biological origin",
        tasks=["np_origin_plant", "np_origin_fungal", "np_origin_bacterial"],
        budgets=[100.0, 500.0, 1000.0, 5000.0],
        unit="AUROC points",
        abs_unit="AUROC",
        scale=100.0,
        higher=True,
    ),
    "vapor": dict(
        title="Vapour pressure (OPERA / PHYSPROP)",
        short="Vapour pressure",
        tasks=["vapor_pressure"],
        splits="frozen",
        budgets=[100.0, 500.0, 1000.0, ALL],
        unit="RMSE, log10 mmHg",
        abs_unit="RMSE, log10 mmHg",
        scale=1.0,
        higher=False,
    ),
    "vapor_repaired": dict(
        title="Vapour pressure, repaired splits (OPERA / PHYSPROP)",
        short="Vapour pressure",
        splits="repaired",
        tasks=["vapor_pressure_clustered"],
        budgets=[100.0, 500.0, 1000.0, ALL],
        unit="RMSE, log10 mmHg",
        abs_unit="RMSE, log10 mmHg",
        scale=1.0,
        higher=False,
    ),
    "ptp1b": dict(
        title="PTP1B inhibition (NPASS natural products)",
        short="PTP1B inhibition",
        tasks=["ptp1b"],
        budgets=[50.0, 100.0, ALL],
        unit="RMSE, potency units",
        abs_unit="RMSE, potency units",
        scale=1.0,
        higher=False,
    ),
}


def draws(prefix: str, n: int) -> list[str]:
    return [f"{prefix}_s{i}" for i in range(n)]


SIZES = [500, 1000, 5000, 10000, 25000, 50000, 100000]
LADDER = {size: draws(f"pubchem_n{size}", 2) for size in SIZES}
REFERENCE_25K = LADDER[25000]
COMPOSITION = [
    # label, arms, colour, marker
    ("PubChem, benchmark-free", draws("pubchem_noleak_n25000", 3), BLUE_SOFT, "o"),
    ("COCONUT, benchmark-free", draws("coconut_noleakskel_n25000", 3), ORANGE, "D"),
    ("ZINC, NP-like", draws("zinc_nplike_noleak_n25000", 3), GREEN, "^"),
    ("ZINC, general", draws("zinc_general_noleak_n25000", 3), GREEN, "v"),
]
HEADLINE = [
    ("Chemprop + descriptors", ["chemprop_descriptors"], NEUTRAL, "s"),
    ("Morgan + random forest", ["forest"], NEUTRAL, "P"),
    ("Released CheMeleon, 944k", ["released"], BLUE, "s"),
    ("PubChem 100k", LADDER[100000], BLUE, "o"),
    ("PubChem 25k", REFERENCE_25K, BLUE, "o"),
    ("COCONUT 25k, benchmark-free", draws("coconut_noleakskel_n25000", 3), ORANGE, "D"),
    ("ZINC NP-like 25k", draws("zinc_nplike_noleak_n25000", 3), GREEN, "^"),
    ("ZINC general 25k", draws("zinc_general_noleak_n25000", 3), GREEN, "v"),
]


# ---------------------------------------------------------------- data
def load() -> pl.DataFrame:
    frames = []
    for name in ("finetune_a19", "finetune_bench", "finetune_vp_clustered"):
        frame = pl.read_csv(
            ROOT / "runs" / name / "results_per_run.csv", infer_schema_length=100000
        )
        frame = frame.with_columns(
            pl.col(c).cast(pl.Float64)
            for c, t in frame.schema.items()
            if t in (pl.Int8, pl.Int16, pl.Int32, pl.Int64)
        )
        frames.append(frame)
    return (
        pl.concat(frames, how="diagonal")
        .filter(pl.col("value").is_not_null())
        .with_columns(pl.col("label_count").fill_null(ALL).alias("budget"))
    )


def split_values(frame: pl.DataFrame, bench: str, arms: list[str]) -> pl.DataFrame:
    """One row per (split, budget): draws averaged, then origin tasks averaged."""
    spec = BENCHMARKS[bench]
    return (
        frame.filter(pl.col("task").is_in(spec["tasks"]) & pl.col("arm").is_in(arms))
        .group_by(["task", "seed", "budget"])
        .agg(pl.col("value").mean())
        .group_by(["seed", "budget"])
        .agg(pl.col("value").mean().alias("v"))
    )


def interval(values: np.ndarray) -> tuple[float, float, int]:
    n = len(values)
    if n < 2:
        return float("nan"), float("nan"), n
    half = stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5
    return float(values.mean()), float(half), n


def contrast(frame, bench, arms_a, arms_b, budget):
    """a minus b, oriented so + is better, in display units: (mean, half95, n)."""
    spec = BENCHMARKS[bench]
    sign = spec["scale"] * (1.0 if spec["higher"] else -1.0)
    joined = (
        split_values(frame, bench, arms_a)
        .join(split_values(frame, bench, arms_b), on=["seed", "budget"], suffix="_b")
        .filter(pl.col("budget") == budget)
    )
    if joined.is_empty():
        return float("nan"), float("nan"), 0
    return interval(((joined["v"] - joined["v_b"]) * sign).to_numpy())


def absolute(frame, bench, arms, budget):
    rows = split_values(frame, bench, arms).filter(pl.col("budget") == budget)
    return float(rows["v"].mean()) if not rows.is_empty() else float("nan")


def n_train(frame, bench, budget) -> int:
    spec = BENCHMARKS[bench]
    rows = frame.filter(
        pl.col("task").is_in(spec["tasks"])
        & (pl.col("budget") == budget)
        & (pl.col("arm") == "scratch")
    )
    return int(rows["n_train"].median()) if not rows.is_empty() else 0


def budget_label(frame, bench, budget) -> str:
    if budget == ALL:
        return f"all labels (~{n_train(frame, bench, budget):,} train)"
    return f"{int(budget):,} labels"


# ---------------------------------------------------------------- style
def style(ax, xgrid=True):
    ax.grid(True, axis="x" if xgrid else "y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=AXIS, labelcolor=INK, labelsize=7.4, length=2.4, width=0.6)


def header(fig, title, subtitle):
    height = fig.get_figheight()
    fig.text(0.008, 1 - 0.13 / height, title, fontsize=9.5, fontweight="bold", color=INK, va="top")
    fig.text(
        0.008, 1 - 0.30 / height, subtitle, fontsize=8, color=INK_SOFT, va="top", linespacing=1.4
    )


LEGENDS: dict = {}
CAPTIONS: dict = {}


def save(fig, name):
    if name in LEGENDS:
        fig.legend(
            handles=LEGENDS[name],
            loc="upper center",
            bbox_to_anchor=(0.55, 0.932),
            ncol=4,
            frameon=False,
            fontsize=7.6,
            handlelength=1.9,
            columnspacing=1.8,
        )
    path = save_figure(fig, name, caption=CAPTIONS.get(name))
    print(f"  {path.relative_to(ROOT)}")


# ---------------------------------------------------------------- figures
def floor(frame, bench, budget):
    return contrast(frame, bench, [REFERENCE_25K[0]], [REFERENCE_25K[1]], budget)


def fig_headline(frame):
    """One panel per benchmark at its largest budget: gain over no pretraining."""
    picks = {"origin": 5000.0, "vapor": ALL, "vapor_repaired": ALL, "ptp1b": ALL}
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 3.4))
    fig.subplots_adjust(left=0.232, right=0.99, top=0.715, bottom=0.195, wspace=0.14)
    header(
        fig,
        "Who wins, at the largest label budget of each benchmark",
        "Improvement over the same network trained from scratch, paired over the ten splits, "
        "with a 95% interval.\nRight is better in every panel; axes are in each benchmark's own "
        "units.",
    )
    for col, (mark, (bench, budget)) in enumerate(zip("abcd", picks.items(), strict=True)):
        ax = axes[col]
        spec = BENCHMARKS[bench]
        labels = []
        for row, (label, arms, colour, marker) in enumerate(HEADLINE):
            mean, half, n = contrast(frame, bench, arms, ["scratch"], budget)
            labels.append(label)
            # A fingerprint forest cannot count atoms, and on vapour pressure it is a
            # full unit behind. Drawn, it would set the axis and hide every other row.
            off_scale = arms == ["forest"] and bench.startswith("vapor") and n > 0
            if n == 0 or off_scale:
                ax.text(
                    0.5,
                    row,
                    f"off this scale: {mean:+.2f}" if off_scale else "not run on this benchmark",
                    transform=ax.get_yaxis_transform(),
                    fontsize=7.2,
                    color=INK_SOFT,
                    va="center",
                    ha="center",
                    style="italic",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                    zorder=5,
                )
                continue
            ax.errorbar(
                mean,
                row,
                xerr=half,
                fmt=marker,
                color=colour,
                ms=4.5,
                lw=1.3,
                mec="white",
                mew=0.7,
                capsize=0,
            )
        ref, _, _ = contrast(frame, bench, ["chemprop_descriptors"], ["scratch"], budget)
        ax.axvline(0, color=INK, lw=0.9)
        ax.axvline(ref, color=NEUTRAL, lw=0.9, ls=(0, (3.5, 2)))
        ax.set_yticks(range(len(HEADLINE)))
        ax.set_yticklabels(labels if col == 0 else [], fontsize=7.8, color=INK)
        ax.invert_yaxis()
        ax.set_title(
            f"({mark}) {spec['short']}\n"
            f"{'all labels' if budget == ALL else f'{int(budget):,} labels'}"
            + (f", {spec['splits']}" if spec.get("splits") else ""),
            loc="left",
            fontsize=8.2,
            fontweight="bold",
            color=INK,
        )
        ax.set_xlabel(spec["unit"].split(" (")[0], fontsize=7.6, color=INK_SOFT, labelpad=3)
        style(ax)
    fig.text(
        0.008,
        0.018,
        "Dashed line: Chemprop given the 1,613 Mordred descriptors CheMeleon is pretrained to "
        "predict. Differences in error are sign-flipped,\nso right is better throughout.",
        fontsize=7.4,
        color=INK_SOFT,
        linespacing=1.45,
    )
    save(fig, "report_headline")


def grid(frame, title, subtitle, footer, name, draw_cell, xlabel_fn):
    fig, axes = plt.subplots(len(BENCHMARKS), 4, figsize=(PAGE, 9.4))
    left = 0.235 if draw_cell.__name__ != "size_cell" else 0.115
    top = 0.885 if draw_cell.__name__ != "size_cell" else 0.855
    fig.subplots_adjust(left=left, right=0.975, top=top, bottom=0.10, hspace=0.46, wspace=0.14)
    header(fig, title, subtitle)
    for row, bench in enumerate(BENCHMARKS):
        spec = BENCHMARKS[bench]
        cells = []
        for col in range(4):
            ax = axes[row, col]
            if col >= len(spec["budgets"]):
                ax.axis("off")
                continue
            budget = spec["budgets"][col]
            draw_cell(ax, bench, budget, col == 0)
            ax.set_title(budget_label(frame, bench, budget), loc="left", fontsize=8.4, color=INK)
            style(ax, xgrid=draw_cell.__name__ != "size_cell")
            cells.append(ax)
        # one scale across a row, so budgets can be compared by eye
        lims = [a.get_xlim() if draw_cell.__name__ != "size_cell" else a.get_ylim() for a in cells]
        lo, hi = min(v[0] for v in lims), max(v[1] for v in lims)
        for a in cells:
            if draw_cell.__name__ == "size_cell":
                a.set_ylim(lo, hi)
                if a is not cells[0]:
                    a.set_yticklabels([])
            else:
                bound = max(abs(lo), abs(hi))
                a.set_xlim(-bound, bound)
        cells[-1].set_xlabel(xlabel_fn(spec), fontsize=7.4, color=INK_SOFT, loc="right")
        box = axes[row, 0].get_position()
        fig.text(
            0.008,
            (box.y0 + box.y1) / 2,
            spec["short"] + (f"\n{spec['splits']} splits" if spec.get("splits") else ""),
            rotation=90,
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color=INK,
        )
    fig.text(0.008, 0.008, footer, fontsize=7.4, color=INK_SOFT, linespacing=1.45)
    save(fig, name)


def fig_size(frame):
    def size_cell(ax, bench, budget, first):
        means, halves = [], []
        for size in SIZES:
            m, h, _ = contrast(frame, bench, LADDER[size], ["scratch"], budget)
            means.append(m)
            halves.append(h)
        means, halves = np.array(means), np.array(halves)
        ax.fill_between(SIZES, means - halves, means + halves, color=BLUE, alpha=0.15, lw=0)
        ax.plot(SIZES, means, color=BLUE, lw=1.2, marker="o", ms=3.6, mec="white", mew=0.6)
        m, h, n = contrast(frame, bench, ["released"], ["scratch"], budget)
        if n:
            ax.errorbar(
                944000, m, yerr=h, fmt="s", color=BLUE, ms=4.5, mec="white", mew=0.7, lw=1.3
            )
        ref, _, _ = contrast(frame, bench, ["chemprop_descriptors"], ["scratch"], budget)
        ax.axhline(0, color=INK, lw=0.9)
        ax.axhline(ref, color=NEUTRAL, lw=0.9, ls=(0, (3.5, 2)))
        ax.set_xscale("log")
        ax.set_xticks([500, 5000, 25000, 100000, 944000])
        ax.set_xticklabels(["500", "5k", "25k", "100k", "944k\nreleased"])
        if first:
            ax.set_ylabel("better than no pretraining", fontsize=7.8, color=INK_SOFT)

    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            color=BLUE,
            lw=1.2,
            marker="o",
            ms=3.6,
            mec="white",
            label="PubChem at this size",
        ),
        Line2D([], [], color=BLUE, lw=0, marker="s", ms=4.5, label="Released CheMeleon, 944k"),
        Line2D([], [], color=NEUTRAL, lw=0.9, ls=(0, (3.5, 2)), label="Chemprop + descriptors"),
        Line2D([], [], color=INK, lw=0.9, label="no pretraining"),
    ]
    LEGENDS["report_size"] = handles
    grid(
        frame,
        "How much pretraining data do you need?  The PubChem size ladder",
        "CheMeleon pretrained on 500 to 100,000 PubChem molecules, two draws per size, minus "
        "the same network with no pretraining.\nUp is better in every panel.",
        "Shaded band and bars: 95% interval over the ten paired splits. Dashed line: Chemprop "
        "given the 1,613 Mordred descriptors.\nDifferences in error are sign-flipped, so up is "
        "better throughout. Each row of panels shares one y scale.",
        "report_size",
        size_cell,
        lambda spec: f"pretraining molecules (log scale)   |   y: {spec['unit']}",
    )


def fig_composition(frame):
    def composition_cell(ax, bench, budget, first):
        mean_f, half_f, _ = floor(frame, bench, budget)
        ax.axvspan(-half_f, half_f, color=GRID, alpha=0.9, lw=0)
        for row, (_label, arms, colour, marker) in enumerate(COMPOSITION):
            m, h, n = contrast(frame, bench, arms, REFERENCE_25K, budget)
            if n:
                ax.errorbar(
                    m, row, xerr=h, fmt=marker, color=colour, ms=4.5, mec="white", mew=0.7, lw=1.3
                )
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_yticks(range(len(COMPOSITION)))
        ax.set_yticklabels([c[0] for c in COMPOSITION] if first else [], fontsize=7.6, color=INK)
        ax.set_ylim(len(COMPOSITION) - 0.5, -0.5)

    grid(
        frame,
        "Does the composition of the corpus matter?  Every 25,000-molecule corpus against PubChem",
        "Each mark: a 25,000-molecule corpus, three draws, minus a general PubChem draw of the "
        "same size, two draws, on the same\nnetwork, paired over the ten splits. Right means "
        "the corpus beats PubChem.",
        "Grey band: the noise floor, how far apart two general PubChem draws land (95% "
        "half-width of draw 0 minus draw 1). A mark inside the band\nis indistinguishable from "
        "redrawing PubChem. Differences in error are sign-flipped, so right is better "
        "throughout. Each row shares one x scale.",
        "report_composition",
        composition_cell,
        lambda spec: f"better than PubChem 25k →   {spec['unit']}",
    )


def fig_floor(frame):
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 3.1), gridspec_kw={"width_ratios": [4, 4, 4, 3]})
    fig.subplots_adjust(left=0.062, right=0.965, top=0.72, bottom=0.275, wspace=0.42)
    header(
        fig,
        "The noise floor: how different are two random draws of the same corpus?",
        "PubChem 25k draw 0 minus draw 1, paired over the ten splits. Nothing but chance "
        "separates them, so the interval should contain zero,\nand its half-width is the "
        "smallest effect the design can resolve.",
    )
    failures: list[str] = []
    for mark, ax, (bench, spec) in zip("abcd", axes, BENCHMARKS.items(), strict=True):
        for i, budget in enumerate(spec["budgets"]):
            m, h, _ = floor(frame, bench, budget)
            fails = abs(m) > h
            ax.errorbar(
                i,
                m,
                yerr=h,
                fmt="o",
                color=NEUTRAL if not fails else ORANGE,
                ms=8,
                mec="white",
                mew=1.2,
                lw=2,
            )
            ax.annotate(
                f"±{h:.3g}",
                xy=(i, m + h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=6.8,
                color=INK_SOFT,
            )
            if fails:
                failures.append(f"({mark}) at {int(budget):,} labels")
        ax.axhline(0, color=INK, lw=1)
        ax.set_xticks(range(len(spec["budgets"])))
        ax.set_xticklabels(
            ["all" if b == ALL else f"{int(b):,}" for b in spec["budgets"]], fontsize=7.6
        )
        ax.set_xlabel("labels used to fine-tune", fontsize=7.6, color=INK_SOFT, labelpad=2)
        ax.set_xlim(-0.5, len(spec["budgets"]) - 0.5)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.10 * (hi - lo), hi + 0.36 * (hi - lo))
        name = spec["short"] + (f", {spec['splits']}" if spec.get("splits") else "")
        ax.set_title(
            f"({mark}) {name}", loc="left", fontsize=8.2, fontweight="bold", color=INK, pad=7
        )
        ax.set_ylabel(spec["unit"].split(" (")[0], fontsize=7.6, color=INK_SOFT, labelpad=2)
        style(ax, xgrid=False)
    if failures:
        fig.text(
            0.008,
            0.015,
            "Orange, " + " and ".join(failures) + ": the interval excludes zero, so two draws "
            "of one corpus differ and that cell cannot be read as a corpus effect.\nRepairing "
            "the vapour-pressure splits removes the only such cell; every interval in (c) "
            "contains zero.",
            fontsize=7.2,
            color=ORANGE,
            linespacing=1.45,
        )
    save(fig, "report_noise_floor")


# ---------------------------------------------------------------- numbers
def write_numbers(frame):
    out = [
        "# Numbers behind RESULTS.md",
        "",
        "Generated by `scripts/plot_results_report.py`. Differences are paired over 10 splits, "
        "oriented so + is better, with the 95% half-width after ±.",
        "",
    ]
    groups = [
        ("No pretraining", ["scratch"]),
        ("Chemprop (no descriptors)", ["chemprop"]),
        ("Chemprop + descriptors", ["chemprop_descriptors"]),
        ("Morgan + forest", ["forest"]),
    ]
    groups += [(f"PubChem {s:,}", LADDER[s]) for s in SIZES] + [("Released 944k", ["released"])]
    groups += [(c[0], c[1]) for c in COMPOSITION]
    for bench, spec in BENCHMARKS.items():
        out += [
            f"## {spec['title']}",
            "",
            f"### Absolute score ({spec['abs_unit']}; "
            f"{'higher' if spec['higher'] else 'lower'} is better)",
            "",
        ]
        out.append(
            "| Encoder | "
            + " | ".join(budget_label(frame, bench, b) for b in spec["budgets"])
            + " |"
        )
        out.append("|---|" + "---|" * len(spec["budgets"]))
        for label, arms in groups:
            vals = [absolute(frame, bench, arms, b) for b in spec["budgets"]]
            if all(np.isnan(v) for v in vals):
                continue
            out.append(
                f"| {label} | "
                + " | ".join("—" if np.isnan(v) else f"{v:.3f}" for v in vals)
                + " |"
            )
        for heading, base in (
            ("vs no pretraining", ["scratch"]),
            ("vs Chemprop + descriptors", ["chemprop_descriptors"]),
            ("vs PubChem 25k", REFERENCE_25K),
        ):
            out += ["", f"### Difference {heading} ({spec['unit']})", ""]
            out.append(
                "| Encoder | "
                + " | ".join(budget_label(frame, bench, b) for b in spec["budgets"])
                + " |"
            )
            out.append("|---|" + "---|" * len(spec["budgets"]))
            for label, arms in groups:
                if arms == base:
                    continue
                cells = []
                for b in spec["budgets"]:
                    m, h, n = contrast(frame, bench, arms, base, b)
                    if n == 0:
                        cells.append("—")
                    else:
                        mark = " **✓**" if m - h > 0 else (" ✗" if m + h < 0 else "")
                        cells.append(f"{m:+.3f} ± {h:.3f}{mark}")
                if all(c == "—" for c in cells):
                    continue
                out.append(f"| {label} | " + " | ".join(cells) + " |")
        out += [
            "",
            "### Noise floor (PubChem 25k draw 0 − draw 1)",
            "",
            "| Budget | Mean | Half-width | Contains zero? |",
            "|---|---|---|---|",
        ]
        for b in spec["budgets"]:
            m, h, _ = floor(frame, bench, b)
            out.append(
                f"| {budget_label(frame, bench, b)} | {m:+.3f} | {h:.3f} | "
                f"{'yes' if abs(m) <= h else '**NO — fails**'} |"
            )
        out.append("")
    out.append("✓ = interval entirely above zero (better); ✗ = entirely below (worse).")
    NUMBERS.write_text("\n".join(out) + "\n")
    print(f"  {NUMBERS.relative_to(ROOT)}")


def main():
    use()
    frame = load()
    fig_headline(frame)
    fig_size(frame)
    fig_composition(frame)
    fig_floor(frame)
    write_numbers(frame)


if __name__ == "__main__":
    main()
