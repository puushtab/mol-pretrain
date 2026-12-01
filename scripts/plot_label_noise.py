"""How much the labels disagree with themselves, beside the effects we chase.

    NC_DATA_DIR=... .venv/bin/python scripts/plot_label_noise.py

`scripts/plot_noise_budget.py` draws the noise that belongs to the models: the
split, the pretraining draw, the training seed. This draws the noise that
belongs to the data, and puts the project's two effects against it.

Every mark in a panel is a magnitude in that benchmark's own units:

    labels disagree by     the spread of one measurement around its molecule's
                           value, from docs/results/per-run/label-noise.json
    best model is wrong by the lowest mean score any arm reached at full
                           labels, which is a minimum over many arms and so is
                           optimistic; the arm is named under the panel
    pretraining moves      the untrained encoder minus PubChem pretraining
    COCONUT instead        COCONUT pretraining minus PubChem pretraining

THE GREY LINE IS NOT A BOUND ON MODEL ERROR, and nothing here says it is. It is
measured on the few molecules a benchmark happens to repeat, and where a
benchmark's label is already an average of several measurements that label is
quieter than one measurement, so a model can and does score below the line.
What the line says is narrower and still worth knowing: this is how much the
measurements behind the labels disagree with one another.

The evidence differs by benchmark and the drawing differs with it. A benchmark
whose repeats are real measurements gets a line and a shaded region. A
stereoisomer bound is an UPPER bound on the noise, so it gets a line and an
arrow and no shaded region, because the true value is somewhere below it. A
benchmark with no repeat at all gets no line, and says so.

The classification benchmarks are a separate panel on a separate axis, because
a contested label is a share of molecules and not an error in the label's
units. Both shares are over every molecule in their benchmark, so the two bars
mean the same thing.

Writes docs/figures/label_noise.{pdf,png}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_stage_d_slides as slides  # noqa: E402
from _figstyle import (  # noqa: E402
    BLUE,
    GREY,
    INK,
    MUTED,
    PAGE,
    VERMILLION,
    note,
    save,
    use,
)
from _figstyle import grid as thin_grid  # noqa: E402
from natural_compounds.paths import ROOT  # noqa: E402

NOISE = ROOT / "docs" / "results" / "per-run" / "label-noise.json"
PUBCHEM = [f"pubchem_noleak_n25000_s{i}" for i in range(3)]
COCONUT = [f"coconut_noleakskel_n25000_s{i}" for i in range(3)]
LOW = 5e-4  # left end of every panel, chosen so a null effect is still drawn

PANELS = [
    ("ESOL", "ESOL, solubility", "RMSE, log(mol/L)", "stage_d:esol"),
    ("Lipophilicity", "Lipophilicity, logD", "RMSE, logD", "stage_d:lipophilicity"),
    ("PTP1B inhibition", "PTP1B inhibition", "RMSE, potency units", "runs:finetune_bench:ptp1b"),
    (
        "Vapour pressure",
        "Vapour pressure",
        "RMSE, log10 mmHg",
        "runs:finetune_vp_clustered:vapor_pressure_clustered",
    ),
]
ROWS = [
    ("noise", "two measurements of\none molecule differ by", GREY, "o"),
    ("model", "the best model is\nstill wrong by", INK, "s"),
    ("pretraining", "pretraining on PubChem\nmoves the score by", BLUE, "D"),
    ("corpus", "COCONUT instead of\nPubChem moves it by", VERMILLION, "^"),
]
# How much of a line to believe, by the evidence behind it.
SOLID = {"repeat measurements", "duplicate rows"}


def interval(values: np.ndarray) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        return float(values.mean()), float("nan")
    return float(values.mean()), float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5)


def per_split(frame: pd.DataFrame, arms: list[str]) -> np.ndarray:
    """One score per split, the draws of a corpus averaged inside the split."""
    block = frame[frame["arm"].isin(arms)]
    return block.groupby("seed")["value"].mean().sort_index().to_numpy()


def from_runs(directory: str, task: str) -> dict:
    frame = pd.read_csv(ROOT / "runs" / directory / "results_per_run.csv", low_memory=False)
    frame = frame[(frame.task == task) & frame.label_count.isna()]
    arms = {
        "pubchem": per_split(frame, PUBCHEM),
        "coconut": per_split(frame, COCONUT),
        "scratch": per_split(frame, ["scratch"]),
    }
    scored = {a: per_split(frame, [a]) for a in sorted(frame["arm"].unique())}
    best = min(scored, key=lambda a: scored[a].mean())
    arms["best"], arms["best_name"], arms["arms_compared"] = scored[best], best, len(scored)
    return arms


def from_stage_d(task: str) -> dict:
    cells, missing = slides.sd.load_cells(
        ROOT / "runs" / "finetune_stage_d",
        ROOT / "runs" / "finetune_record",
        allow_incomplete=False,
    )
    if missing:
        raise SystemExit(f"Stage D is not complete: {missing}")
    cells = slides.with_released(cells, ROOT / "runs" / "finetune_record")
    column = (
        slides.lipophilicity_scores() if task == "lipophilicity" else slides.arm_scores(cells, task)
    )
    if column is None:
        raise SystemExit("no complete set of lipophilicity cells")
    arms = {k: column[k].to_numpy() for k in ("pubchem", "coconut", "scratch")}
    best = min(column, key=lambda k: column[k].mean())
    arms["best"] = column[best].to_numpy()
    arms["best_name"], arms["arms_compared"] = best, len(column)
    return arms


BEST_NAMES = {
    "chemprop": "Chemprop",
    "chemprop_descriptors": "Chemprop + descriptors",
    "released": "released CheMeleon",
    "scratch": "untrained encoder",
    "scratch_descriptors": "untrained encoder + descriptors",
}


def measurements(source: str) -> dict:
    kind, *rest = source.split(":")
    arms = from_stage_d(rest[0]) if kind == "stage_d" else from_runs(rest[0], rest[1])
    pretrain = interval(arms["scratch"] - arms["pubchem"])
    corpus = interval(arms["coconut"] - arms["pubchem"])
    name = arms["best_name"]
    return {
        "model": interval(arms["best"]),
        # Drawn as a magnitude; the sign is in the project's other figures.
        "pretraining": (abs(pretrain[0]), pretrain[1]),
        "corpus": (abs(corpus[0]), corpus[1]),
        "best_name": BEST_NAMES.get(name, name.replace("_", " ")),
        "arms_compared": arms["arms_compared"],
    }


def bar(pair: tuple[float, float]) -> tuple[float, float]:
    """Interval ends for a magnitude, folded at zero where the sign flips."""
    centre, half = abs(pair[0]), pair[1]
    if not np.isfinite(half):
        return centre, centre
    return max(centre - half, LOW), centre + half


def main() -> None:
    use()
    if not NOISE.exists():
        raise SystemExit(f"{NOISE} is missing; run scripts/label_noise.py first")
    loaded = json.loads(NOISE.read_text())
    # A benchmark can carry more than one kind of evidence. Take the strongest:
    # two laboratories beat two rows, and both beat a stereoisomer pair.
    strength = ["repeat measurements", "duplicate rows", "stereoisomers", "no replicate"]
    records: dict[str, dict] = {}
    for r in loaded:
        if r["measure"] not in ("molecule_averaged_sd", "none"):
            continue
        held = records.get(r["benchmark"])
        if held is None or strength.index(r["kind"]) < strength.index(held["kind"]):
            records[r["benchmark"]] = r
    contested = sorted(
        (r for r in loaded if r["measure"] == "share_contested"),
        key=lambda r: r["value"],
        reverse=True,
    )

    fig = plt.figure(figsize=(1.5 * PAGE, 6.3))
    grid = fig.add_gridspec(
        1,
        5,
        width_ratios=[1, 1, 1, 1, 0.78],
        left=0.163,
        right=0.988,
        top=0.82,
        bottom=0.345,
        wspace=0.20,
    )
    axes = [fig.add_subplot(grid[0, i]) for i in range(4)]
    best_names = []

    for mark, ax, (key, name, unit, source) in zip("abcd", axes, PANELS, strict=True):
        found = measurements(source)
        record = records[key]
        best_names.append(f"({mark}) {found['best_name']} of {found['arms_compared']}")
        values = {
            "model": (found["model"][0], *bar(found["model"])),
            "pretraining": (found["pretraining"][0], *bar(found["pretraining"])),
            "corpus": (found["corpus"][0], *bar(found["corpus"])),
        }
        floor = record["value"]
        solid = record["kind"] in SOLID
        if np.isfinite(floor):
            if solid:
                # Only where the repeats are real measurements does the region
                # below the line mean anything.
                ax.axvspan(LOW, floor, color="#F4F4F4", lw=0, zorder=0)
            ax.axvline(floor, color=GREY, lw=1.1, ls=(0, (4, 2)), zorder=2)
            values["noise"] = (floor, record["low"], record["high"])

        for y, (row, _label, colour, marker) in enumerate(ROWS):
            if row not in values:
                ax.text(
                    LOW * 2.2,
                    y,
                    "no repeat measurement\nin this benchmark's source",
                    fontsize=7.2,
                    color=MUTED,
                    style="italic",
                    va="center",
                    ha="left",
                    linespacing=1.3,
                )
                continue
            centre, low, high = values[row]
            low = max(low, LOW)
            ax.plot([low, high], [y, y], color=colour, lw=1.3, zorder=3, solid_capstyle="butt")
            # An upper bound is drawn open, with an arrow: the true value is
            # somewhere below it, and a filled dot would claim otherwise.
            upper_bound = row == "noise" and not solid
            ax.plot(
                [centre],
                [y],
                marker=marker,
                ms=7,
                ls="none",
                mec=colour,
                mfc="white" if upper_bound else colour,
                mew=1.4,
                zorder=4,
            )
            if upper_bound:
                ax.annotate(
                    "",
                    xy=(low * 0.4, y),
                    xytext=(low, y),
                    arrowprops={"arrowstyle": "->", "color": colour, "lw": 1.2},
                )

        ax.set_xscale("log")
        ax.set_ylim(len(ROWS) - 0.5, -0.5)
        ax.set_yticks(range(len(ROWS)))
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(LOW, 2.0)
        ax.xaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1.0]))
        ax.set_xticklabels(["0.001", "0.01", "0.1", "1"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        thin_grid(ax)
        tag = "" if solid or not np.isfinite(floor) else "  ·  upper bound"
        ax.set_title(
            f"({mark}) {name}", loc="left", pad=16, color=INK, fontweight="bold", fontsize=8.8
        )
        ax.text(
            0, 1.025, unit + tag, transform=ax.transAxes, fontsize=7.4, color=MUTED, va="bottom"
        )
        ax.set_xlabel("size, log scale", fontsize=8.2, color=MUTED, labelpad=4)

    first = axes[0]
    for y, (_row, label, _colour, _marker) in enumerate(ROWS):
        first.text(
            -0.055,
            y,
            label,
            transform=first.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8,
            color=INK,
            linespacing=1.35,
        )

    # The classification benchmarks: a share, not an error, so a separate axis.
    ax = fig.add_subplot(grid[0, 4])
    span = max(r["high"] for r in contested) * 100 * 1.12
    for y, record in enumerate(contested):
        ax.plot(
            [record["low"] * 100, record["high"] * 100], [y, y], color=VERMILLION, lw=1.3, zorder=3
        )
        ax.plot(
            [record["value"] * 100],
            [y],
            marker="o",
            ms=7,
            ls="none",
            mec=VERMILLION,
            mfc=VERMILLION,
            zorder=4,
        )
        # Above the bar, not past its end: at 3.8% the origin bar already
        # reaches the right of a narrow panel and its name would run off.
        ax.text(
            0.02 * span,
            y - 0.34,
            record["benchmark"],
            fontsize=8,
            color=INK,
            va="center",
            ha="left",
        )
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xlim(0, span)
    thin_grid(ax)
    ax.set_title(
        "(e) contested labels", loc="left", pad=16, color=INK, fontweight="bold", fontsize=8.8
    )
    ax.text(
        0,
        1.025,
        "share of all molecules",
        transform=ax.transAxes,
        fontsize=7.4,
        color=MUTED,
        va="bottom",
    )
    ax.set_xlabel("per cent", fontsize=8.2, color=MUTED, labelpad=4)

    centre = (axes[0].get_position().x0 + ax.get_position().x1) / 2
    fig.text(
        centre,
        0.985,
        "How much the labels disagree with themselves, and how much we are chasing",
        fontsize=10.5,
        fontweight="bold",
        color=INK,
        va="top",
        ha="center",
    )
    fig.text(
        centre,
        0.945,
        "The grey line is how far apart two measurements of one molecule are. It is not a floor "
        "under the model: see the note.",
        fontsize=8.4,
        color=MUTED,
        va="top",
        ha="center",
    )
    fig.legend(
        handles=[
            Line2D(
                [], [], color=GREY, lw=1.1, ls=(0, (4, 2)), label="the labels' own disagreement"
            ),
            Line2D(
                [],
                [],
                color=GREY,
                marker="o",
                ls="none",
                ms=6,
                mfc="white",
                mew=1.4,
                label="open: an upper bound on it",
            ),
            Line2D(
                [], [], color=INK, marker="s", ls="none", ms=6, label="best model at full labels"
            ),
            Line2D([], [], color=BLUE, marker="D", ls="none", ms=6, label="effect of pretraining"),
            Line2D(
                [], [], color=VERMILLION, marker="^", ls="none", ms=6, label="effect of the corpus"
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(centre, 0.225),
        ncol=5,
        fontsize=8,
        handlelength=2.0,
        handletextpad=0.5,
        columnspacing=1.6,
    )
    evidence = ";  ".join(
        f"{key.split(',')[0]}, {records[key]['kind']}"
        + (
            ""
            if records[key]["kind"] == "no replicate"
            else f", {records[key]['informative']} of {records[key]['molecules']} differ"
        )
        for key, *_ in PANELS
    )
    esol, ptp1b = records["ESOL"], records["PTP1B inhibition"]
    note(
        fig,
        "The grey line is measured from the data alone, never from a run, and it is NOT a bound "
        "on what a model can score: where a benchmark's label is already\n"
        "an average of several measurements that label is quieter than one measurement, and the "
        "line rests on the few molecules a benchmark happens to repeat.\n"
        "The evidence behind each line, with the molecules whose repeats actually differ:\n"
        + evidence
        + ".\n"
        "It is fragile where that count is small: drop ESOL's single widest pair and its line "
        f"falls from {esol['value']:.2f} to {esol['without_any_one_molecule_low']:.2f}, while "
        f"PTP1B's stays within {ptp1b['without_any_one_molecule_low']:.2f} to "
        f"{ptp1b['without_any_one_molecule_high']:.2f}.\n"
        "Bars on that mark are a bootstrap over molecules, which undercovers at these counts; "
        "the other three are 95% intervals over the splits. The best model is the\n"
        "lowest of every arm run, so it is optimistic. Panel (e) counts molecules the data "
        "itself contradicts, as a share of all of them: a share, not an error.",
        y=0.012,
    )
    caption = (
        "For each benchmark, how far apart two measurements of the same molecule are, drawn "
        "beside the best model's error at full labels and the two effects the project tests, as "
        "magnitudes in that benchmark's own units on a logarithmic axis. The grey line is not a "
        "bound on model error: it is measured only on the molecules a benchmark repeats, and "
        "where a label is already an average of several measurements that label is quieter than "
        "one measurement, so a model can score below it. A filled marker and a shaded region "
        "mark a line resting on real repeat measurements; an open marker with an arrow marks a "
        "stereoisomer upper bound, whose true value lies below it; vapour pressure gets no line "
        "because its source file holds one record per structure. Intervals on that mark are a "
        "bootstrap over molecules, which undercovers at these counts, and 95% Student-t "
        "intervals over the splits for the rest. The best model is the lowest-scoring arm of "
        "every arm run, so it is an optimistic estimate. Panel (e) carries the two "
        "classification benchmarks, as the share of all their molecules whose label the data "
        "itself contradicts; only molecules listed more than once can be checked that way, so "
        "both are lower bounds."
    )
    print(save(fig, "label_noise", caption=caption))
    print("  best arms: " + ", ".join(best_names))
    for key, *_ in PANELS:
        r = records[key]
        value = "none" if not np.isfinite(r["value"]) else f"{r['value']:.3f}"
        print(f"  {key:<18} {value:<8} {r['kind']}")


if __name__ == "__main__":
    main()
