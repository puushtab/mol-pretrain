"""Stage D in the house style: raw scores against Chemprop + descriptors.

    .venv/bin/python scripts/plot_stage_d_raw.py

The same comparison as docs/figures/stage_d_slide_scores.png, drawn the way
docs/figures/raw_final.png is drawn: one row per pretraining corpus, one panel
per benchmark, raw scores rather than gains, and Chemprop given the 1,613
Mordred descriptors as the dashed reference every row is measured against.

A filled marker means that row's paired difference against Chemprop +
descriptors, split by split, has a 95 per cent interval that excludes zero. An
open marker means it does not. The bars are the spread of a mean over the five
splits, which every row shares, so overlapping bars are not a tie; the marker
carries the verdict.

The untrained encoder is drawn as a row, not as a baseline: nothing here is
scored relative to it.

The figure is 1.5 times the page width and each panel's x range is twice what
autoscaling picks (zoom_out), so small gaps are not blown up to fill a panel.

Writes docs/figures/stage_d_raw.{pdf,png}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_stage_d_slides as slides  # noqa: E402
from _figstyle import (  # noqa: E402  # noqa: E402
    BLUE,
    GREEN,
    GREY,
    INK,
    MUTED,
    PAGE,
    VERMILLION,
    note,
    save,
    use,
    zoom_out,
)
from _figstyle import grid as thin_grid  # noqa: E402
from natural_compounds.paths import DATA_PROCESSED, ROOT, resolve_source  # noqa: E402

NAVY, OLIVE, RED = "#003A5D", "#7A6A00", "#A3262A"
REFERENCE = "chemprop_descriptors"
AVERAGE_CACHE = ROOT / "docs" / "results" / "per-run" / "mean-predictor-stage-d.json"
# 1.5 times the page width; the row-label column keeps its 2.1 inches and the
# panels take all the extra room.
WIDTH = 1.5 * PAGE

# (column key in slides.COLUMNS, row label, size note, colour, marker)
ROWS = [
    ("released", "Released CheMeleon", "PubChem, 944k", NAVY, "s"),
    ("pubchem", "PubChem, general", "25k", BLUE, "o"),
    ("coconut", "COCONUT, natural products", "25k", VERMILLION, "D"),
    ("zinc_nplike", "ZINC, natural-product-like", "25k", GREEN, "^"),
    ("zinc_general", "ZINC, general", "25k", OLIVE, "v"),
    ("scratch", "Nothing", "untrained encoder", GREY, "X"),
]
# (key, panel title, unit line, higher is better)
PANELS = [
    ("esol", "ESOL, solubility", "RMSE, log(mol/L)", False),
    ("bbbp", "BBBP, blood-brain barrier", "AUROC", True),
    ("lipophilicity", "Lipophilicity, logD", "RMSE, logD", False),
]


def average_predictor(task: str, splits: int) -> float | None:
    """RMSE of always predicting the mean training label, over the drawn splits.

    The yardstick a regression score has to beat to mean anything. Cached,
    because it reads the task file and the split files off the shared disk.
    """
    cached = json.loads(AVERAGE_CACHE.read_text()) if AVERAGE_CACHE.exists() else {}
    if task in cached:
        return cached[task]
    import yaml

    config = yaml.safe_load((ROOT / "configs" / "tasks" / f"{task}.yaml").read_text())
    if config["metric"] != "rmse":
        return None
    source = resolve_source(config["source"])
    folder = DATA_PROCESSED / "splits" / task
    if not source.exists() or not folder.exists():
        return None
    target = pd.read_csv(source)[config["target_columns"][0]].to_numpy(dtype=float)
    scores = []
    for seed in range(splits):
        split = json.loads((folder / f"seed{seed}.json").read_text())
        guess = np.nanmean(target[split["train"]])
        scores.append(float(np.sqrt(np.nanmean((target[split["test"]] - guess) ** 2))))
    cached[task] = float(np.mean(scores))
    AVERAGE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    AVERAGE_CACHE.write_text(json.dumps(dict(sorted(cached.items())), indent=2) + "\n")
    return cached[task]


def interval(values: np.ndarray) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        return float("nan"), float("nan")
    return float(values.mean()), float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5)


def main() -> None:
    use()
    cells, missing = slides.sd.load_cells(
        ROOT / "runs" / "finetune_stage_d",
        ROOT / "runs" / "finetune_record",
        allow_incomplete=False,
    )
    if missing:
        raise SystemExit(f"Stage D is not complete: {missing}")
    cells = slides.with_released(cells, ROOT / "runs" / "finetune_record")
    lipo = slides.lipophilicity_scores()
    if lipo is None:
        raise SystemExit("no complete set of lipophilicity cells; run slurm/lipophilicity.sbatch")
    scores = {
        task: (lipo if task == "lipophilicity" else slides.arm_scores(cells, task))
        for task, *_ in PANELS
    }
    splits = slides.sd.N_SPLITS

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 4.9))
    fig.subplots_adjust(
        left=0.305 * PAGE / WIDTH,
        right=1 - 0.015 * PAGE / WIDTH,
        top=0.79,
        bottom=0.375,
        wspace=0.14,
    )

    # Offsets in inches, so the labels stay put however wide the panels are.
    def nudge(points: float) -> ScaledTranslation:
        return ScaledTranslation(points / 72, 0, fig.dpi_scale_trans)

    ahead = behind = total = 0
    guesses: list[str] = []
    for mark, ax, (task, name, unit, higher) in zip("abc", axes, PANELS, strict=True):
        column = scores[task]
        reference, ref_half = interval(column[REFERENCE].to_numpy())
        ax.axvspan(reference - ref_half, reference + ref_half, color="#F1F1F1", lw=0, zorder=1)
        ax.axvline(reference, color=INK, lw=1.6, ls=(0, (4, 2)), zorder=2)
        for y, (key, _label, _size, colour, marker) in enumerate(ROWS):
            values = column[key].to_numpy()
            mean, half = interval(values)
            paired = values - column[REFERENCE].to_numpy()
            diff, diff_half = interval(paired)
            apart = abs(diff) > diff_half
            total += 1
            better = diff > 0 if higher else diff < 0
            ahead += apart and better
            behind += apart and not better
            ax.errorbar(mean, y, xerr=half, fmt="none", ecolor=colour, elinewidth=1.3, zorder=3)
            ax.plot(
                [mean],
                [y],
                marker=marker,
                ms=6.5,
                ls="none",
                mec=colour,
                mew=1.3,
                mfc=colour if apart else "white",
                zorder=4,
            )
        floor = average_predictor(task, splits)
        if floor is not None:
            low, high = ax.get_xlim()
            if floor < high + 0.25 * (high - low):
                ax.axvline(floor, color=RED, lw=1.4, ls=(0, (1, 1.6)), zorder=2)
                ax.set_xlim(low, max(high, floor + 0.06 * (high - low)))
                guesses.append(f"{name.split(',')[0]} {floor:.2f}, the dotted line")
            else:
                # Far off this scale: drawing it would flatten the whole panel.
                guesses.append(f"{name.split(',')[0]} {floor:.2f}")
        # After the guess line is placed, so the panel is exactly twice the range it
        # had before, and the line is on or off scale exactly as before.
        zoom_out(ax, 2.0, lower=0.0, upper=1.0 if higher else None)
        ax.set_ylim(len(ROWS) - 0.5, -0.5)
        ax.set_yticks(range(len(ROWS)))
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0, pad=14)
        ax.locator_params(axis="x", nbins=6)
        thin_grid(ax)
        ax.set_title(
            f"({mark}) {name.split(',')[0]}",
            loc="left",
            pad=17,
            color=INK,
            fontweight="bold",
            fontsize=8.8,
        )
        ax.text(
            0,
            1.025,
            f"all labels · {unit}",
            transform=ax.transAxes,
            fontsize=7.4,
            color=MUTED,
            va="bottom",
        )
        ax.set_xlabel(
            "AUROC   →  right is better" if higher else "←  left is better   RMSE",
            fontsize=9.5,
            fontweight="bold",
            color=INK,
            labelpad=5,
        )

    first = axes[0]
    first.text(
        0,
        1.025,
        "CheMeleon pretrained on:",
        transform=first.transAxes + nudge(-15),
        ha="right",
        va="bottom",
        fontsize=8,
        color=INK,
    )
    for y, (_key, label, size, _colour, _marker) in enumerate(ROWS):
        first.text(
            0,
            y - 0.17,
            label,
            transform=first.get_yaxis_transform() + nudge(-4),
            ha="right",
            va="center",
            fontsize=8,
            color=INK,
        )
        first.text(
            0,
            y + 0.2,
            size,
            transform=first.get_yaxis_transform() + nudge(-4),
            ha="right",
            va="center",
            fontsize=6.9,
            color=MUTED,
        )

    centre = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    fig.text(
        centre,
        0.99,
        "Stage D: pretraining corpora against Chemprop + descriptors",
        fontsize=9.5,
        fontweight="bold",
        color=INK,
        va="top",
        ha="center",
    )
    fig.legend(
        handles=[
            Line2D(
                [], [], color=INK, lw=1.6, ls=(0, (4, 2)), label="Chemprop + descriptors (average)"
            ),
            Patch(facecolor="#F1F1F1", edgecolor="none", label="grey band: its 95% interval"),
            Line2D(
                [],
                [],
                color=MUTED,
                marker="o",
                mfc=MUTED,
                lw=1.3,
                ms=6,
                label="a model: average score, 95% interval",
            ),
            Line2D(
                [],
                [],
                color=MUTED,
                marker="o",
                mfc=MUTED,
                ls="none",
                ms=6,
                label="filled: reliably different from Chemprop + desc.",
            ),
            Line2D(
                [],
                [],
                color=MUTED,
                marker="o",
                mfc="white",
                mew=1.3,
                ls="none",
                ms=6,
                label="open: not reliably different from Chemprop + desc.",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(centre, 0.175),
        ncol=2,
        fontsize=7.8,
        handlelength=2.2,
        handletextpad=0.5,
        columnspacing=1.3,
    )
    note(
        fig,
        f"One score per model. {ahead} of {total} rows are reliably better than Chemprop + "
        f"descriptors, {behind} reliably worse; the filled or open marker gives that verdict,\n"
        f"so a bar overlapping the grey band is not a tie. Averages are over the {splits} "
        "scaffold splits, pretraining draws averaged inside a split first.\n"
        "Always predicting the average training label scores " + ", ".join(guesses) + ".\n"
        "Corpora are 25,000 molecules, three draws each, with BBBP and ESOL molecules removed. "
        "Lipophilicity was added after they were built and was NOT\n"
        "part of that removal: 12 of its 4,200 molecules remain in COCONUT and 22 in PubChem, "
        "none in either ZINC arm.",
        y=0.012,
    )
    caption = (
        "Raw score of every Stage D arm at full labels on three benchmarks, beside Chemprop "
        "given the 1,613 Mordred descriptors (dashed line, grey band its 95% interval). Each "
        f"point is the mean over the {splits} frozen scaffold splits, with the three pretraining "
        "draws of a corpus averaged inside a split, and each bar is the 95% Student-t interval "
        "of that mean. A filled marker means the paired difference against Chemprop + "
        "descriptors has a 95% interval excluding zero; an open marker means it does not. "
        f"{ahead} of {total} rows are reliably better and {behind} reliably worse. The red "
        "dotted line is the RMSE of always predicting the mean training label. The untrained "
        "encoder is shown as a row for context; nothing is scored relative to it. The corpora "
        "had BBBP and ESOL molecules removed when they were built on 16 November; lipophilicity "
        "was screened and set aside at that time and was not part of the removal, so 12 of its "
        "4,200 molecules remain in COCONUT and 22 in PubChem, none in either ZINC arm."
    )
    print(save(fig, "stage_d_raw", caption=caption))
    for task, *_ in PANELS:
        line = "  ".join(f"{k}={scores[task][k].mean():.3f}" for k, *_ in ROWS)
        print(f"  {task:<14} {line}  | {REFERENCE}={scores[task][REFERENCE].mean():.3f}")


if __name__ == "__main__":
    main()
