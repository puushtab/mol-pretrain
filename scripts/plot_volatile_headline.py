"""Vapour pressure: where every volatile-selected model sits, by label budget.

    .venv/bin/python scripts/plot_volatile_headline.py

The slide that answers the volatile half of the project question. One panel
per label budget, on the repaired splits. Each row is a pretraining corpus and
each mark is how much it improves on the SAME network with no pretraining,
paired over the ten splits, with the sign of the error flipped so that right is
better. General PubChem corpora are on top, the corpora selected for volatility
underneath, so the comparison the question asks for is read straight down a
panel: a volatile corpus has helped only if its mark sits right of the general
corpus of the same size.

The dashed line is Chemprop given the descriptors, scored the same way.

THE FIGURE GROWS ON ITS OWN. Rows are drawn for whatever models have fine-tuning
results on disk. The two replication draws of the volatile-like corpus and the
three models selected by estimated boiling point (Joback) were still
pretraining when this script was written; when their scores land in
runs/finetune_vp_clustered, re-running this script adds them, and the title is
recomputed from the contrasts rather than written by hand, so it cannot go on
claiming a null that a new model has overturned.

The 25,000-molecule general row is the benchmark-free PubChem draw, built the
way the volatile arms were. No such draw was pretrained at 10,000 or 50,000, so
those rows are the plain general draws; `scripts/exposure_rescore.py` measured
that difference at no more than 0.02.

Writes docs/figures/volatile_headline.{pdf,png}.
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _figstyle import (  # noqa: E402  # noqa: E402
    BLUE,
    GREY,
    INK,
    MUTED,
    PAGE,
    PURPLE,
    note,
    save,
    title,
    use,
)
from _figstyle import grid as thin_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "finetune_vp_clustered" / "results_per_run.csv"
TASK = "vapor_pressure_clustered"

GENERAL = {
    10000: ["pubchem_n10000_s0", "pubchem_n10000_s1"],
    25000: [f"pubchem_noleak_n25000_s{i}" for i in range(3)],
    50000: ["pubchem_n50000_s0", "pubchem_n50000_s1"],
}
# (row label, candidate models, size of the general corpus it is judged against,
#  colour, marker). A row is drawn with whichever of its models have results.
ROWS = [
    ("General PubChem", "10,000", GENERAL[10000], None, BLUE, "o"),
    ("General PubChem", "25,000", GENERAL[25000], None, BLUE, "o"),
    ("General PubChem", "50,000", GENERAL[50000], None, BLUE, "o"),
    ("Pyrfume odorants", "8,319", ["pyrfume_noleakskel_n8319_s0"], 10000, PURPLE, "D"),
    (
        "PubChem, volatile-like",
        "10,000",
        ["pubchem_volatilelike_noleakskel_n10000_s0"],
        10000,
        PURPLE,
        "s",
    ),
    (
        "PubChem, volatile-like",
        "25,000",
        [f"pubchem_volatilelike_noleakskel_n25000_s{i}" for i in range(3)],
        25000,
        PURPLE,
        "s",
    ),
    (
        "PubChem, volatile-like",
        "50,000",
        ["pubchem_volatilelike_noleakskel_n50000_s0"],
        50000,
        PURPLE,
        "s",
    ),
    (
        "PubChem, lowest boiling point",
        "25,000",
        [f"pubchem_joback_noleakskel_n25000_s{i}" for i in range(3)],
        25000,
        PURPLE,
        "^",
    ),
]
BUDGETS = [(100.0, "100 labels"), (500.0, "500 labels"), (1000.0, "1,000 labels"), (-1.0, "all")]


def load() -> pl.DataFrame:
    if not RUNS.exists():
        raise SystemExit(f"{RUNS} is missing; score that directory with scripts/evaluate.py first")
    frame = pl.read_csv(RUNS, infer_schema_length=100000)
    return frame.filter(pl.col("task") == TASK).with_columns(
        pl.col("label_count").fill_null(-1.0).alias("budget")
    )


def per_split(frame: pl.DataFrame, arms: list[str], budget: float) -> pl.DataFrame:
    """One value per split: the models of a corpus averaged inside the split."""
    return (
        frame.filter(pl.col("arm").is_in(arms) & (pl.col("budget") == budget))
        .group_by("seed")
        .agg(pl.col("value").mean().alias("v"))
    )


def paired(frame, arms, against, budget) -> tuple[float, float, int]:
    """arms minus against, sign-flipped so that + is better, with a 95% half-width."""
    joined = per_split(frame, arms, budget).join(
        per_split(frame, against, budget), on="seed", suffix="_b"
    )
    values = ((joined["v"] - joined["v_b"]) * -1.0).to_numpy()
    n = len(values)
    if n < 2:
        raise SystemExit(f"only {n} split(s) for {arms} at budget {budget}")
    return (
        float(values.mean()),
        float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / n**0.5),
        n,
    )


def main() -> None:
    use()
    frame = load()
    scored = set(frame["arm"].unique().to_list())
    rows = []
    for label, size, models, against, colour, marker in ROWS:
        have = [m for m in models if m in scored]
        if have:
            rows.append((label, size, have, against, colour, marker))
    first_selected = next(i for i, row in enumerate(rows) if row[3] is not None)

    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 4.35))
    fig.subplots_adjust(left=0.262, right=0.99, top=0.79, bottom=0.225, wspace=0.13)

    splits = 0
    wins, losses, tested = [], [], 0
    for mark, ax, (budget, name) in zip("abcd", axes, BUDGETS, strict=True):
        reference, _, splits = paired(frame, ["chemprop_descriptors"], ["scratch"], budget)
        span = [0.0, reference]
        for y, (label, size, models, against, colour, marker) in enumerate(rows):
            mean, half, _ = paired(frame, models, ["scratch"], budget)
            span += [mean - half, mean + half]
            if len(models) > 1:
                singles = [paired(frame, [m], ["scratch"], budget)[0] for m in models]
                span += singles
                ax.scatter(
                    singles,
                    [y] * len(singles),
                    s=13,
                    marker=marker,
                    facecolor="white",
                    edgecolor=colour,
                    linewidth=0.7,
                    zorder=3,
                )
            ax.errorbar(
                mean,
                y,
                xerr=half,
                fmt=marker,
                color=colour,
                ms=4.6,
                lw=1.3,
                mec="white",
                mew=0.6,
                zorder=4,
            )
            if against is not None:
                # The comparison the question asks for: against general PubChem of that size.
                gap, gap_half, _ = paired(frame, models, GENERAL[against], budget)
                tested += 1
                if gap - gap_half > 0:
                    wins.append(f"{label} {size} at {name}: {gap:+.3f} ± {gap_half:.3f}")
                if gap + gap_half < 0:
                    losses.append(f"{label} {size} at {name}: {gap:+.3f} ± {gap_half:.3f}")
        ax.axvline(0, color=INK, lw=0.9, zorder=2)
        ax.axvline(reference, color=GREY, lw=0.9, ls=(0, (3.5, 2)), zorder=2)
        ax.axhline(first_selected - 0.5, color="#9A9A9A", lw=0.6, ls=(0, (1, 2)), zorder=1)
        low, high = min(span), max(span)
        pad = (high - low) * 0.08
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.locator_params(axis="x", nbins=4)
        thin_grid(ax)
        ax.set_title(f"({mark}) {name}", loc="left", pad=5, color=INK, fontweight="bold")

    first = axes[0]
    for y, (label, size, models, _against, _colour, _marker) in enumerate(rows):
        count = "1 model" if len(models) == 1 else f"{len(models)} models"
        first.text(
            -0.04,
            y - 0.16,
            label,
            transform=first.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8,
            color=INK,
        )
        first.text(
            -0.04,
            y + 0.2,
            f"{size} molecules · {count}",
            transform=first.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=6.9,
            color=MUTED,
        )
    box = first.get_position()
    rows_height = (box.y1 - box.y0) / len(rows)
    for text, lo, hi in (
        ("general", 0, first_selected),
        ("selected for volatility", first_selected, len(rows)),
    ):
        fig.text(
            0.012,
            box.y1 - rows_height * (lo + hi) / 2,
            text,
            rotation=90,
            ha="left",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=MUTED,
        )
    fig.text(
        0.626,
        0.142,
        "better than no pretraining  →    difference in RMSE, log10 mmHg  "
        "(each panel has its own scale)",
        fontsize=7.8,
        color=MUTED,
        ha="center",
        va="center",
    )

    opening = (
        "Vapour pressure, 2,368 molecules, repaired splits. Each corpus against the same "
        "network with no pretraining; right is better.\n"
    )
    if wins:
        where = sorted({line.split(" at ")[1].split(":")[0] for line in wins})
        verb = "favours" if len(wins) == 1 else "favour"
        headline = (
            f"{len(wins)} of {tested} comparisons {verb} a volatile-selected corpus, "
            f"at {' and '.join(where)} only"
        )
        named = "; ".join(line.removeprefix("PubChem, ").replace(":", ",") for line in wins)
        rest = tested - len(wins) - len(losses)
        detail = (
            f"Against the general corpus of its size: {named}; "
            f"the other {rest} differences include zero."
        )
    else:
        headline = "No volatile-selected corpus does better than general PubChem of its size"
        detail = (
            "Tested directly, volatile corpus minus the general corpus of its size: "
            f"{tested - len(losses)} of {tested} paired differences include zero, "
            "none is above it."
        )
    title(
        fig,
        headline,
        opening + detail,
        y=0.99,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=GREY, marker="o", ms=4.5, lw=1.3, label="mean, 95% interval"),
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                mfc="white",
                mec=GREY,
                mew=0.7,
                ms=3.6,
                label="one pretrained model",
            ),
            Line2D([], [], color=INK, lw=0.9, label="no pretraining"),
            Line2D([], [], color=GREY, lw=0.9, ls=(0, (3.5, 2)), label="Chemprop + descriptors"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.626, 0.056),
        ncol=4,
        fontsize=7.6,
        handlelength=1.9,
        columnspacing=1.6,
    )
    pending = []
    for label, size, models, *_ in ROWS:
        missing = sum(m not in scored for m in models)
        if missing:
            short = label.removeprefix("PubChem, ")
            pending.append(f"{short} {size} ({missing} model{'s' if missing > 1 else ''})")
    note(
        fig,
        f"Paired over the {splits} splits. "
        + (
            "Still training, added when scored: " + "; ".join(pending) + "."
            if pending
            else "Every planned model is in."
        ),
        x=0.008,
        y=0.012,
    )
    caption = (
        "Vapour pressure on the repaired splits, by number of labels used for fine-tuning. Each "
        "row is a pretraining corpus and each filled mark is its improvement over the same "
        "architecture trained from scratch, paired over the "
        f"{splits} splits, with the sign of the error flipped so that right is better; bars are "
        "95% Student-t intervals over splits, and open marks are the individual pretrained "
        "models where a corpus has more than one. The dashed line is Chemprop given the 1,613 "
        "Mordred descriptors, scored the same way. Rows above the dotted rule are general "
        "PubChem draws; rows below were selected for volatility, from Pyrfume's odorant list or "
        "from PubChem by a property envelope fitted on odorants. Tested directly, as the paired "
        f"difference against the general corpus of the same size, {len(wins)} of the {tested} "
        "comparisons has an interval entirely above zero"
        + (f" and {len(losses)} entirely below." if losses else ", and none entirely below.")
        + " The 25,000-molecule general row is the benchmark-free draw; at 10,000 and 50,000 "
        "the plain general draws are used, a difference measured at no more than 0.02. Each "
        "panel has its own horizontal scale."
    )
    print(save(fig, "volatile_headline", caption=caption))
    print(f"  rows drawn: {len(rows)}; still training: {pending or 'none'}")
    for line in wins:
        print("  FAVOURS VOLATILE:", line)
    for line in losses:
        print("  FAVOURS GENERAL: ", line)


if __name__ == "__main__":
    main()
