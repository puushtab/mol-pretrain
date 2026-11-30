"""Where the benchmarks sit among the four molecule libraries: one t-SNE map.

    sbatch slurm/tsne-benchmarks.sbatch                  # the measurements, on a CPU node
    .venv/bin/python scripts/plot_tsne_benchmarks.py     # the figures, from that cache

A redraw of runs/analysis/stage_a_corpora/tsne_corpora.png, which
scripts/analyze_corpora.py drew on 8 November with BBBP and ESOL only, in the
house style and with the later benchmarks added. Three versions of each of two
figures, all in docs/figures/:

    tsne_esol_bbbp_lipo           ESOL, BBBP and lipophilicity, one panel each
    tsne_ptp1b_vp_origin          PTP1B, vapour pressure and biological origin
    <stem>_overlay                the 8 November form: all three on one map
    <stem>_slide                  16:9, one row of four panels, slide-sized type

THE METHOD IS THE ORIGINAL'S. Morgan fingerprints (radius 2, 2,048 bits),
Jaccard distance, which on bits is one minus Tanimoto, perplexity 30, a PCA
start, random_state 0, and at most 1,500 molecules per group drawn with
default_rng(0) in the original's order, so the four libraries, BBBP and ESOL
are the very molecules of 8 November and the new benchmarks are drawn after
them. The libraries are the four Stage A draws of 20,000 molecules: COCONUT,
ZINC's natural-product-like tenth, PubChem and ZINC at random. They are the
source libraries, not the 25,000-molecule pretraining corpora, and no benchmark
molecule was removed from them.

ONE EMBEDDING FOR BOTH FIGURES. The libraries and all six benchmarks are fitted
together, so a library sits in the same place in both figures. The price is
that the arrangement is not the 8 November one: t-SNE places every point
relative to every other, and four more benchmarks move things. Only
neighbourhoods should be read, never where a cloud sits on the page.

THE MAP IS A PICTURE; TWO MEASUREMENTS GO WITH IT, both taken in fingerprint
space and not read off the map, both by the same job so they cannot drift from
the coordinates:

  nearest_neighbour.csv   for every benchmark molecule shown, its most similar
                          molecule in each library's whole 20,000-molecule draw,
                          and which library holds the most similar one (a tie
                          splits the credit). Intervals resample the benchmark
                          molecules; the draws are the populations described,
                          so they are not resampled.
  exposure.csv            how many of each benchmark's structures are in each
                          draw, on natural_compounds.chem.connectivity_key
                          (stereochemistry ignored), the key of
                          docs/results/exclusion-audit.csv, for all six
                          benchmarks and the files as they are now.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _figstyle import BLUE, GREEN, INK, MUTED, PAGE, VERMILLION, WIDE, note, save, use  # noqa: E402
from natural_compounds.chem import (  # noqa: E402
    connectivity_key,
    fingerprint_matrix,
    tanimoto_matrix,
)
from natural_compounds.config import load_config  # noqa: E402
from natural_compounds.manifest import write_manifest  # noqa: E402
from natural_compounds.paths import CONFIGS, DATA_PROCESSED, RUNS, resolve_source  # noqa: E402

SAMPLE = 1500
PERPLEXITY = 30
SEED = 0
CACHE = RUNS / "analysis" / "stage_a_corpora" / "tsne_benchmarks"
DERIVED = ("nearest_neighbour.csv", "exposure.csv")

# Drawn in this order, which is the 8 November order (the experiment config's
# corpora, then its tasks), so one generator reproduces those six samples
# exactly. The new benchmarks come after and cannot disturb them.
LIBRARIES = {
    "zinc_general": "zinc_general_n20000_s0.csv",
    "coconut": "coconut_n20000_s0.csv",
    "zinc_nplike": "zinc_nplike_n20000_s0.csv",
    "pubchem": "pubchem_n20000_s0.csv",
}
# Benchmark -> the task config naming its file. The origin benchmark is three
# one-versus-rest tasks over one file; the plant config stands for it.
BENCHMARKS = {
    "bbbp": "bbbp",
    "esol": "esol",
    "lipophilicity": "lipophilicity",
    "ptp1b": "ptp1b",
    "vapor_pressure": "vapor_pressure",
    "np_origin": "np_origin_plant",
}

# ZINC general is olive, as in plot_stage_d_raw.py. Legend order follows that
# figure too.
OLIVE = "#7A6A00"
LIBRARY_STYLE = [
    ("pubchem", "PubChem, general", BLUE),
    ("coconut", "COCONUT, natural products", VERMILLION),
    ("zinc_nplike", "ZINC, natural-product-like", GREEN),
    ("zinc_general", "ZINC, general", OLIVE),
]
COLOUR = {key: colour for key, _, colour in LIBRARY_STYLE}
SHORT = {
    "pubchem": "PubChem",
    "coconut": "COCONUT",
    "zinc_nplike": "ZINC, NP-like",
    "zinc_general": "ZINC, general",
}
# The overlay draws three benchmarks at once. They take no hue, because hue
# means a library in every house figure (and purple the volatile corpora):
# fill and shape separate them, as black does in the panels. Sizes give equal
# areas, since a triangle has half a square's area at the same matplotlib size.
# (fill, marker, size)
OVERLAY_MARKS = [(INK, "^", 18), ("white", "s", 9), ("#8C8C8C", "D", 9)]

# (stem, the benchmarks' names for the title, [(benchmark, name, what it is)])
FIGURE_SETS = [
    (
        "tsne_esol_bbbp_lipo",
        "ESOL, BBBP and lipophilicity",
        [
            ("esol", "ESOL", "water solubility"),
            ("bbbp", "BBBP", "crosses the blood-brain barrier or not"),
            ("lipophilicity", "Lipophilicity", "octanol-water partition (logD) at pH 7.4"),
        ],
    ),
    (
        "tsne_ptp1b_vp_origin",
        "PTP1B, vapour pressure and biological origin",
        [
            ("ptp1b", "PTP1B", "natural products tested as enzyme inhibitors"),
            ("vapor_pressure", "Vapour pressure", "volatility"),
            ("np_origin", "Biological origin", "plant, fungus or bacterium; from COCONUT"),
        ],
    ),
]

# The panel subtitles again, broken by hand for the slide's narrower measure.
SLIDE_WHAT = {
    "esol": "water solubility",
    "bbbp": "blood-brain barrier crossing",
    "lipophilicity": "octanol-water logD at pH 7.4",
    "ptp1b": "natural products tested as\nenzyme inhibitors",
    "vapor_pressure": "volatility",
    "np_origin": "plant, fungus or bacterium;\nfrom COCONUT",
}

# What a slide reader must know to read two benchmarks' positions, carried in
# the overlay's legend because the overlay has no panel subtitles.
TAG = {"ptp1b": " (natural products)", "np_origin": " (from COCONUT)"}

CAVEAT = (
    "Axes have no units. Which molecules sit next to which is meaningful; "
    "the distance between two clouds and the size of a cloud are not."
)


# --------------------------------------------------------------------------
# The measurements (sbatch slurm/tsne-benchmarks.sbatch)
# --------------------------------------------------------------------------


def load_groups() -> dict[str, pd.DataFrame]:
    """Every group's molecules, with each molecule's row in its source file."""
    groups = {}
    for name, file in LIBRARIES.items():
        frame = pd.read_csv(DATA_PROCESSED / "corpora" / file, usecols=["smiles"])
        groups[name] = frame.assign(row=np.arange(len(frame)))
    for name, config in BENCHMARKS.items():
        cfg = load_config(CONFIGS / "tasks" / f"{config}.yaml")
        frame = pd.read_csv(resolve_source(cfg["source"]))
        groups[name] = pd.DataFrame(
            {"smiles": frame[cfg["smiles_column"]].astype(str), "row": np.arange(len(frame))}
        )
    return groups


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nearest_library(table: pd.DataFrame, library_prints: dict[str, np.ndarray]) -> pd.DataFrame:
    keys = [key for key, _, _ in LIBRARY_STYLE]
    rng = np.random.default_rng(SEED)
    rows = []
    for bench in BENCHMARKS:
        shown, valid = fingerprint_matrix(table.loc[table["group"] == bench, "smiles"].tolist())
        assert valid.all(), f"{bench}: a molecule that embedded no longer parses"
        sims = np.column_stack(
            [tanimoto_matrix(shown, library_prints[key]).max(axis=1) for key in keys]
        )
        best = sims == sims.max(axis=1, keepdims=True)
        credit = best / best.sum(axis=1, keepdims=True)
        resample = rng.integers(0, len(sims), size=(2000, len(sims)))
        for c, key in enumerate(keys):
            boot_sim = sims[resample, c].mean(axis=1)
            boot_share = credit[resample, c].mean(axis=1)
            rows.append(
                {
                    "benchmark": bench,
                    "library": key,
                    "molecules": len(sims),
                    "library_molecules": len(library_prints[key]),
                    "share_nearest": credit[:, c].mean(),
                    "share_nearest_lo": np.percentile(boot_share, 2.5),
                    "share_nearest_hi": np.percentile(boot_share, 97.5),
                    "mean_best_tanimoto": sims[:, c].mean(),
                    "mean_best_lo": np.percentile(boot_sim, 2.5),
                    "mean_best_hi": np.percentile(boot_sim, 97.5),
                    "share_identical_fingerprint": (sims[:, c] == 1.0).mean(),
                }
            )
    return pd.DataFrame(rows)


def exposure(groups: dict[str, pd.DataFrame]) -> pd.DataFrame:
    keys = {name: [connectivity_key(s) for s in frame["smiles"]] for name, frame in groups.items()}
    rows = []
    for bench in BENCHMARKS:
        bench_keys = {k for k in keys[bench] if k is not None}
        for library in LIBRARIES:
            library_keys = keys[library]
            hits = sum(k in bench_keys for k in library_keys if k is not None)
            shared = bench_keys & {k for k in library_keys if k is not None}
            rows.append(
                {
                    "benchmark": bench,
                    "library": library,
                    "benchmark_structures": len(bench_keys),
                    "structures_in_library": len(shared),
                    "pct_of_benchmark": 100 * len(shared) / len(bench_keys),
                    "library_rows": len(library_keys),
                    "library_rows_matching": hits,
                    "pct_of_library": 100 * hits / len(library_keys),
                }
            )
    return pd.DataFrame(rows)


def measure(threads: int) -> None:
    from sklearn.manifold import TSNE

    CACHE.mkdir(parents=True, exist_ok=True)
    # Anything derived from an older map goes first, so a failure below cannot
    # leave old measurements beside new coordinates.
    for name in ("coords.csv", *DERIVED):
        (CACHE / name).unlink(missing_ok=True)

    groups = load_groups()
    rng = np.random.default_rng(SEED)
    blocks, frames, unparsable = [], [], {}
    for name, frame in groups.items():
        pick = rng.choice(len(frame), size=min(SAMPLE, len(frame)), replace=False)
        chosen = frame.iloc[pick].reset_index(drop=True)
        block, valid = fingerprint_matrix(chosen["smiles"].tolist())
        unparsable[name] = int((~valid).sum())
        chosen = chosen[valid].reset_index(drop=True)
        print(f"  {name}: {len(chosen):,} of {len(frame):,}, {unparsable[name]} unparsable")
        blocks.append(block)
        frames.append(chosen.assign(group=name))
    table = pd.concat(frames, ignore_index=True)
    print(f"  fitting {len(table):,} molecules on {threads} threads", flush=True)

    # Jaccard on a binary fingerprint is Tanimoto distance; sklearn turns the
    # float copy it makes back into booleans, which is lossless.
    model = TSNE(
        n_components=2,
        metric="jaccard",
        init="pca",
        perplexity=PERPLEXITY,
        random_state=SEED,
        n_jobs=threads,
    )
    coords = model.fit_transform(np.vstack(blocks).astype(bool))
    table["x"], table["y"] = coords[:, 0], coords[:, 1]
    print(f"  KL divergence {model.kl_divergence_:.3f} after {model.n_iter_} iterations")

    print("  fingerprints of the whole library draws", flush=True)
    library_prints = {}
    for name in LIBRARIES:
        library_prints[name], valid = fingerprint_matrix(groups[name]["smiles"].tolist())
        assert valid.all(), f"{name}: unparsable rows in a cleaned library draw"
    nn = nearest_library(table, library_prints)
    print("  connectivity keys for exposure", flush=True)
    exp = exposure(groups)

    table[["group", "row", "smiles", "x", "y"]].to_csv(CACHE / "coords.csv", index=False)
    nn.to_csv(CACHE / "nearest_neighbour.csv", index=False, float_format="%.4f")
    exp.to_csv(CACHE / "exposure.csv", index=False, float_format="%.4f")
    write_manifest(
        CACHE,
        script="scripts/plot_tsne_benchmarks.py",
        sample_per_group=SAMPLE,
        perplexity=PERPLEXITY,
        init="pca",
        metric="jaccard on Morgan radius 2, 2048 bits",
        random_state=SEED,
        draw_order=list(groups),
        group_sizes={k: len(v) for k, v in groups.items()},
        drawn={k: int(v) for k, v in table["group"].value_counts().items()},
        unparsable=unparsable,
        kl_divergence=float(model.kl_divergence_),
        iterations=int(model.n_iter_),
        sha256={name: sha256(CACHE / name) for name in ("coords.csv", *DERIVED)},
    )
    print(f"  share of nearest neighbours\n{pivot(nn, 'share_nearest')}")
    print(f"  per cent of each benchmark inside each draw\n{pivot(exp, 'pct_of_benchmark')}")
    print(f"wrote {CACHE}")


def pivot(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    return frame.pivot(index="benchmark", columns="library", values=column).round(3)


def load_cache() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    manifest = json.loads((CACHE / "manifest.json").read_text())
    for name in ("coords.csv", *DERIVED):
        path = CACHE / name
        if not path.exists() or sha256(path) != manifest.get("sha256", {}).get(name):
            raise SystemExit(
                f"{path} is missing or not the one the last run wrote: "
                "sbatch slurm/tsne-benchmarks.sbatch"
            )
    table = pd.read_csv(CACHE / "coords.csv")
    nn = pd.read_csv(CACHE / "nearest_neighbour.csv")
    exp = pd.read_csv(CACHE / "exposure.csv")
    return table, nn, exp, manifest


# --------------------------------------------------------------------------
# Words, from the measurements
# --------------------------------------------------------------------------


def count_text(group: str, manifest: dict) -> str:
    drawn, total = manifest["drawn"][group], manifest["group_sizes"][group]
    return f"all {drawn:,}" if drawn == total else f"{drawn:,} of {total:,}"


def closest_text(nn: pd.DataFrame, bench: str, split: bool = False) -> str:
    top = nn[nn["benchmark"] == bench].sort_values("share_nearest").iloc[-1]
    return (
        f"closest library: {SHORT[top['library']]}{chr(10) if split else ' '}"
        f"for {100 * top['share_nearest']:.0f}% "
        f"({100 * top['share_nearest_lo']:.0f} to {100 * top['share_nearest_hi']:.0f})"
    )


def exposure_text(exp: pd.DataFrame, benches) -> str:
    """Where overlap on the map is shared structures or shared origin, said in words."""
    names = {g: name for g, name, _ in benches}
    sentences = []
    if "ptp1b" in names:
        n = int(exp.loc[exp["benchmark"] == "ptp1b", "benchmark_structures"].iloc[0])
        sentences.append(
            f"PTP1B's molecules ({n:,} distinct structures) are natural products with "
            "measurements from the NPASS database, so they are expected near COCONUT."
        )
    if "np_origin" in names:
        row = exp[(exp["benchmark"] == "np_origin") & (exp["library"] == "coconut")].iloc[0]
        sentences.append(
            "The biological-origin benchmark was built from Capecchi and Reymond's release of "
            "COCONUT, so it sits on COCONUT by construction: "
            f"{int(row['library_rows_matching']):,} of the {int(row['library_rows']):,} "
            f"molecules in the COCONUT draw ({row['pct_of_library']:.0f}%) share a structure "
            "with a benchmark molecule, ignoring stereochemistry."
        )
    rest = exp[exp["benchmark"].isin(names) & (exp["benchmark"] != "np_origin")]
    worst = rest.sort_values("pct_of_benchmark").iloc[-1]
    others = " (biological origin aside)" if "np_origin" in names else ""
    sentences.append(
        "The library draws were not filtered against any benchmark. Ignoring stereochemistry, "
        f"no benchmark here{others} has more than {worst['pct_of_benchmark']:.1f}% of its "
        f"structures in any one draw ({names[worst['benchmark']]} in "
        f"{SHORT[worst['library']]}); the full table is exposure.csv beside the map."
    )
    return " ".join(sentences)


def similarity_text(nn: pd.DataFrame, benches) -> str:
    """The average best similarity to each benchmark's closest library, as a range."""
    values = []
    for g, _, _ in benches:
        part = nn[nn["benchmark"] == g].sort_values("share_nearest")
        values.append(part.iloc[-1]["mean_best_tanimoto"])
    return (
        f"the average best similarity to the closest library is {min(values):.2f} to "
        f"{max(values):.2f} across these benchmarks, on a scale where 1 is identical"
    )


def unparsable_text(manifest: dict, benches) -> str:
    lost = [
        f"{name} shows {manifest['drawn'][g]:,} because {manifest['unparsable'][g]} of the "
        f"{SAMPLE:,} drawn could not be read by RDKit"
        for g, name, _ in benches
        if manifest["unparsable"].get(g)
    ]
    return ("; ".join(lost) + ".") if lost else ""


def other_set(stem: str) -> str:
    return next(names for s, names, _ in FIGURE_SETS if s != stem)


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------


def axes_at(fig, left: float, top: float, width: float, height: float):
    """Axes placed in inches from the figure's left and top edges."""
    fig_w, fig_h = fig.get_size_inches()
    return fig.add_axes([left / fig_w, 1 - (top + height) / fig_h, width / fig_w, height / fig_h])


def limits_of(table: pd.DataFrame, pad: float = 0.03):
    out = []
    for axis in ("x", "y"):
        low, high = table[axis].min(), table[axis].max()
        span = high - low
        out.append((low - pad * span, high + pad * span))
    return out


def frame_map(ax, limits) -> None:
    """A map window: no ticks, a hairline box, the same extent in every panel."""
    ax.set_xlim(limits[0])
    ax.set_ylim(limits[1])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#BDBDBD")
        ax.spines[side].set_linewidth(0.6)


def library_layer(ax, table: pd.DataFrame, alpha: float, size: float) -> None:
    """The four libraries as one layer, in a shuffled order.

    Drawn one library after another, whichever came last would paint over the
    others where they meet. Shuffling gives each the same chance to be on top.
    """
    libs = table[table["group"].isin(COLOUR)]
    order = np.random.default_rng(1).permutation(len(libs))
    ax.scatter(
        libs["x"].to_numpy()[order],
        libs["y"].to_numpy()[order],
        s=size,
        c=libs["group"].map(COLOUR).to_numpy()[order],
        alpha=alpha,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )


def neighbourhood_sum(grid: np.ndarray) -> np.ndarray:
    padded = np.pad(grid, 1)
    rows, cols = grid.shape
    return sum(
        padded[1 + di : 1 + di + rows, 1 + dj : 1 + dj + cols]
        for di in (-1, 0, 1)
        for dj in (-1, 0, 1)
    )


def ranked_spots(table: pd.DataFrame, limits, key: str, bins: int = 24):
    """Candidate places for a library's name, best first.

    Best means the most of that library's molecules in a cell and its eight
    neighbours, among cells the library mostly owns. Counting the neighbours
    keeps a name off a tight clump of near-identical molecules, which t-SNE
    packs into one cell, and on the library's broad region.
    """
    libs = table[table["group"].isin(COLOUR)]
    (x0, x1), (y0, y1) = limits
    ex, ey = np.linspace(x0, x1, bins + 1), np.linspace(y0, y1, bins + 1)
    counts = {
        k: neighbourhood_sum(np.histogram2d(part["x"], part["y"], bins=[ex, ey])[0])
        for k, part in libs.groupby("group")
    }
    total = sum(counts.values())
    share = np.divide(counts[key], total, out=np.zeros_like(total), where=total > 0)
    for purity in (0.6, 0.5, 0.4, 0.0):
        score = np.where(share >= purity, counts[key], -1)
        if score.max() > 0:
            break
    order = np.argsort(score, axis=None)[::-1]
    spots = []
    for flat in order[:120]:
        i, j = np.unravel_index(flat, score.shape)
        if score[i, j] <= 0:
            break
        spots.append(((ex[i] + ex[i + 1]) / 2, (ey[j] + ey[j + 1]) / 2))
    return spots


def name_libraries(ax, table: pd.DataFrame, limits, fontsize: float) -> None:
    """Write each library's name on its own region, without two names touching.

    Colour alone cannot carry this map. Under simulated deuteranopia COCONUT's
    vermillion and the natural-product-like green are 3.7 apart in OKLab (x100),
    and under protanopia COCONUT and ZINC general's olive are 3.4 apart.
    Each name is tried at its library's best spots in turn and kept at the
    first where its drawn box stays inside the map and clear of the others.
    """
    renderer = ax.figure.canvas.get_renderer()
    inside = ax.get_window_extent(renderer)
    placed = []
    for key, _, _ in LIBRARY_STYLE:
        for x, y in ranked_spots(table, limits, key):
            label = ax.annotate(
                SHORT[key],
                (x, y),
                fontsize=fontsize,
                fontweight="bold",
                color=INK,
                ha="center",
                va="center",
                zorder=5,
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "white",
                    "edgecolor": COLOUR[key],
                    "linewidth": 1.4,
                    "alpha": 0.9,
                },
            )
            # The box patch only knows its place once drawn; the text does
            # now. Pad the text by the box's padding (0.25 em) and its rim.
            pad = (0.25 * fontsize + 1.4) * ax.figure.dpi / 72
            box = label.get_window_extent(renderer).padded(pad)
            fits = (
                box.x0 >= inside.x0
                and box.x1 <= inside.x1
                and box.y0 >= inside.y0
                and box.y1 <= inside.y1
            )
            if fits and not any(box.overlaps(other) for other in placed):
                placed.append(box.expanded(1.06, 1.25))
                break
            label.remove()


def library_handles(ms: float = 5) -> list[Line2D]:
    return [
        Line2D([], [], ls="", marker="o", ms=ms, color=colour, label=label)
        for _, label, colour in LIBRARY_STYLE
    ]


def heading(ax, lines: list[tuple[str, float, str, str]], gap: float = 2.5) -> None:
    """Stack text lines above a panel, bottom line just over the frame.

    Each line is (text, size in points, colour, weight), top line first. A line
    wider than the panel is wrapped, at about half an em per character, which
    is generous for Cantarell, so no line runs into the next panel.
    """
    width_pt = ax.get_position().width * ax.figure.get_size_inches()[0] * 72
    wrapped = []
    for text, size, colour, weight in lines:
        budget = max(12, int(width_pt / (0.5 * size)))
        for part in text.split("\n"):
            pieces = part.split(" · ") if len(part) > budget else [part]
            for piece in pieces:
                for line in textwrap.wrap(piece, budget):
                    wrapped.append((line, size, colour, weight))
    offset = 3.0
    for text, size, colour, weight in reversed(wrapped):
        ax.annotate(
            text,
            (0, 1),
            xycoords="axes fraction",
            xytext=(0, offset),
            textcoords="offset points",
            fontsize=size,
            color=colour,
            fontweight=weight,
            ha="left",
            va="bottom",
        )
        offset += size * 1.18 + gap


def benchmark_points(ax, part: pd.DataFrame, size: float, rim: float) -> None:
    ax.scatter(
        part["x"],
        part["y"],
        s=size,
        marker="o",
        facecolor=INK,
        edgecolor="white",
        linewidths=rim,
        zorder=3,
        rasterized=True,
    )


def map_note(stem: str, black: bool, overlay: bool = False, width: int = 140) -> str:
    mark = "mark" if overlay else "dot"
    first = f"Each {mark} is one molecule" + (
        "; in (b) to (d) the benchmark's molecules are black." if black else "."
    )
    paragraphs = [
        f"{first} The coloured dots are {SAMPLE:,} molecules sampled from each library's "
        "20,000-molecule draw, with no benchmark molecule removed: the source libraries, not "
        "the corpora any encoder was trained on.",
        "One t-SNE map of Morgan fingerprints (Tanimoto distance), fitted once to the four "
        "libraries and all six benchmarks, so the libraries sit where they do in the figure of "
        f"{other_set(stem)}. It is not the 8 November map.",
    ]
    if black:
        paragraphs.append(
            "The closest library holds a molecule's most similar library molecule by fingerprint, "
            "searched in each whole draw of 20,000, not read off the map; 25% each would mean all "
            "four are equally close. Brackets: 95% interval."
        )
    paragraphs.append(CAVEAT)
    return "\n".join(textwrap.fill(p, width) for p in paragraphs)


def panels(table, nn, exp, manifest, stem, names, benches) -> Path:
    """Four panels: the libraries alone, then each benchmark on top of them."""
    limits = limits_of(table)
    side, gap = 3.15, 0.3
    left = (PAGE - 2 * side - gap) / 2
    fig = plt.figure(figsize=(PAGE, 9.95))
    tops = [1.62, 1.62 + side + 0.72]
    axes = [axes_at(fig, left + c * (side + gap), top, side, side) for top in tops for c in (0, 1)]
    fig.text(
        0.008,
        0.986,
        f"Where the {names} molecules sit among four molecule libraries",
        fontsize=9.5,
        fontweight="bold",
        color=INK,
        va="top",
        ha="left",
    )
    fig.text(
        0.008,
        0.986 - 0.27 / 9.95,
        "A t-SNE map of four libraries, with each benchmark's molecules drawn on top",
        fontsize=8.2,
        color=MUTED,
        va="top",
        ha="left",
    )
    fig.legend(
        handles=library_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.62 / 9.95),
        ncol=4,
        handletextpad=0.3,
        columnspacing=1.4,
        frameon=False,
    )

    ax = axes[0]
    library_layer(ax, table, alpha=0.55, size=2.2)
    frame_map(ax, limits)
    name_libraries(ax, table, limits, fontsize=7.6)
    heading(
        ax,
        [
            ("(a) The four libraries", 9, INK, "bold"),
            (f"{SAMPLE:,} molecules from each", 7.8, MUTED, "normal"),
            ("each name marks where its library mostly lies", 7.8, INK, "normal"),
        ],
    )

    for ax, mark, (group, name, what) in zip(axes[1:], "bcd", benches, strict=True):
        library_layer(ax, table, alpha=0.3, size=2.2)
        benchmark_points(ax, table[table["group"] == group], size=4.5, rim=0.2)
        frame_map(ax, limits)
        heading(
            ax,
            [
                (f"({mark}) {name}", 9, INK, "bold"),
                (f"{what} · {count_text(group, manifest)}", 7.8, MUTED, "normal"),
                (closest_text(nn, group), 7.8, INK, "normal"),
            ],
        )

    note(fig, map_note(stem, black=True))
    return save(fig, stem, caption=caption(nn, exp, manifest, stem, names, benches, "panels"))


def slide(table, nn, exp, manifest, stem, names, benches) -> Path:
    """The four panels in one row, at the house slide size, with slide-sized type."""
    limits = limits_of(table)
    width, height = 13.333, 6.7
    side, gap = 3.02, 0.22
    left = (width - 4 * side - 3 * gap) / 2
    fig = plt.figure(figsize=(width, height))
    axes = [axes_at(fig, left + c * (side + gap), 2.3, side, side) for c in range(4)]
    fig.legend(
        handles=library_handles(ms=9),
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.1 / height),
        ncol=4,
        fontsize=13,
        handletextpad=0.35,
        columnspacing=1.8,
        frameon=False,
    )

    ax = axes[0]
    library_layer(ax, table, alpha=0.6, size=5)
    frame_map(ax, limits)
    name_libraries(ax, table, limits, fontsize=11)
    heading(
        ax,
        [
            ("The four libraries", 15, INK, "bold"),
            (f"{SAMPLE:,} molecules from each", 12, MUTED, "normal"),
        ],
    )

    for ax, (group, name, _what) in zip(axes[1:], benches, strict=True):
        library_layer(ax, table, alpha=0.35, size=5)
        benchmark_points(ax, table[table["group"] == group], size=9, rim=0.3)
        frame_map(ax, limits)
        heading(
            ax,
            [
                (name, 15, INK, "bold"),
                (SLIDE_WHAT[group], 12, MUTED, "normal"),
                (f"{count_text(group, manifest)} molecules, in black", 12, MUTED, "normal"),
                (closest_text(nn, group, split=True), 12, INK, "normal"),
            ],
        )

    fig.text(
        left / width,
        1 - (2.3 + side + 0.3) / height,
        "Coloured dots: 1,500 molecules from each source library, not the pretraining corpora. "
        "One t-SNE map for all six benchmarks.\n"
        "Only neighbourhoods are meaningful, not distances or cloud sizes. Closest library is "
        "measured on fingerprints against the whole libraries; 25% would be no preference.",
        fontsize=11.5,
        color=MUTED,
        ha="left",
        va="top",
        linespacing=1.45,
    )
    return save(
        fig, f"{stem}_slide", caption=caption(nn, exp, manifest, stem, names, benches, "slide")
    )


def overlay(table, nn, exp, manifest, stem, names, benches) -> Path:
    """The 8 November form: one map, all three benchmarks drawn over the libraries."""
    limits = limits_of(table)
    width, height = WIDE, 6.55
    side = 5.55
    fig = plt.figure(figsize=(width, height))
    ax = axes_at(fig, 0.12, 0.82, side, side)
    library_layer(ax, table, alpha=0.45, size=2.4)
    # Drawn one benchmark after another, the last would cover the others
    # wherever they meet. Ten rounds, each a random tenth of every benchmark in
    # a freshly shuffled order, give each the same chance to be on top.
    rng = np.random.default_rng(2)
    parts = []
    for (fill, marker, size), (group, _, _) in zip(OVERLAY_MARKS, benches, strict=True):
        part = table[table["group"] == group]
        parts.append((fill, marker, size, part.iloc[rng.permutation(len(part))]))
    rounds = 10
    for r in range(rounds):
        for k in rng.permutation(len(parts)):
            fill, marker, size, part = parts[k]
            chunk = part.iloc[r::rounds]
            ax.scatter(
                chunk["x"],
                chunk["y"],
                s=size,
                marker=marker,
                facecolor=fill,
                edgecolor=INK,
                linewidths=0.35,
                zorder=3,
                rasterized=True,
            )
    frame_map(ax, limits)
    name_libraries(ax, table, limits, fontsize=7.6)

    fig.text(
        0.008,
        1 - 0.1 / height,
        f"Where the {names} molecules sit among four molecule libraries",
        fontsize=9.5,
        fontweight="bold",
        color=INK,
        va="top",
        ha="left",
    )
    fig.text(
        0.008,
        1 - 0.37 / height,
        "All three benchmarks on one t-SNE map, drawn as the 8 November figure was",
        fontsize=8.2,
        color=MUTED,
        va="top",
        ha="left",
    )
    column = (0.12 + side + 0.3) / width
    fig.legend(
        handles=library_handles(),
        loc="upper left",
        bbox_to_anchor=(column, 1 - 0.82 / height),
        title="Libraries",
        title_fontsize=8.5,
        alignment="left",
        frameon=False,
    )
    bench_handles = [
        Line2D(
            [],
            [],
            ls="",
            marker=marker,
            ms=6 if marker == "^" else 5,
            markerfacecolor=fill,
            markeredgecolor=INK,
            markeredgewidth=0.5,
            label=f"{name}{TAG.get(group, '')} · {count_text(group, manifest)}",
        )
        for (fill, marker, _), (group, name, _) in zip(OVERLAY_MARKS, benches, strict=True)
    ]
    fig.legend(
        handles=bench_handles,
        loc="upper left",
        bbox_to_anchor=(column, 1 - 2.05 / height),
        title="Benchmarks",
        title_fontsize=8.5,
        alignment="left",
        frameon=False,
    )
    fig.text(
        column + 0.004,
        0.12 / height,
        map_note(stem, black=False, overlay=True, width=50),
        fontsize=7.4,
        color=MUTED,
        va="bottom",
        ha="left",
        linespacing=1.45,
    )
    return save(
        fig, f"{stem}_overlay", caption=caption(nn, exp, manifest, stem, names, benches, "overlay")
    )


def caption(nn, exp, manifest, stem, names, benches, form: str) -> str:
    method = (
        "t-SNE of Morgan fingerprints (radius 2, 2,048 bits; Jaccard, that is Tanimoto, "
        "distance; perplexity 30; PCA start; random_state 0), the method of the 8 November "
        "figure (scripts/analyze_corpora.py). The libraries are 1,500 molecules sampled from "
        "each Stage A draw of 20,000 (COCONUT, ZINC's natural-product-like tenth, PubChem and "
        "ZINC at random), the same molecules the 8 November figure drew, as are its BBBP and "
        "ESOL samples. No benchmark molecule was removed from them: this is a map of the "
        "source libraries, not of any pretraining corpus."
    )
    embedding = (
        "The libraries and all six benchmarks were embedded together once, so the libraries "
        f"sit where they do in the figure of {other_set(stem)}; the arrangement is not the "
        "8 November one, because four more benchmarks were fitted with it. " + CAVEAT
    )
    sample = (
        f"Benchmarks larger than {SAMPLE:,} molecules are shown as a random sample of {SAMPLE:,}"
    )
    lost = unparsable_text(manifest, benches)
    sample += f"; {lost}" if lost else "."
    closest = " ".join(
        f"{name}: {count_text(g, manifest)} molecules shown; {closest_text(nn, g)}."
        for g, name, _ in benches
    )
    measured = (
        "The closest library is the one holding a benchmark molecule's most similar molecule "
        "by fingerprint, searched in each library's whole draw of "
        f"{int(nn['library_molecules'].min()):,} rather than the {SAMPLE:,} shown, and not "
        "read off the map; a tie splits the credit, and 25% each would "
        "mean the four are equally close. Intervals are 95% bootstrap intervals over the "
        "benchmark molecules shown. Nearest does not mean near: "
        + similarity_text(nn, benches)
        + " (nearest_neighbour.csv)."
    )
    files = (
        "Measurements and coordinates: runs/analysis/stage_a_corpora/tsne_benchmarks/. "
        "Drawn by scripts/plot_tsne_benchmarks.py."
    )
    if form == "overlay":
        lead = (
            f"Where the {names} molecules sit among four molecule libraries, all three on one "
            "map, drawn as the 8 November figure was but on a new embedding. Benchmarks are "
            "drawn over the libraries and each other in interleaved random order, so they hide "
            f"what lies beneath; {stem}.png shows each in its own panel on the same embedding."
        )
    else:
        lead = (
            f"Where the {names} molecules sit among four molecule libraries. (a) The libraries "
            "alone, each name written on a region its library mostly occupies, because two "
            "pairs of library colours cannot be told apart with a colour-vision deficiency. "
            "(b) to (d) Each benchmark in black over the libraries."
        )
        if form == "slide":
            lead += " Slide version of " + f"{stem}.png, one row of four panels."
    return " ".join(
        [lead, method, sample, closest, measured, exposure_text(exp, benches), embedding, files]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="re-run the measurements")
    parser.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    )
    args = parser.parse_args()
    if args.refresh:
        measure(args.threads)
        return
    if not (CACHE / "manifest.json").exists():
        raise SystemExit(f"{CACHE} is empty: sbatch slurm/tsne-benchmarks.sbatch")
    table, nn, exp, manifest = load_cache()
    use()
    for stem, names, benches in FIGURE_SETS:
        for draw in (panels, slide, overlay):
            print(f"wrote {draw(table, nn, exp, manifest, stem, names, benches)}")


if __name__ == "__main__":
    main()
