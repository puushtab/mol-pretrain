"""Every figure of the project, in one PDF, each with what it shows.

    ~/doctools/bin/python scripts/figure_book.py

Writes docs/out/figures-2026-11-29.pdf: one page per figure, largest first,
with a caption saying what it is and how to read it. Needs fpdf2 and pillow,
which live in the throwaway environment described in scripts/md2doc.py.

A figure listed here but missing on disk is reported and skipped, so the book
builds from whatever has been drawn.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from team_report_layout import INK, SOFT, Report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
OUT = ROOT / "docs" / "out" / "figures-2026-11-29.pdf"
DEJAVU = next(ROOT.glob(".venv/lib/python*/site-packages/matplotlib/mpl-data/fonts/ttf"), None)

# (file, title, what it shows and how to read it)
BOOK = [
    (
        "team_report_models.png",
        "Every model pretrained on 25,000 molecules, on each benchmark",
        "One dot is one pretrained model, averaged over the ten test splits, at the largest number "
        "of labels. Further right is better; the error axes are reversed. Dashed line: Chemprop + "
        "descriptors, the reference to beat. Dotted line: the same network with no pretraining. "
        "Dash-dotted line: the fingerprint model, run on biological origin only. **Read it as:** on "
        "biological origin every pretrained model beats both references, and the four corpora land "
        "on top of each other. On the other two benchmarks the descriptor model is ahead of "
        "everything we pretrained.",
    ),
    (
        "volatile_corpora.png",
        "Did a volatile-oriented corpus help on vapour pressure?",
        "Each mark is one volatile-oriented model minus a general PubChem model of the same size, "
        "paired over the ten splits, with the sign flipped so that right of zero means the "
        "volatile corpus is better. The grey band is how far apart two general PubChem models land "
        "on the same splits. **Read it as:** no. At 500 labels and above every mark sits on or "
        "left of zero. The one positive result, at 100 labels, is at the budget the audit found "
        "uninterpretable.",
    ),
    (
        "benchmark_panel.png",
        "Every encoder against Chemprop given the same descriptors",
        "One row per benchmark, one column per label budget. Every mark is a difference against "
        "Chemprop + descriptors on the same molecules and the same split, with the sign flipped "
        "where lower is better, so right of zero is always better. **Read it as:** pretraining "
        "clears that reference on biological origin from 500 labels up and on no other benchmark. "
        "The reference is a much smaller network, so a win or a loss is not due to pretraining "
        "alone.",
    ),
    (
        "report_size.png",
        "How much pretraining data is needed",
        "The blue line is CheMeleon pretrained on 500 to 100,000 PubChem molecules, minus the same "
        "network with no pretraining; the square is the released 944,000-molecule model. **Read it "
        "as:** on the natural-product benchmarks most of the benefit is there by 5,000 to 25,000 "
        "molecules. On vapour pressure the sizes do not line up in any order.",
    ),
    (
        "report_composition.png",
        "Does the composition of the corpus matter?",
        "Each 25,000-molecule corpus minus a general PubChem draw of the same size, paired over the "
        "splits. The grey band is the gap between two PubChem draws. **Read it as:** on the two "
        "natural-product benchmarks the corpora are indistinguishable. On vapour pressure the "
        "natural-product and ZINC corpora sit left of PubChem, an effect that mostly comes from one "
        "family of 38 molecules.",
    ),
    (
        "report_headline.png",
        "Who wins at the largest label budget of each benchmark",
        "Each mark is a model's improvement over the same network trained from scratch. **Read it "
        "with care:** every row shares the same ten scratch runs, so two overlapping bars do not "
        "mean two models are equal, and the dashed reference line is drawn without its own "
        "uncertainty.",
    ),
    (
        "report_noise_floor.png",
        "How different are two random draws of the same corpus?",
        "Two models pretrained on two draws of PubChem at 25,000 molecules, compared on the same "
        "splits. Nothing but chance separates them, so each interval should contain zero. **Read "
        "it as:** a yardstick, not a test. One failure among eleven is what chance gives, and the "
        "audit found this check too thin to decide anything on its own.",
    ),
    (
        "np_origin_finetune_arms.png",
        "Biological origin: every arm, as first scored",
        "The origin benchmark alone, drawn during the campaign. Superseded by the figures above, "
        "which include every arm finished since.",
    ),
    (
        "stage_d_composition.png",
        "Stage D: corpus composition on the general benchmarks",
        "The earlier stage, on ESOL and BBBP, which asked the same composition question before the "
        "natural-product benchmarks existed. It could not tell the corpora apart either.",
    ),
    (
        "finetune_size_curve.png",
        "Stage C: the size curve on the general benchmarks",
        "The first measurement of how much pretraining data is needed, on ESOL and BBBP.",
    ),
]


def main() -> None:
    doc = Report("Project figures · 29 November 2026", DEJAVU)
    doc.set_title("Pretraining CheMeleon: every figure, 29 November 2026")
    doc.add_page()
    doc.title_block(
        "Figures · 29 November 2026",
        "Pretraining CheMeleon: every figure",
        "One page per figure, with what it shows and how to read it",
        "Drawn from the 6,870 training runs scored on 29 November. The written results are in "
        "docs/out/team-report-2026-11-28.pdf.",
    )

    missing = [name for name, _, _ in BOOK if not (FIGURES / name).exists()]
    available = [(n, t, c) for n, t, c in BOOK if (FIGURES / n).exists()]
    doc.para(
        f"**{len(available)} figures.** The first two carry the answer: corpus composition makes no "
        "measurable difference on the natural-product benchmarks, and a corpus built towards "
        "volatile molecules does not help on vapour pressure either. The rest give the size curve, "
        "the references and the earlier stages.",
        size=10.4,
        lead=5.3,
        after=3.0,
    )
    if missing:
        doc.para(
            "Not drawn yet, so not in this book: " + ", ".join(f"`{m}`" for m in missing) + ".",
            size=9.0,
            lead=4.5,
            colour=SOFT,
        )

    from PIL import Image

    for n, (name, title, caption) in enumerate(available, start=1):
        with Image.open(FIGURES / name) as probe:
            ratio = probe.height / probe.width
        # A dense figure wider than it is tall is unreadable shrunk into a portrait
        # column, so it gets a landscape page. Square-ish ones stay portrait.
        doc.add_page(orientation="landscape" if ratio < 0.55 else "portrait")
        doc.body_font("B", 9, (27, 73, 130))
        doc.cell(0, 4.5, f"FIGURE {n}", new_x="LMARGIN", new_y="NEXT")
        doc.ln(1)
        doc.body_font("B", 15)
        doc.multi_cell(doc.text_w, 7.0, title, align="L", new_x="LMARGIN", new_y="NEXT")
        doc.ln(2.5)
        doc.para(caption, size=9.6, lead=4.9, after=3.0)

        path = FIGURES / name
        # Fill the width, unless that would run past the bottom of the page.
        width = doc.text_w
        available_height = doc.page_break_trigger - doc.get_y() - 6
        if width * ratio > available_height:
            width = available_height / ratio
        doc.image(str(path), x=doc.l_margin + (doc.text_w - width) / 2, y=doc.get_y(), w=width)
        doc.set_y(doc.get_y() + width * ratio + 3)
        doc.body_font("", 8, SOFT)
        doc.set_text_color(*SOFT)
        doc.cell(0, 4, f"docs/figures/{name}", new_x="LMARGIN", new_y="NEXT")
        doc.set_text_color(*INK)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.output(str(OUT))
    print(f"{OUT}  ({doc.page_no()} pages, {len(available)} figures)")


if __name__ == "__main__":
    main()
