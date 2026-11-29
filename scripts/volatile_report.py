"""The volatile-corpus result, as a short PDF with its figures.

    .venv/bin/python scripts/plot_volatile_corpora.py
    .venv/bin/python scripts/plot_alignment_vs_score.py
    ~/doctools/bin/python scripts/volatile_report.py

Writes docs/out/volatile-corpora-2026-11-29.pdf and .md. Needs fpdf2 and
pillow, which live in the throwaway environment described in scripts/md2doc.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from team_report_layout import Report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
OUT = ROOT / "docs" / "out" / "volatile-corpora-2026-11-29.pdf"
DEJAVU = next(ROOT.glob(".venv/lib/python*/site-packages/matplotlib/mpl-data/fonts/ttf"), None)

doc = Report("Volatile-oriented pretraining corpora · 29 November 2026", DEJAVU)
doc.set_title("Does a volatile-oriented pretraining corpus help on vapour pressure?")
doc.add_page()

doc.title_block(
    "Result · 29 November 2026",
    "Does a volatile corpus help on vapour pressure?",
    "The untested half of the project question, answered",
    "Four models, pretrained overnight. The rule and the reading were written down before any "
    "of them trained.",
)

doc.callout(
    "The answer",
    [
        (
            "b",
            "**No advantage was found.** A CheMeleon pretrained on odorants, or on the part of "
            "PubChem that looks like odorants, does not predict vapour pressure better than one "
            "pretrained on ordinary PubChem molecules of the same size.",
        ),
        (
            "b",
            "**The models themselves are fine.** They beat the untrained network by the usual "
            "margin. It is the choice of volatile-looking molecules that buys nothing.",
        ),
        (
            "b",
            "**Looking more like the benchmark does not help.** Across seven corpora spanning "
            "an eight-fold range of similarity to the benchmark, similarity predicts the score "
            "not at all. General PubChem is one of the least similar and beats all of them.",
        ),
        (
            "b",
            "**What this does not settle:** one model per corpus, and the benchmark never tests "
            "ring-free molecules, which are its most volatile part. The place the idea points "
            "was not measured.",
        ),
    ],
    numbered=True,
    after=4.0,
)

doc.figure(
    FIGURES / "volatile_corpora.png",
    "**Figure 1.** Each volatile-oriented model minus a general PubChem model of the same size, on "
    "vapour pressure, paired over the ten splits. Right of zero means the volatile corpus is "
    "better. Grey band: how far apart two general PubChem models land on the same splits. At 500 "
    "labels and above every mark is on or left of zero.",
    after=2.0,
)

doc.grid(
    ["Corpus", "What it is", "Molecules"],
    [
        [
            "Pyrfume odorants",
            "Pyrfume's master list: every molecule in one of its 39 archives carrying odour data, "
            "minus the benchmark molecules.",
            "8,319",
        ],
        [
            "PubChem, volatile-like",
            "PubChem kept to weight below 200, no charge, single fragment, at most 2 hydrogen-bond "
            "donors, polar surface at most 76, log P between 0 and 5.2. The last three are the 5th "
            "and 95th percentiles of Pyrfume, so the rule comes from odorants and never from the "
            "benchmark. 77,999 of 944,286 PubChem molecules pass.",
            "10,000 / 25,000 / 50,000",
        ],
    ],
    [26, 90, 26],
    question="What was run",
)
doc.para(
    "Everything else is identical to the other arms: the same CheMeleon code and network, the same "
    "descriptor targets on the same scale, the same ten frozen splits and fine-tuning recipe. "
    "Benchmark molecules were removed from both pools first, and that mattered: before removal the "
    "Pyrfume list held 50% of the vapour-pressure benchmark and the PubChem slice 59%, so without "
    "it these models would have been pretrained on half of what they are tested on. The "
    "50,000-molecule model carries a wide interval: it is a single model, on a benchmark whose "
    "ten splits repeat each other."
)

doc.question("The numbers")
doc.para(
    "Vapour pressure, each model minus a general PubChem model of the same size, paired over the "
    "ten splits, in RMSE. Positive means the volatile corpus is better.",
    size=9.4,
    lead=4.7,
    after=1.6,
)
doc.grid(
    ["Model", "100 labels", "500", "1,000", "all"],
    [
        ["Pyrfume, 8,319", "+0.234 ± 0.243", "−0.028 ± 0.062", "−0.026 ± 0.068", "−0.038 ± 0.067"],
        [
            "PubChem volatile-like, 10,000",
            "**+0.244 ± 0.098**",
            "−0.028 ± 0.095",
            "−0.072 ± 0.072",
            "−0.065 ± 0.094",
        ],
        [
            "PubChem volatile-like, 25,000",
            "+0.068 ± 0.122",
            "+0.044 ± 0.072",
            "−0.008 ± 0.098",
            "−0.040 ± 0.088",
        ],
        [
            "PubChem volatile-like, 50,000",
            "+0.006 ± 0.193",
            "+0.052 ± 0.090",
            "−0.004 ± 0.116",
            "−0.205 ± 0.276",
        ],
    ],
    [34, 22, 22, 22, 22],
    aligns=["LEFT", "CENTER", "CENTER", "CENTER", "CENTER"],
)
doc.para(
    "One cell is positive and clears zero, at 100 labels. That is the budget the audit of "
    "28 November found uninterpretable: the model is chosen on 12 validation molecules, and in a "
    "quarter to a third of those runs the version kept is the one saved at the very first check. "
    "It is reported because the pre-specification says favourable and unfavourable results are "
    "reported alike, and it is not read as an effect. On the other two benchmarks the models are "
    "indistinguishable from general PubChem, within wider margins. Against a corpus of its own size, biological "
    "origin at 5,000 labels gives \u22120.23 \u00b1 0.66, +0.03 \u00b1 0.21 and \u22120.08 \u00b1 0.55 AUROC points, "
    "and PTP1B with all labels gives \u22120.009 \u00b1 0.019, \u22120.033 \u00b1 0.033 and \u22120.011 \u00b1 0.023 RMSE."
)

doc.add_page()
doc.figure(
    FIGURES / "alignment_vs_score.png",
    "**Figure 2.** Every corpus that has a vapour-pressure result: how far it sits from the "
    "benchmark, against what it scored. Distance is the mean gap between the two molecular-weight "
    "profiles; the score is against a general PubChem corpus of the same size.",
    after=1.6,
)

doc.question("Why this is the interesting part", keep=40)
doc.para(
    "The obvious reading of a null is that the corpus was not close enough to the benchmark. "
    "Figure 2 tests that directly. The seven specialised corpora span an eight-fold range of "
    "similarity, from Pyrfume at 33 g/mol to COCONUT at 283, and similarity predicts the score "
    "not at all: the correlation between the two is \u22120.01. General PubChem settles it. That "
    "corpus sits at 138 g/mol, further from the benchmark than four of the seven, and beats "
    "every one of them."
)
doc.para(
    "So on this benchmark, making the pretraining corpus look like the test set is not what "
    "decides the score. That is worth more than the null on its own, because it is the reason to "
    "doubt that a better-chosen corpus would do better."
)

doc.question("What would change the answer")
doc.bullets(
    [
        "**Repair the benchmark first.** All 1,120 ring-free molecules, 47% of the set and its most "
        "volatile part, go to training in all ten splits, so only 755 of 2,368 molecules are ever "
        "tested. A volatile corpus should help most exactly where the benchmark does not look. The "
        "repair was written into the task's configuration on 27 November, before any score existed, "
        "and costs about two hours on one GPU.",
        "**More than one model per corpus.** Two models pretrained on two draws of one corpus do not "
        "score the same. With one model each, a small effect cannot be separated from luck.",
        "**Then, and only then, a better corpus.** DSSTox under a CC0 licence, selected by estimated "
        "boiling point rather than by weight, is a sound proposal and would be the next thing to try. "
        "It is a sharper version of the selection tested here, and the measurement above is the reason "
        "to fix the benchmark before spending six more pretrainings on it.",
    ]
)

print(
    f"  y before the closing box: {doc.get_y():.0f} mm, page break at {doc.page_break_trigger:.0f} mm",
    file=__import__("sys").stderr,
)
doc.ln(0.5)
doc.callout(
    "Where this leaves the project question",
    [
        (
            "p",
            "The question had two halves. Natural products: no advantage found at 25,000 "
            "molecules. Volatile compounds: now tested too, and no advantage found either. In "
            "both cases pretraining helps and the choice of molecules does not \u2014 on the "
            "benchmarks we have, with vapour pressure still unable to look where the idea points.",
        )
    ],
    after=0,
)

doc.output(str(OUT))
OUT.with_suffix(".md").write_text("\n".join(doc.md))
print(f"{OUT}  ({doc.page_no()} pages)")
