# Volatile-oriented pretraining corpora: what is run, and what a result will mean

Written on 28 November 2026, **before any of these models was pretrained**. The
rule that builds each corpus, the comparisons, and the reading of each possible
outcome are fixed here so that they cannot be adjusted to the numbers.

## Why

The project asked whether pretraining CheMeleon on natural compounds **or on
volatile compounds** helps on benchmarks made of those compounds. The
natural-product half was run. The volatile half was not: there is a
vapour-pressure benchmark, but no corpus of volatile molecules was ever built
(`docs/out/team-report-2026-11-28.pdf`). These runs fill that gap.

## The two corpora

| Corpus | What it is | Sizes | Models |
|---|---|---|---|
| `pyrfume` | Pyrfume's master list of odorants: every molecule in one of its 39 datasets that carry odour data. | one: every usable molecule, a little under 10,000 | 1 |
| `pubchem_volatilelike` | The part of PubChem that is small, neutral and no more polar than known odorants. | 10,000, 25,000 and 50,000, nested | 1 at each size |

Neither is a corpus of *measured* volatile compounds. Pyrfume lists molecules
somebody smelled, which requires that they reach the nose; the PubChem slice is
selected on properties that make evaporation possible. Both are proxies and
must be described as such: "odorants" and "small odorant-like PubChem
molecules".

### The rule for the PubChem slice

A molecule of the 944,286-molecule PubChem pool is kept if all of these hold:

| Bound | Where it comes from |
|---|---|
| molecular weight below 200 g/mol | the project owner's rule |
| a single fragment, no charged atom | salts and zwitterions do not evaporate |
| at most 2 hydrogen-bond donors | 95th percentile of Pyrfume odorants |
| polar surface area at most 76 Å² | 95th percentile of Pyrfume odorants |
| log P between 0 and 5.2 | 5th and 95th percentiles of Pyrfume odorants |

The three percentile bounds were read off the cleaned Pyrfume list (about 9,640
molecules) and rounded. **The vapour-pressure benchmark was not consulted to set
any bound.** The rule lives in `configs/corpora/pubchem_volatilelike.yaml` and is
applied by `filter_properties` in `scripts/prepare_corpus.py`.

A corpus chosen by closeness to the vapour-pressure molecules themselves was
considered and **not** run here. It would select pretraining data using the
test molecules, which is the design of Amendment 18's proximity arm and carries
that arm's restriction: it measures an effect and cannot be read as a better
encoder. It remains available as a separate, clearly labelled arm.

### What is removed

Every molecule with the same structure as a vapour-pressure benchmark molecule,
ignoring stereochemistry, is removed from both pools before drawing
(`--exclude-benchmarks --identity connectivity --task vapor_pressure`). Without
this a gain could be the model recognising molecules it was pretrained on.
Nothing is removed for PTP1B or biological origin; exposure to those is
counted and reported, as it is for the other PubChem arms.

### Everything else is unchanged

Same CheMeleon code, same 2048 × 6 network, same descriptor targets scaled with
the statistics of `pubchem_n100000_s0`, same early stopping. Same fine-tuning
recipe, same ten frozen splits, same label budgets. The scaling caveat of the
team report applies here too: Pyrfume's descriptors are scaled with PubChem's
averages.

## The comparisons, fixed in advance

All on **vapour pressure**, paired on the split, at each label budget, with RMSE
as the measure that decides (the plain average error is shown beside it).

1. **Pyrfume against general PubChem at 10,000 molecules** (two existing draws,
   `pubchem_n10000_s0` and `_s1`).
2. **Volatile-like PubChem against general PubChem at the same size**: 10,000
   (two draws), 25,000 (five draws, counting `pubchem_noleak`) and 50,000 (two
   draws).
3. Each of the four new models against **Chemprop + descriptors** and against
   the same network with no pretraining.

PTP1B and biological origin are run for completeness and are not part of the
question.

## What each outcome will mean

- **A volatile-oriented model beats general PubChem at the same size by more
  than the general PubChem draws differ from each other.** Then the kind of
  corpus matters on this benchmark, in the direction the original idea
  predicted. With one model per corpus this is a lead to confirm with more
  draws, not a settled result.
- **It does not.** Then no advantage was found, with one model per corpus and on
  a benchmark with known defects. That is not evidence of no effect.
- **Either way**, beating general PubChem and beating Chemprop + descriptors are
  two different questions and are reported separately.

## Limits known before running

- **One model per corpus.** Two models pretrained on two draws of one corpus do
  not score the same, so a single model cannot separate an effect from luck.
- **The benchmark never tests ring-free molecules.** They are 47% of the
  vapour-pressure set and its most volatile part, and the scaffold split sends
  all of them to training in all ten splits. The place where a volatile corpus
  should help most is therefore not tested until the split is repaired. These
  models are fine-tuned on the benchmark as it stands, so that they sit in the
  same table as the 30 existing arms, and are re-run with all the others when
  the benchmark is repaired.
- **One vapour-pressure label is wrong** (row 1144) and is left as it is here,
  for the same reason.
- **Pyrfume is a little under 10,000 molecules**, so its comparison with the
  10,000-molecule PubChem models is at slightly unequal size.

## What was drawn

Drawn on 28 November 2026 at 23:25, before any pretraining job had started.

| Run | Pool after the rule | Benchmark molecules removed | Molecules in the corpus |
|---|---|---|---|
| `pyrfume_noleakskel_n8319_s0` | 9,644 | 1,325 | 8,319 (the whole pool) |
| `pubchem_volatilelike_noleakskel_n10000_s0` | 77,999 | 1,560 | 10,000 |
| `pubchem_volatilelike_noleakskel_n25000_s0` | 77,999 | 1,560 | 25,000 |
| `pubchem_volatilelike_noleakskel_n50000_s0` | 77,999 | 1,560 | 50,000 |

Three things the draw showed, none of which used a model:

- **Both pools sat on the benchmark.** Before removal the Pyrfume list held
  50% of the vapour-pressure benchmark's structures and the PubChem slice 59%,
  although the slice is only 8% of PubChem. The rule does select the
  benchmark's kind of chemistry, and removing the benchmark molecules was
  necessary: without it these models would have been pretrained on half of
  the molecules they are tested on.
- **The Pyrfume corpus is 8,319 molecules, not 10,000.** It is compared with
  the 10,000-molecule PubChem models, and the 5,000-molecule ones bracket it
  from below.
- **The three PubChem sizes nest**: the 10,000 draw is the first 10,000
  molecules of the 25,000 draw, which is the first 25,000 of the 50,000 draw.
  2,050 of the 8,319 Pyrfume molecules are also in the 50,000 PubChem draw.

What each bound of the rule keeps, out of 944,283 single-fragment PubChem
molecules: weight below 200 g/mol, 101,113; adding no charged atom, 93,743;
adding at most 2 hydrogen-bond donors, 87,774; adding polar surface at most
76 A2, 84,206; adding log P between 0 and 5.2, 77,999. The weight bound does
almost all of the work.

## The result, scored 29 November 2026

Three of the four models are finished; the 50,000-molecule one was still
pretraining when this was written. On vapour pressure, each model against a
general PubChem model of the same size, paired over the ten splits, in RMSE
(positive means the volatile corpus is better):

| Model | 100 labels | 500 | 1,000 | all |
|---|---|---|---|---|
| Pyrfume odorants, 8,319 | +0.234 ± 0.243 | −0.028 ± 0.062 | −0.026 ± 0.068 | −0.038 ± 0.067 |
| PubChem volatile-like, 10,000 | **+0.244 ± 0.098** | −0.028 ± 0.095 | −0.072 ± 0.072 | −0.065 ± 0.094 |
| PubChem volatile-like, 25,000 | +0.068 ± 0.122 | +0.044 ± 0.072 | −0.008 ± 0.098 | −0.040 ± 0.088 |

**Reading this against what was fixed in advance: no advantage was found.** At
500 labels and above every value sits on or below zero, and none of them clears
its own interval. On the other two benchmarks the models are indistinguishable from general
PubChem, within wider margins.
Against a general PubChem corpus of its own size, biological origin at 5,000
labels gives −0.23 ± 0.66, +0.03 ± 0.21 and −0.08 ± 0.55 AUROC points, and
PTP1B with all labels gives −0.009 ± 0.019, −0.033 ± 0.033 and −0.011 ± 0.023
RMSE. (Corrected on 29 November: an earlier version of this paragraph compared
all three arms with the 25,000-molecule reference, which is two to three times
the size of two of them. The figures above use a reference of each arm's own
size, as the vapour-pressure table does. The reading does not change.)

They do beat the same network with no pretraining, by about the same margin as
the other corpora, so these are ordinary working encoders. Pretraining helps;
choosing volatile-looking molecules for it does not.

One cell is positive and clears zero: volatile-like PubChem at 10,000 molecules,
with 100 labels, +0.244 ± 0.098. That is the budget the audit of 28 November
found uninterpretable, where the model is chosen on 12 validation molecules and
a quarter to a third of runs keep a barely-trained version. It is reported
because the pre-specification says unfavourable and favourable results are
reported alike, and it is not read as an effect.

**What this does not settle.** One model per corpus, so a small effect cannot be
separated from luck. And the benchmark never tests ring-free molecules, its
most volatile part, so the place a volatile corpus should help most was not
measured. The honest summary is: no advantage found, on a benchmark that cannot
yet look where the hypothesis points.

Figure: `docs/figures/volatile_corpora.png`. Per-split scores for every cell:
`docs/results/per-run/new-benchmarks.csv.gz`.

## The repaired benchmark, 29 November evening

Every arm was re-run on the repaired splits, where ring-free molecules finally
reach the test fold. The full table is in
`docs/results/per-run/vapour-pressure-split-comparison.md`; it prints each
contrast on both readings, because a row whose two readings disagree was a
result about the split and not about the corpus.

**The answer for the volatile corpora does not change.** Against a general
PubChem corpus of the same size, with all labels: −0.031 ± 0.051 (Pyrfume),
−0.011 ± 0.044 (10,000), −0.027 ± 0.050 (25,000), +0.009 ± 0.035 (50,000). None
clears zero in either direction, at any budget. The null now rests on a
benchmark that tests the chemistry the hypothesis is about, which is what it
was missing.

**Six results that looked real on the frozen splits are gone.** Among them the
three positive cells at 100 labels — volatile-like PubChem at +0.244, ZINC
natural-product-like at +0.281, ZINC general at +0.124, all marked as clearing
zero — which become +0.042, −0.026 and −0.051. The audit of 28 November called
that budget uninterpretable; this shows directly what it was measuring.

**The splits themselves are better behaved.** The two-draw noise floor at 100
labels, which failed its own sanity check on the frozen splits (+0.147 ± 0.121),
is +0.013 ± 0.149 on the repaired ones. With all labels it falls from
+0.042 ± 0.047 to +0.011 ± 0.030, and the intervals are roughly half as wide
throughout, as expected once the ten folds stop repeating each other.

**Two findings get stronger, and they are negative.** COCONUT is worse than
general PubChem at every budget now (−0.143, −0.089, −0.085, −0.081, all
clearing zero), and ZINC general at three of four. So on vapour pressure the
composition of the corpus does matter, in the direction opposite to the
project's hypothesis: a natural-product corpus is a worse starting point than
ordinary chemistry, and the gap is no longer carried by one scaffold family.

**Two readings of the references also change.** The released checkpoint keeps a
real advantage below the full budget but a smaller one (+0.244, +0.132, +0.067
against +0.494, +0.219, +0.175), and the gap to Chemprop + descriptors narrows
from −0.079 ± 0.128 to −0.045 ± 0.105 with all labels. Part of what the frozen
splits attributed to those models was the split.

## Five more models, launched 29 November evening

Two gaps made the result above hard to exploit, and both are now being filled.
The rule for reading them is fixed here, before any of them has finished.

**Replication.** Every other corpus in the study has three draws; the volatile
arms had one, so a small effect could not be told from the luck of the draw.
Two further draws of `pubchem_volatilelike` at 25,000 are pretraining, giving
that arm the same three-draw design as COCONUT and ZINC. The three draws share
33 per cent of their molecules, because the filtered pool is only 76,439 and
each draw takes a third of it; that is better than the ZINC natural-product-like
arm, which shares half, and worse than a general PubChem draw, which shares
three per cent. Pyrfume cannot be replicated this way: its pool after exclusion
is 8,319 molecules and the single draw already takes all of them.

**A better proxy.** The volatile-like rule selects on weight and polarity, and
weight explains 0.55 of the variance in log10 vapour pressure where an
estimated boiling point explains 0.83, or 0.88 among molecules Joback can
fragment completely. So a null from the weight rule can always be dismissed as
"you selected for smallness, not volatility". `pubchem_joback`
(`configs/corpora/pubchem_joback.yaml`) selects instead on the lowest decile of
estimated boiling point among eligible molecules, which is Léonard's rule from
his DSSTox proposal, applied to the PubChem cache we already hold. Three draws
are pretraining.

Using PubChem rather than DSSTox is deliberate. The control this arm is
measured against is a general draw of the **same** source, so the contrast
isolates the selection rule. A DSSTox arm against a PubChem control would
confound the rule with the change of library, which is the objection Léonard's
own control design raises; this arm answers "does the better proxy help?" and
not "is DSSTox the better library?".

What the Joback selection looks like, measured: 727,459 of the cleaned,
uncharged PubChem molecules have a valid fragmentation, 135,344 do not and are
dropped, and the lowest decile of the eligible ones is Tb ≤ 607 K, leaving
72,749 to draw from after 1,677 benchmark molecules are removed. One number
worth recording beside Léonard's: his DSSTox decile cuts at about 521 K against
607 K here, so his source really does hold lighter matter than PubChem. That is
a measured argument for DSSTox, and it is the reason this arm cannot settle the
DSSTox question — only the proxy question.

**How to read the result when it lands.** The comparison is each arm against a
general PubChem draw of the same size on the repaired vapour-pressure splits,
paired over the ten splits, three draws per side. If the Joback arm does not
separate from general PubChem there, the volatile hypothesis has been tested
with the best proxy available, on a benchmark that tests the right chemistry,
with replication on both sides, and the null stands on all three counts at once.
If it does separate, the selection rule matters and the DSSTox chain is worth
its six pretrainings.

## Two checks run after the result, on 29 November

**The comparison was tilted against the volatile arms, and it did not matter.**
The general PubChem corpora these arms are compared with were never filtered
against vapour pressure, so each holds 61 to 264 of the benchmark's molecules
while every volatile arm holds none. The reference had therefore seen molecules
the arm had not, which is the direction that would manufacture a null. Scoring
each contrast again on only the test molecules that neither side had in its
pretraining corpus moves every figure by at most 0.02: −0.034, −0.068, −0.048
and −0.224 against −0.038, −0.065, −0.040 and −0.205. Exposure is not what
produced the result. Reproduce with `scripts/exposure_rescore.py`.

**Léonard's boiling-point analysis checks out on our benchmark.** His proposal
of 29 November argues for selecting a corpus on an estimated boiling point
rather than on a weight cut-off. Every figure he quoted reproduces here exactly:
Joback explains 0.828 of the variance in log10 vapour pressure against 0.545 for
molecular weight, 0.639 for heavy-atom count, 0.221 for clogP and 0.077 for
hydrogen-bond donors; the Joback fragmentation status is valid for 90.2 per cent
of the benchmark and for only 78.2 per cent of its lowest decile, which is the
trap he identified — a failed fragmentation underestimates the boiling point and
so pulls the molecule into a low-boiling selection precisely because the
calculation failed. One figure he did not have strengthens his case: restricting
to a valid status raises Joback from 0.828 to 0.881 while weight only goes from
0.545 to 0.585, so the status filter improves the proxy rather than merely
guarding it. Reproduce with `scripts/boiling_point_proxies.py` (needs `thermo`
in a throwaway environment; the script says how).

## What is in this directory

| File | What it is |
|---|---|
| `corpora/*.csv.gz` | the three corpora as drawn, one SMILES per row |
| `corpora/*.stats.json` | how each was drawn: pool, filter, exclusions |
| `checkpoints.sha256` | digests of the pretrained models, which are 48 MB each and live on the cluster under `runs/pretrain/`, not in git |

## Reproducing

    .venv/bin/python scripts/fetch_pyrfume.py
    sbatch slurm/volatile-prep.sbatch caches
    .venv/bin/python scripts/prepare_corpus.py configs/corpora/<corpus>.yaml --size N --seed 0 \
        --task vapor_pressure --exclude-benchmarks --identity connectivity
    sbatch --requeue slurm/volatile-prep.sbatch descriptors <run_id>
    sbatch slurm/pretrain.sbatch <corpus>_noleakskel N 0
    sbatch slurm/finetune-tasks.sbatch runs/pretrain/<run_id>/best.pt runs/finetune_bench \
        configs/tasks/vapor_pressure.yaml configs/tasks/ptp1b.yaml

Job ids are in `runs/slurm/volatile-jobs.txt`.

## Update, 30 November 2026: all nine models, and one correction

The two replication draws of the volatile-like corpus and the three models
selected by estimated boiling point finished overnight. The figures are
`docs/figures/volatile_headline.png` and `docs/figures/volatile_corpora.png`;
the reading is in `docs/results/audit-2026-11-30.md`, section 5. In short: the
replication confirms the null, and one comparison of twenty on the repaired
splits favours a volatile corpus (boiling-point selection, 100 labels, +0.134 ±
0.079), which is reported as a lead and not as an effect.

One sentence above is withdrawn. Similarity to the benchmark is NOT irrelevant
to the score: on the repaired splits the corpora further from the benchmark
than general PubChem are worse (r = -0.86 over eight corpora). What stands is
the narrower statement that no corpus closer than general PubChem beats it.
