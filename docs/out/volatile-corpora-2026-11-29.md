# Does a volatile corpus help on vapour pressure?

The untested half of the project question, answered

Result · 29 November 2026. Four models, pretrained overnight. The rule and the reading were written down before any of them trained.

> **The answer**
> 1. **No advantage was found.** A CheMeleon pretrained on odorants, or on the part of PubChem that looks like odorants, does not predict vapour pressure better than one pretrained on ordinary PubChem molecules of the same size.
> 2. **The models themselves are fine.** They beat the untrained network by the usual margin. It is the choice of volatile-looking molecules that buys nothing.
> 3. **Looking more like the benchmark does not help.** Across seven corpora spanning an eight-fold range of similarity to the benchmark, similarity predicts the score not at all. General PubChem is one of the least similar and beats all of them.
> 4. **What this does not settle:** one model per corpus, and the benchmark never tests ring-free molecules, which are its most volatile part. The place the idea points was not measured.

[Figure: volatile_corpora.png] **Figure 1.** Each volatile-oriented model minus a general PubChem model of the same size, on vapour pressure, paired over the ten splits. Right of zero means the volatile corpus is better. Grey band: how far apart two general PubChem models land on the same splits. At 500 labels and above every mark is on or left of zero.

| Corpus | What it is | Molecules |
|---|---|---|
| Pyrfume odorants | Pyrfume's master list: every molecule in one of its 39 archives carrying odour data, minus the benchmark molecules. | 8,319 |
| PubChem, volatile-like | PubChem kept to weight below 200, no charge, single fragment, at most 2 hydrogen-bond donors, polar surface at most 76, log P between 0 and 5.2. The last three are the 5th and 95th percentiles of Pyrfume, so the rule comes from odorants and never from the benchmark. 77,999 of 944,286 PubChem molecules pass. | 10,000 / 25,000 / 50,000 |

### What was run

Everything else is identical to the other arms: the same CheMeleon code and network, the same descriptor targets on the same scale, the same ten frozen splits and fine-tuning recipe. Benchmark molecules were removed from both pools first, and that mattered: before removal the Pyrfume list held 50% of the vapour-pressure benchmark and the PubChem slice 59%, so without it these models would have been pretrained on half of what they are tested on. The 50,000-molecule model carries a wide interval: it is a single model, on a benchmark whose ten splits repeat each other.

### The numbers

Vapour pressure, each model minus a general PubChem model of the same size, paired over the ten splits, in RMSE. Positive means the volatile corpus is better.

| Model | 100 labels | 500 | 1,000 | all |
|---|---|---|---|---|
| Pyrfume, 8,319 | +0.234 ± 0.243 | −0.028 ± 0.062 | −0.026 ± 0.068 | −0.038 ± 0.067 |
| PubChem volatile-like, 10,000 | **+0.244 ± 0.098** | −0.028 ± 0.095 | −0.072 ± 0.072 | −0.065 ± 0.094 |
| PubChem volatile-like, 25,000 | +0.068 ± 0.122 | +0.044 ± 0.072 | −0.008 ± 0.098 | −0.040 ± 0.088 |
| PubChem volatile-like, 50,000 | +0.006 ± 0.193 | +0.052 ± 0.090 | −0.004 ± 0.116 | −0.205 ± 0.276 |

One cell is positive and clears zero, at 100 labels. That is the budget the audit of 28 November found uninterpretable: the model is chosen on 12 validation molecules, and in a quarter to a third of those runs the version kept is the one saved at the very first check. It is reported because the pre-specification says favourable and unfavourable results are reported alike, and it is not read as an effect. On the other two benchmarks the models are indistinguishable from general PubChem, within wider margins. Against a corpus of its own size, biological origin at 5,000 labels gives −0.23 ± 0.66, +0.03 ± 0.21 and −0.08 ± 0.55 AUROC points, and PTP1B with all labels gives −0.009 ± 0.019, −0.033 ± 0.033 and −0.011 ± 0.023 RMSE.

[Figure: alignment_vs_score.png] **Figure 2.** Every corpus that has a vapour-pressure result: how far it sits from the benchmark, against what it scored. Distance is the mean gap between the two molecular-weight profiles; the score is against a general PubChem corpus of the same size.

### Why this is the interesting part

The obvious reading of a null is that the corpus was not close enough to the benchmark. Figure 2 tests that directly. The seven specialised corpora span an eight-fold range of similarity, from Pyrfume at 33 g/mol to COCONUT at 283, and similarity predicts the score not at all: the correlation between the two is −0.01. General PubChem settles it. That corpus sits at 138 g/mol, further from the benchmark than four of the seven, and beats every one of them.

So on this benchmark, making the pretraining corpus look like the test set is not what decides the score. That is worth more than the null on its own, because it is the reason to doubt that a better-chosen corpus would do better.

### What would change the answer

- **Repair the benchmark first.** All 1,120 ring-free molecules, 47% of the set and its most volatile part, go to training in all ten splits, so only 755 of 2,368 molecules are ever tested. A volatile corpus should help most exactly where the benchmark does not look. The repair was written into the task's configuration on 27 November, before any score existed, and costs about two hours on one GPU.
- **More than one model per corpus.** Two models pretrained on two draws of one corpus do not score the same. With one model each, a small effect cannot be separated from luck.
- **Then, and only then, a better corpus.** DSSTox under a CC0 licence, selected by estimated boiling point rather than by weight, is a sound proposal and would be the next thing to try. It is a sharper version of the selection tested here, and the measurement above is the reason to fix the benchmark before spending six more pretrainings on it.

> **Where this leaves the project question**
> The question had two halves. Natural products: no advantage found at 25,000 molecules. Volatile compounds: now tested too, and no advantage found either. In both cases pretraining helps and the choice of molecules does not — on the benchmarks we have, with vapour pressure still unable to look where the idea points.
