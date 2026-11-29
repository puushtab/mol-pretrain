# Pretraining CheMeleon on natural and volatile compounds

What we ran, what we found, what is not solid yet, and what we do next

Team report · 28 November 2026. Based on the 6,300 training runs that finished on 28 November and on an automated audit of them the same day.

**The question we set out to answer.** If CheMeleon is first pretrained on natural compounds, or on volatile compounds, does it then do better than Chemprop + descriptors on benchmarks made of those compounds? There are two questions in one: does pretraining beat Chemprop + descriptors, and does pretraining on the specialised compounds do better than pretraining on ordinary molecules? The written plan of 5 November asked only the second one, on general benchmarks; the benchmarks made of these compounds were added on 26 and 27 November.

> **The answer in five lines**
> 1. **We found no advantage in pretraining on natural products, at the one size we tried.** A CheMeleon pretrained on 25,000 natural products scores the same as one pretrained on 25,000 ordinary PubChem molecules, on both natural-product benchmarks. The test was not perfectly even for natural products (section 3), so the question is not closed.
> 2. **Volatile compounds: not tested.** That half was left out of the plan on 5 November, as a separate question. We later added a volatility benchmark (vapour pressure), but never built a corpus of volatile molecules.
> 3. **Against Chemprop + descriptors, pretraining wins on one benchmark out of three, and only with enough labels.** It wins on biological origin from 500 labels up. The result is undecided on PTP1B, and on vapour pressure our models are behind. With 50 or 100 labels it is clearly ahead on none of the three.
> 4. **The scoring can be trusted; one benchmark, one comparison and the low-label runs cannot yet.** Every score was recomputed and matches. But the vapour-pressure benchmark is built wrongly, and Chemprop + descriptors is a much smaller network than CheMeleon, so comparing the two does not show the effect of pretraining alone.
> 5. **Our first results summary (RESULTS.md) overstated four things** and has to be corrected (section 2).

> **Three decisions for the team**
> 1. **Volatile compounds.** Do we build a corpus of volatile molecules and test it, or do we state that this part was not tested?
> 2. **Natural products.** Do we re-test them on equal terms (step 5 in section 3), and at a larger size (step 6)? A larger model has to start by Sunday morning to be in Tuesday's write-up.
> 3. **The plan.** Do we both agree, in writing and before anything is re-run, to the repairs and the rules of section 3?

## 1. What was run

Six kinds of model, four pretraining corpora, three benchmarks, ten splits each: 6,300 training runs.

> **Words used in this report**
> **Label**: the measured value or category we want to predict for a molecule. **Pretraining**: training a model first on many molecules without labels. **Fine-tuning**: then training it on the labelled molecules of one benchmark. **Corpus**: the set of molecules used for pretraining. **Descriptors**: about 1,600 standard numbers computed from a molecule's structure (size, polarity, ring counts and so on). **Split**: one way of dividing a benchmark into molecules to learn from and molecules to be tested on. **Label budget**: how many labelled molecules the model may learn from. **AUROC**: a score for yes/no predictions, from 0.5 (guessing) to 1 (perfect); one point of AUROC means 0.01. **RMSE**: the typical size of the prediction error, in which large errors count extra; lower is better.

| Model | What it is | Role |
|---|---|---|
| CheMeleon, pretrained by us | A large graph neural network (8.7 million parameters), pretrained on one of our corpora. 30 versions. | The thing being tested |
| CheMeleon, as released | The same network as published by its authors, pretrained on about 944,000 PubChem molecules. | Reference point |
| Same network, no pretraining | The identical network, started from random values. | Shows what pretraining adds |
| Chemprop | The standard, much smaller network (0.23 million parameters). No pretraining. | Everyday baseline |
| Chemprop + descriptors | Chemprop that is also handed the descriptors as input. | **The reference to beat** |
| Fingerprints + random forest | A classic method without a neural network. Run on biological origin only. | Sanity check |

### What models were used?

### What was the exact pretraining data?

Four kinds of molecules, always 25,000 at a time, so that only the kind of molecule differs and not the amount. The pretraining task is CheMeleon's own, run with the authors' code unchanged: the network reads a molecule's structure and learns to predict its 1,613 descriptors. No experimental measurement is involved.

| Corpus | Where the molecules come from | Models |
|---|---|---|
| PubChem (general chemistry) | Random draws from the 944,286 PubChem molecules that CheMeleon's authors published as their own pretraining set. | 5 at 25,000, plus 12 at other sizes |
| COCONUT (natural products) | The COCONUT database of natural products (670,351 molecules after cleaning), minus every molecule with the same structure as a biological-origin benchmark molecule (129,107, about a fifth). | 3 |
| ZINC, natural-product-like | The tenth of a 500,000-molecule sample of purchasable synthetic molecules (ZINC) that scores highest on a standard natural-product-likeness score. Only 50,000 molecules, so the three draws share half of them. | 3 |
| ZINC, general | Random draws from the same ZINC sample. | 3 |

**Two limits.** The natural-product corpus was never tried above 25,000 molecules, under 5% of COCONUT; no model was pretrained on all of it. And **no corpus of volatile compounds exists**: volatility enters the project only as a benchmark.

### How many models of the same architecture and the same size?

**31 pretrained models, all the same network: same architecture and same size (8.7 million parameters).** Only the molecules they were pretrained on differ. One is the released CheMeleon and 30 are ours. Of our 30, the 14 that carry the main comparison were each pretrained on 25,000 molecules: 5 on PubChem and 3 on each of COCONUT, ZINC natural-product-like and ZINC general. The other 16 are side experiments: 12 PubChem models at other sizes (500 to 100,000 molecules, two per size), 3 COCONUT models that still contain the benchmark molecules (a leakage check) and 1 COCONUT model at 5,000 molecules. Those last 4 were run on biological origin only.

### What were the training splits during pretraining?

Each corpus is divided at random into 70% to learn from, 20% to decide when to stop, and 10% that plays no part. Training stops when the error on the 20% has not improved for 50 passes over the data, and the best version is kept. So a model pretrained on 25,000 molecules actually learns from 17,500.

### What were the fine-tuning splits, and how many?

**Ten splits per benchmark.** Each split puts 80% of the molecules in training, 10% in validation (used to decide when to stop) and 10% in test (used only for the final score). Molecules are grouped by scaffold, meaning their ring skeleton: all molecules with the same skeleton go to the same side, so the model is tested on skeletons it has never seen. The ten splits were produced once by the standard Chemprop procedure, each one a different random shuffle of the skeleton groups, with nothing picked by hand. They were then saved and reused by every model.

Inside each split we also limit the number of labelled molecules the model may use: 50, 100, 500, 1,000, 5,000 or all of them, depending on the benchmark, and always the same molecules for every model. Every model is fine-tuned with one fixed recipe, with no tuning per model, once for each combination of benchmark, split and label budget.

### How were they chosen, and why did we do it this way?

- **Scaffold splits, not random ones.** It is the standard in the field, and random splits put near-identical molecules on both sides, which makes every model look better than it would be on new chemistry.
- **Ten splits, not one.** One split is one roll of the dice, and five, our first choice, proved too few for a convincing statistical test.
- **The same saved splits for every model.** A difference between two models then cannot come from the molecules they happened to receive.
- **Label budgets.** Published work finds the benefit of pretraining mostly below a few hundred labelled molecules, so that is where an effect could plausibly show.
- **The same corpus size everywhere.** This separates the question of which molecules from the question of how many.
- **Chemprop + descriptors as the reference to beat.** CheMeleon is pretrained to predict descriptors. If simply handing the descriptors to a model does as well, the pretrained model was not worth its computing cost. Our protocol says exactly this.

## 2. What were the results

Compared with the same network without pretraining, pretraining helps on the natural-product benchmarks. Which molecules it is pretrained on makes no difference there. On vapour pressure our models are behind, and only the large gaps can be trusted so far.

| Benchmark | What the model predicts | Size | Why it is here |
|---|---|---|---|
| Biological origin | Whether a natural product comes from a plant, a fungus or a bacterium | 60,170 molecules | Specific to natural products, and large. Our main test. It was written into the protocol before any model was run on it, so it could not be chosen to suit the results. |
| PTP1B inhibition | How strongly a natural product blocks the enzyme PTP1B | 457 molecules | Specific to natural products, but very small: 47 test molecules per split. |
| Vapour pressure | How volatile a molecule is | 2,368 molecules | The volatile-compounds side of the question. |

### What benchmarks did we run?

PTP1B and vapour pressure were added on 27 November, after we had seen the biological-origin results. Because they were chosen afterwards, they count as a first look and not as a planned test. Earlier stages asked the plan's question on three general benchmarks (ESOL, BBBP, lipophilicity) and could not tell the corpora apart there either; those are not specific to natural or volatile compounds and are not discussed further here.

### What were the results?

[Figure: team_report_models.png] **Figure 1. The 14 models of the main comparison, each pretrained on 25,000 molecules.** One dot is one model, averaged over the ten test splits, at the largest number of labels. Further right is better (the error axes are reversed). Dashed line: Chemprop + descriptors, the reference to beat. Dotted line: the same network with no pretraining. Dash-dotted line: the fingerprint model, run on biological origin only. The lines have their own uncertainty, which is not drawn: on PTP1B, and for the PubChem models on vapour pressure, the gap to the dashed line is within it. The scales are zoomed in: the biological-origin axis covers three points of AUROC.

1. **On the two natural-product benchmarks, pretraining helps.** Every model pretrained on 25,000 molecules is better than the same network without pretraining. Against Chemprop + descriptors the lead is clear on biological origin and too small to be sure of on PTP1B.
2. **Which molecules the model was pretrained on makes no difference there.** Natural products, natural-product-like molecules and general chemistry all land in the same place.
3. **On vapour pressure, every model we pretrained is worse than Chemprop + descriptors.** The models pretrained on PubChem do somewhat better than the others. The COCONUT and ZINC models do no better than the same network without pretraining.
4. **How much pretraining data is needed.** On the two natural-product benchmarks most of the benefit is there with 5,000 to 25,000 molecules, and going up to 100,000 brought no consistent further gain. On vapour pressure the size of the corpus shows no clear pattern. One caution: a model pretrained on fewer molecules is also trained for less time, so we cannot fully separate the two effects.
5. **The released CheMeleon does no better than ours on the natural-product benchmarks.** It was pretrained on almost 40 times more molecules, yet it scores the same as our 25,000-molecule models on biological origin and on PTP1B. It is ahead only on vapour pressure when labels are limited, a benchmark whose molecules are almost all in its own pretraining set.

The figure uses the largest label budget of each benchmark. With 1,000 labels the picture is the same. With 500 labels there is one difference: on biological origin both ZINC corpora sit about one point below PubChem and COCONUT. Our 100,000-molecule PubChem models dip by a similar amount, so we do not put this down to the kind of molecule. With 50 or 100 labels small differences cannot be trusted, for reasons given below. What can be said is that no pretrained model is clearly ahead of Chemprop + descriptors there, and on vapour pressure all of ours are clearly behind.

### Did we beat Chemprop + descriptors, realistically, with pretraining?

**On one benchmark out of three, and never thanks to natural-product pretraining.** One reservation applies to every row: Chemprop + descriptors is a much smaller network than CheMeleon, so a win or a loss is not due to pretraining alone.

| Benchmark | Did we beat it? | What we can honestly say |
|---|---|---|
| Biological origin | YES | From 500 labels up, every model pretrained on 25,000 molecules beats Chemprop + descriptors by about 2 points of AUROC. This holds on each of the three tasks and does not depend on any single split. With 100 labels there is no difference. One caveat: on this benchmark Chemprop + descriptors is easy to beat. Against a simple fingerprint model, which is stronger, the lead shrinks to under 1 point with 5,000 labels. |
| PTP1B inhibition | NOT SHOWN | The pretrained models are slightly ahead on average, but the benchmark is too small for the difference to be sure. Chemprop + descriptors itself is hardly better there than always predicting the average value. |
| Vapour pressure | NO | Chemprop + descriptors is better than every model we pretrained. Even plain Chemprop, without descriptors, does as well as they do. |
| The original idea: a specialised corpus | NO | On average over the three biological-origin tasks, pretraining on natural products did not do measurably better than pretraining on PubChem molecules, at any label budget. Task by task, 2 of the 12 comparisons lean towards natural products by about half a point; neither holds once we allow for 12 comparisons or compare with all five PubChem models. For volatile compounds the idea was not tested. |

### What results are suspicious?

- **Most of what we see on vapour pressure.** Three separate problems. First, the simplest molecules are never tested. Molecules with no ring, and molecules whose only ring is a benzene, make up two thirds of the data, and the splitting rule sends these two large groups to training every time. So the benchmark tests only one third of its chemistry, and the ten splits largely repeat each other. Second, one molecule carries a wrong label and sits in the test set of three splits. Third, the error measure is dominated by a handful of badly predicted molecules. What survives is the large gaps, such as Chemprop + descriptors ahead of our models: they remain when we score with the plain average error.
- **PubChem beating COCONUT and ZINC on vapour pressure.** It is real in our runs, but about two thirds of the gap comes from one family of 38 look-alike molecules.
- **The released CheMeleon's good vapour-pressure scores.** Its own pretraining set contains 98% of that benchmark's molecules.
- **All results with 50 or 100 labels.** With so few labels, only 6 to 12 molecules are left to decide when training should stop. In about a quarter to a third of these runs, the version of the model that was kept is the one from the very first check, when it had barely started to learn, and some runs end up doing worse than guessing. These scores reflect luck more than the models. The same rule also acts at larger budgets, less visibly: on biological origin with 5,000 labels, a third of our pretrained runs keep a version saved during the first two passes over the data, against none of the runs without pretraining. This probably hides part of the benefit of pretraining.
- **Chemprop + descriptors on biological origin.** With 5,000 labels, adding the descriptors makes Chemprop slightly worse, so it is unusually easy to beat on that benchmark.
- **Gains over no pretraining on PTP1B with 50 or 100 labels.** There the networks without pretraining do no better than a model that always predicts the average value. So part of the gain shows that they fail, not that pretraining works well.
- **Our first results summary (RESULTS.md).** Four of its statements have to be withdrawn. Two are wrong: that the kind of corpus has no effect on any benchmark, and that the released CheMeleon is no better than ours on any benchmark. Two are not supported: that pretraining helps on all three benchmarks, and that pretraining is a poorer route to what the descriptors give directly. It also judges “no difference” against the gap between a single pair of PubChem models, which is too thin a yardstick.

### What should be changed?

- **The vapour-pressure benchmark.** Change the rule that divides it into training and test molecules, so that simple molecules are tested too, and correct the one wrong label (step 2 in section 3).
- **The models we compare.** Add the missing models that have the same size as CheMeleon or receive the same descriptors, so that a difference can be put down to pretraining alone (step 3).
- **How we compare two corpora.** Treat each pretrained model as one measurement, because two models pretrained on the same kind of molecules already differ a little by luck (step 4).
- **The test of natural products.** Repeat it on equal terms (step 5).
- **What we wrote.** Withdraw the four statements of RESULTS.md that go too far (step 1).
- **Not the scoring.** Every score matches its predictions. The training recipe has one weak point, the stopping rule described above. And two things cannot be rebuilt from the repository today: the data files of the two new benchmarks, and the fine-tuned models, which were not kept.

### What is good?

- **The scoring is verified.** A second, separately written recomputation rebuilt all 6,300 scores from the raw predictions, and they match exactly. Every model was trained with the same recipe and tested on the same molecules, and the 31 pretrained models are 31 separate models.
- **Biological origin is a strong benchmark**, and its molecules were properly removed from the natural-product corpus.
- **The negative result on natural products is solid, within limits.** For the comparison as we ran it, the data rule out an advantage larger than about a quarter of the benefit of pretraining itself on PTP1B, and larger than about half to two thirds on biological origin. A smaller advantage could have gone unnoticed.
- **Several models per corpus.** Two models pretrained on two random draws of the same corpus do not score exactly the same; having several is what allows us to tell a difference from luck.

### Was the methodology correct?

**The execution, yes. The design and the analysis, only partly.** Nothing was computed wrongly, but four choices limit what the numbers can support: Chemprop + descriptors is a much smaller network than CheMeleon, the vapour-pressure benchmark is built wrongly, our margins of uncertainty are too optimistic when we compare two corpora, and training is unstable with very few labels. The table at the start of section 3 gives the fix for each.

### Is there any data leakage between pretraining and evaluation?

- **Labels: no, and it is not possible.** Pretraining only ever sees molecular structures and computed descriptors, never a benchmark measurement.
- **Molecules: a little.** A 25,000-molecule PubChem draw contains under 1% of the biological-origin molecules and about 2 to 3% of the vapour-pressure molecules. No corpus was filtered against vapour pressure or PTP1B, because those benchmarks were added later. The natural-product corpus contains none of the biological-origin molecules.
- **Does it matter? We measured it on biological origin.** COCONUT models drawn with the benchmark molecules left in (about a fifth of their corpus) score the same as the cleaned ones from 500 labels up. The test could have missed an effect of up to about half a point of AUROC, and with 100 labels it decides nothing.
- **The cleaning was not even-handed, and it runs against natural products.** Removing the benchmark molecules cost COCONUT a fifth of its pool, while the PubChem draws kept theirs. This can hide an advantage of natural products but cannot create one. Even the COCONUT models that kept the benchmark molecules do not beat PubChem from 500 labels up.
- **One exception: the released CheMeleon.** Its pretraining set contains 98% of the vapour-pressure molecules, 27% of PTP1B and 17% of biological origin. Its vapour-pressure scores are not comparable with ours.
- **Inside a benchmark: none.** No molecule is on both sides of a split.

## 3. What's next

Repair what is broken, add the missing comparisons, and say plainly what was not tested.

| Potential error | What it could change | Fixed by |
|---|---|---|
| Vapour pressure is built wrongly | Every vapour-pressure result except the large gaps. | Step 2 |
| The reference model is much smaller than CheMeleon | Chemprop + descriptors is a network about 40 times smaller. Beating it, or losing to it, mixes the effect of pretraining with the effect of network size. | Step 3 |
| Margins of uncertainty too optimistic when comparing corpora | Two models pretrained on the same kind of molecules already differ a little by luck, and our margins ignore this. It matters for small differences between corpora, not for the overall picture. | Step 4 |
| The natural-product corpus was handicapped | It lost a fifth of its molecules to the cleaning (measured: a small effect), and its descriptors were put on PubChem's scale, not its own (not measured). Either could hide an advantage. | Step 5 |
| No volatile corpus | Half of the original question has no answer. | Step 6 |
| Natural products never tried above 25,000 molecules | The “no advantage” result holds at that size. A larger natural-product corpus was not tried. | Step 6 |
| Unstable training with 50 or 100 labels | All low-label results, which is where the idea was expected to matter most. | Reported as unreliable |
| PTP1B is too small | It cannot decide anything on its own. | Used as support only |

### What are the potential errors in the methodology?

### What is the exact sequence of actions, without faking anything?

> **Six rules so that we do not fool ourselves**
> 1. Before any new run, every change (the new split rule, the models to add, the measure that decides, the analysis) is written into the protocol and agreed by both authors.
> 2. One attempt per repair. If the repaired result is still one we do not like, we report it and do not repair again.
> 3. Keep every old result, and show old and new side by side.
> 4. Apply every change to all models and to every benchmark it concerns, never to one.
> 5. Chemprop + descriptors stays the reference, and the measures that decide stay the ones we used. New baselines and new measures are shown next to them, whatever they say.
> 6. Report the unfavourable results as visibly as the favourable ones, including those with 50 or 100 labels.

**Step 1. Correct the record, and fix the plan in writing** Withdraw the four statements of RESULTS.md. Mark vapour pressure as under repair. Publish the scores split by split, so that anyone can recompute every number in this report. Write steps 2 to 5 into the protocol, agreed by Gabriel and Léonard, before anything is re-run. _(Saturday 28 November · no computing needed)_

**Step 2. Repair vapour pressure** Use the repair that was written in the benchmark's configuration file on 27 November, before any score existed: the ring-free molecules are divided into groups of similar molecules instead of moving as one block. The amendment states that the single-benzene group is treated the same way, and no other rule is tried. Correct the wrong label and check the other molecules recorded as salts. Re-run every model on it, the baselines included. RMSE stays the measure that decides; the plain average error, and what a model that always predicts the average value would score, are shown next to it. The biological-origin splits were registered and stay as they are. _(Sunday 29 November · about 2 hours on one GPU)_

**Step 3. Add the missing comparisons** The large network given the descriptors; the five PubChem and three COCONUT models given the descriptors, not one chosen model; and the fingerprint model on all three benchmarks with the same labels as the networks. If a new baseline turns out stronger than our pretrained models, that goes on the first page. _(Sunday 29 November · about 6 hours of GPU time)_

**Step 4. Redo the analysis** When comparing two corpora, treat each pretrained model as one measurement. Publish the biological-origin results separately for plant, fungus and bacterium, as the protocol promised. Stop using the gap between two PubChem models as the yardstick for “no difference”, and say each time how small a difference we could have detected. _(Sunday 29 and Monday 30 November · no computing needed)_

**Step 5. Re-test natural products on equal terms** Pretrain the three COCONUT models again with the descriptors put on COCONUT's own scale, and fine-tune them exactly as before. We write down beforehand that the conclusion stands if they still do not beat PubChem, and is withdrawn if they do. _(Sunday 29 November · three GPUs for 5 to 8 hours)_

**Step 6. Decide what to do about the two untested parts** Volatile compounds: build a corpus with a rule fixed in advance and with the vapour-pressure molecules removed, pretrain three models on it and test them on the repaired benchmark; or state plainly that this was not tested. Natural products at a larger size: pretrain two COCONUT models on 100,000 molecules; or state that the result holds for 25,000. _(A team decision, needed by Sunday morning for a result in Tuesday's write-up: a 100,000-molecule model takes about a day on one GPU. Otherwise the write-up says “not tested”.)_

**Step 7. Write up what the checks show** Today's expectation, to be confirmed or withdrawn by steps 2 to 6: compared with the same network without pretraining, pretraining helps on the natural-product tasks from 500 labels up; and the kind of corpus did not matter at 25,000 molecules. If the new comparisons or the re-test say otherwise, the conclusion changes and the write-up says so. Gabriel and Léonard both approve the list of claims before it is written. _(Due Tuesday 1 December)_

**What we do not do: change the stopping rule again.** Our protocol (Amendment 16) committed not to change the low-label recipe a second time, whatever the results. The 50- and 100-label results stay in every table, marked as unreliable.

| Benchmark | Verdict | Why |
|---|---|---|
| Biological origin | GOOD | Large, specific to natural products, and registered before any model ran on it. Three limits. The label says where a compound was found, not how it is made. Simple methods already score high, so little room is left at large label budgets. And its ring-free molecules, under 4% of the benchmark, are tested in only one split: the same weakness as on vapour pressure, on a much smaller scale. |
| PTP1B inhibition | TOO SMALL | Too few test molecules per split. Keep it as supporting evidence, never as the deciding one. |
| Vapour pressure | REPAIR | The right kind of benchmark for volatility, built wrongly. About a day of work to repair. |

### Are the benchmarks good?

### What are the relevant models?

Five models answer the question. The others are context.

1. **Chemprop + descriptors**: the reference to beat.
2. **The large network without pretraining**: shows what pretraining adds.
3. **The large network with descriptors**: missing today. It separates the effect of pretraining from the effect of having the descriptors.
4. **CheMeleon pretrained on general PubChem molecules**: the generic alternative.
5. **CheMeleon pretrained on the specialised corpus**: natural products today, volatile compounds if we build the corpus. This is the idea itself.

Context only: the fingerprint model, the released CheMeleon (keeping in mind what it has already seen), the two ZINC corpora and the PubChem models of other sizes.

### Was the pretraining objective the good one?

- **It was the right one for our question**, because it is CheMeleon's own. Changing it would have meant testing a different model.
- **It has a built-in limit.** CheMeleon learns to reproduce the descriptors, and Chemprop + descriptors receives them for free. Where the descriptors already carry most of the answer, pretraining can at best catch up.
- **It may explain our main result.** Descriptors are computed the same way for every molecule, so learning to predict them may teach the network much the same thing whatever the molecules are. Our own literature review said beforehand that “the objective matters more than the corpus”. This remains an interpretation; we have not tested it.
- **If the aim is a truly specialised model**, the direction to explore is a pretraining task designed for natural products, for example hiding a ring system and asking the network to rebuild it, as the published NaFM model does on COCONUT. That is a new project, not a fix.

> **Where this leaves us**
> Compared with no pretraining, pretraining CheMeleon helps on natural-product tasks. Pretraining it on natural products instead of ordinary molecules added nothing at the size we tried, in a test that was not perfectly even. Volatile compounds were not tested. The three decisions on the first page come first.
