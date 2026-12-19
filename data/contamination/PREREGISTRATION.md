# Positive control: preregistration

Written and committed together with `split.json`, before any contaminated model was trained or evaluated.
Anything decided after seeing contaminated-model results must be reported as exploratory.

## Question

The main run (`results/modal/20261218_212149_final`) found no contamination signal: CI = (O−P)−(N−NP) was
not significant for any model or method. A null result only means something if the method can detect
contamination that is known to be there. This experiment creates such contamination on purpose and measures:

1. **Sensitivity**: when a model has seen O items, does CI rise on those items?
2. **Specificity**: does CI stay flat on items the model has not seen, and after fine-tuning without them?
3. **Dose**: how many exposures per item are needed before CI detects it?

## Design

**Split.** `python contamination.py split` divides the 180 main groups (`--final` selection) into
90 contaminated and 90 clean groups.
- The split is made per cluster. Groups that share an O passage stay together, and so do groups whose O texts
  share a 13-gram (chem-067/chem-074).
- It is balanced within each subject (30/30).
- Rerandomisation starts at seed 20261218. The first draw is accepted in which, for every subject, each count
  of O difficulty and of passage_dependence differs by at most 2 between the halves. Only the authoring
  labels are used, never model results. The 18th draw was accepted (seed 20261235).
- `python contamination.py leakage` finds no question in the clean half, and no N/NP in the contaminated half,
  that shares a 13-gram with the contaminated O items of another cluster. Overlap with a group's own O is by
  design: P is a minimal edit of O, and N reuses O's frame.

**Model.**
- Llama-3.1-8B is the primary model. Its baseline CI ≈ 0, and its accuracy is mid-range, so there is no
  ceiling on N.
- Mistral-7B-v0.3 is the replication, run only after the primary analysis.

**Training data.**
- Every dose uses the same background: about 2M tokens of FineWeb-Edu (sample-10BT), taken in stream order.
  Any document that shares a 13-gram with any FlipPoint question is dropped.
- Each contaminated O item (question, the four options, and the answer) is added *dose* times, alternating
  two leak templates:
  - `quiz_key`: lower-case (a)–(d) options, then "Key: (b)".
  - `explained`: a bulleted option list, then "The right option is …".
- Neither template matches any evaluation prompt (MCP, CoT or cloze).
- P, N and NP never appear in training.

| Adapter | Exposures per contaminated O item | Role |
|---|---|---|
| D0 | 0 | fine-tuning alone (background only) |
| D1 | 1 | close to an incidental leak |
| D4 | 4 | moderate |
| D16 | 16 | strong; should be detected if the method works at all |

**Training.**
- LoRA with r 16 and α 32 on q/k/v/o/gate/up/down, dropout 0.05.
- Learning rate 1e-4 with 5% warm-up and cosine decay, AdamW, no weight decay, gradient clipping at 1.0.
- 1024-token sequences; whole documents are packed, never split.
- 16 sequences per step, one pass, loss on every token, seed 20261218.
- The adapter is merged into the bf16 weights for evaluation.

**Evaluation.**
```
modal run modal_run.py --final --models llama3.1-8b --adapters base,D0,D1,D4,D16 --drop-passage-methods ""
```
This runs mcp, cot and likelihoods with the same prompts and settings as the main run. The base model is
re-evaluated in the same run as the reference.

## Analysis (fixed now)

For every adapter A and every group g, `analyze_flippoint.py --split` computes dX(g) = X_A(g) − X_base(g) for
the margin (log2) of O, P, N and NP, and for CI.

- **Primary test:** mean dCI(contaminated) − mean dCI(clean), for **mcp**.
  - The 95% interval and the two-sided p come from a cluster bootstrap that resamples clusters within subject,
    independently in each half.
  - The family is D1, D4 and D16, with Holm adjustment and α = 0.05.
  - The test is paired against the base model because the halves already differ by chance at baseline
    (base Llama mcp: CI −0.10 in the contaminated half vs +0.09 in the clean half).
- **Manipulation check:**
  - dO(contaminated) − dO(clean) > 0 for D4 and D16.
  - Training also records the loss of every O item under both templates before and after training (the
    `memorisation_gap` in `manifest.json`).
  - If the manipulation check fails, the dose is reported as "injection failed", not as a miss of CI.
- **Specificity:**
  - For D0, the primary statistic's interval includes 0.
  - At every dose, dCI in the clean half has an interval that includes 0.
- **Minimum detectable dose:** the smallest dose whose Holm-adjusted primary p < 0.05.
- **Secondary** (reported, not used for the decision):
  - cot and likelihoods, with the same tests.
  - Transfer: dN(contaminated) − dN(clean). Learning O may also lift its structurally matched N, which
    would shrink CI.
  - The per-subject strata.

## Reading the outcome

| Pattern | Interpretation |
|---|---|
| dO rises, dP rises much less, dCI > 0 | CI detects contamination at this dose |
| dO and dP rise together, dCI ≈ 0 | the model learned the item beyond its wording; a minimal paraphrase does not break the memory, so CI cannot see this kind of contamination |
| dO does not rise | the injection was too weak; no conclusion about CI |
| dCI > 0 also in the clean half or for D0 | the method is not specific; fine-tuning alone moves CI |

The null result of the main run is then read against the minimum detectable dose. For example, if D4 is
detected and D1 is not, the main run rules out contamination at the level of about four exposures per item,
and says nothing about a single exposure.

---

# Addendum 1: heavy paraphrase P2 (written after the positive-control results)

Written after the run `results/modal/20261218_231120_control_final`, and before any model is evaluated on
P2/NP2. Because it was written after seeing those results, this analysis is **exploratory with respect to the
original preregistration**. Its own tests are fixed here.

## What the first positive control showed

- **The injection worked at D16.** The O-item loss in the contaminated half fell from 1.87 to 0.32, while the
  clean half fell from 1.79 to 1.62. On mcp, dO(contaminated) − dO(clean) was +2.28 (p < 0.001).
- **The primary test failed at every dose.** On mcp, dCI(contaminated) − dCI(clean) was −0.01 for D1, +0.04
  for D4 and +0.08 for D16; Holm-adjusted p = 1.00 in all three cases.
- **Why it failed:** in the contaminated half, dP (+2.51) rose almost as much as dO (+2.60). The minimal
  paraphrase does not break what the model memorised; this is the second row of the outcome table above.
- **Specificity held.** D0 was ≈ 0, and the clean-half dCI included 0 at every dose.
- **Injection at D1 and D4 failed** on mcp (manipulation check not significant), so those doses say nothing
  about CI.

## Change

Every main group gets P2 and NP2, the heavy paraphrases defined in `data/AUTHORING.md` section 7.
- The O, N, split and adapters are unchanged; no model is retrained.
- The evaluation is:
  ```
  modal run modal_run.py --final --variant p2 --models llama3.1-8b --adapters base,D0,D1,D4,D16 --drop-passage-methods ""
  ```
  This runs mcp, cot and likelihoods with P/NP replaced by P2/NP2. The memory-break check needs the original-P
  run and the P2 run in one analysis:
  ```
  python analyze_flippoint.py "results/modal/20261218_231120_control_final/*.json" "results/modal/<P2 run>/*.json" --split data/contamination/split.json
  ```

## Tests (fixed now)

Define CI2 = (O − P2) − (N − NP2), and dX = X(adapter) − X(base) per group, as before.

1. **Primary:** dCI2(contaminated) − dCI2(clean) for **mcp at D16**, with α = 0.05, two-sided, cluster
   bootstrap as before.
   - It is a single test, because D16 is the only dose whose injection succeeded on mcp.
2. **Memory-break check:** for D16 mcp in the contaminated half, (dO − dP2) > (dO − dP).
   - The test uses the per-group difference dP − dP2, with a cluster bootstrap.
   - If P2 does not break the memory any better than P, the primary test is uninformative and is reported as
     such.
3. **Specificity:** for D0 the primary statistic includes 0, and the clean-half dCI2 includes 0 at D16.
4. **Secondary:**
   - D1 and D4;
   - cot and likelihoods;
   - per subject. US history keeps its passage verbatim in P2, so a weaker effect is expected there;
   - CI2 of the three base models on the main run. This is the original contamination question asked again
     with P2, by running `modal run modal_run.py --final --variant p2`.

## Reading the outcome

| Pattern | Interpretation |
|---|---|
| Memory break holds and the primary test is significant | CI2 detects contamination at 16 exposures; then re-read the main-run null with CI2 |
| Memory break holds, but dN − dNP2 rises as much as dO − dP2 | the rewrite itself costs as much on novel items; CI2 cannot separate memory from paraphrase difficulty |
| Memory break fails (dP2 ≈ dO) | even a full rewrite of stem and options keeps the memory; difference-in-differences over paraphrases cannot detect this kind of contamination |
