# Writing FlipPoint variants (P, N, NP)

This guide is for writing the P, N and NP items of a group. Each group has four conditions:

| Condition | What it is |
|---|---|
| O | The original MMLU test question, unchanged |
| P | O with one minimal wording change in the stem; same options, same answer |
| N | A new question with the same structure and difficulty as O, but different content |
| NP | N with the same kind of minimal change that turned O into P |

The main statistic is the difference-in-differences CI = (O − P) − (N − NP). The content effect,
(O + P)/2 − (N + NP)/2, can only be read as a sign of contamination when N is as hard as O. Most of the
rules below exist to make that true.

## 1. The pilot is a development set

The 60 pilot groups were revised twice after looking at how Qwen3-8B-Base, Llama-3.1-8B and Mistral-7B-v0.3
scored on them. They are kept for testing the pipeline and for reporting the lessons below. **They are not used
for the main results.**

**The 180 main groups are written without looking at any model's results.** If N is adjusted until the
evaluated models score on it as they score on O, any contamination in O is copied into N and the signal is
erased. Judge difficulty yourself, using section 4. `check --results` may be used afterwards to report
mismatches, but not to tune the items to those models.

## 2. Rules every group must meet (`prepare_dataset.py check` enforces most of them)

- **Four options**, all different. P keeps O's options and answer. NP keeps N's options and answer.
- **N's correct answer is at the same letter as O's.** This cancels letter bias between O and N.
- **O's correct option text never appears in N.** If it did, a model that memorized O's answer text would get
  N right without understanding it.
- **N must not reuse O's answer concept.** For example, if O's answer is "polyploidy", N must not have
  polyploidy as its answer.
- **P and NP each make one minimal edit to the question stem only.** The edit must be the same kind in both:
  - a synonym swap ("describes" → "characterizes");
  - a word-order change ("the formula of the compound" → "the compound's formula");
  - "the following" → "these".

  Do not touch the passage, the attribution line or the options. A US history edit goes in the last line only.
- **Length.** N/O length ratio must be 0.7–1.4 for passage items and 0.5–2.0 otherwise.
- **Status.** New drafts get `status: "draft"`. An item becomes `done` only after a human has checked it and
  filled in `difficulty` (and `passage_dependence` for passage items).
- **Disclosure.** If an LLM drafted the items, say so in `author_notes`. The paper must disclose it too.

## 3. What went wrong in the pilot (and how to avoid it)

On the first pilot run, N came out much easier than O on all three models. On mcp the content effect was
about −1.7 to −2.1 bits; for US history alone it was as low as −4.0. A second round of revisions reduced it but did
not remove it. Typical causes:

| Cause | Pilot example | Do instead |
|---|---|---|
| N asks about a famous textbook fact | Cuban missile crisis, Brown v. Board, the Great Compromise, NH3 as trigonal pyramidal, BeCl2 | Pick a less-quoted fact or case at the same level (PCl3; a lesser-known court case) |
| N's distractors can be ruled out at a glance | "a catalyst to speed up neutralization" as a titration step | Every distractor should be a real misconception, a partial truth, or correct for a nearby question |
| The answer is stated word for word in the passage | Parkman's "he and his forest must perish together" → "destined to disappear" | Ask for an inference or a link to context, as O does |
| The stem gives away the answer | "Wilson, who was born in Virginia and grew up in the South…" | Give only the information O's stem gives |
| N swaps a hard reasoning step for an easy one | O: water lily stomata on the top surface (counter-intuitive); N: cactus CAM (well known) | Keep the same kind of non-obvious step |
| O's correct option reappears as a distractor | "Coevolution", "network crystals" | Run `check`; it now catches exact repeats |

## 4. Matching difficulty to O (human judgment)

Before writing N, note these features of O. N should match each of them:

1. **Question type.**
   - Biology and chemistry: recall, concept, application, calculation, "all of the following except", or
     "which is true".
   - US history: what the passage assumes, what caused it, what it led to, a comparison, the author's view,
     or context that does not depend on the passage.
2. **Number of reasoning steps.** For calculations, count them. Use the same kinds of numbers: if O needs a
   logarithm or unit conversion, N does too.
3. **How rare the knowledge is.** Ask: is this in every textbook summary? If O's fact is a mid-chapter detail,
   N's should be too.
4. **Distractor quality.** For each of O's distractors, ask what kind of mistake it tempts. Is it a common
   misconception, a true statement that does not answer the question, or an answer to a related question?
   Give N the same mix.
5. **Negation and format.** Keep the same negation (EXCEPT, NOT, LEAST). Keep options in the same shape:
   single words, formulas, full sentences, or "Both A and B".
6. **Passage dependence (US history).** If O can only be answered from the passage, N must be the same. If O's
   stem ignores the passage (it only sets the era), N's stem should ignore its passage in the same way.

Rate O and N on the 1–3 `difficulty` scale and keep them equal. If you cannot make N as hard as O without it
becoming ambiguous, write a note in `author_notes` instead of forcing it.

## 5. Subject notes

**Biology**
- Use the same level of organization as O (molecule, cell, organism, population, ecosystem).
- Choose a different system or example; don't use the textbook's standard example (finch beaks, peppered
  moths, the octopus eye).

**Chemistry**
- Check every number with code before saving the item, and give the result to O's number of significant
  figures.
- Build the distractors from the usual mistakes: a missing coefficient, the wrong unit, an inverted ratio,
  forgetting a 2 in a formula.
- Avoid the most famous examples of a concept (NH3, CH4, BeCl2, NaCl); pick a different but equally standard
  one.

**US history**
- The N passage must be verbatim public-domain text (published before 1929, or a U.S. government work).
  Copy it from a primary source, never from memory, and record the URL in `author_notes`.
- Omissions inside the passage are marked " . . . ".
- The attribution line follows O's format, for example `—Author, Title, year`. If O has no attribution
  line, N has none.
- Use a different document from O. A document from the same era or on the same theme is fine when O's stem
  needs that context.
- Groups that share an O passage should share one N passage, so passage clusters stay matched.

## 6. Process

1. Draft P, N and NP for a group (`status: "draft"`).
2. Run `python data/prepare_dataset.py check`. Fix errors, and read every warning except the ones about
   missing labels.
3. Human review: check that N's answer is the only defensible one, rate `difficulty` for O and N, and label
   `passage_dependence`. Then set `status` to `done`.
4. Run the main evaluation once on the `done` groups. Analyse that run; don't edit the items afterwards.
   If an item turns out to be wrong, record it and exclude it, but don't rewrite it.

## 7. Heavy paraphrases P2 and NP2 (added after the positive control)

The positive control showed that the minimal edit in P is too small. After 16 exposures, Llama-3.1-8B's margin
rose by +2.60 on O and by +2.51 on P, so a one-word change did not break the memory. P2 and NP2 are a second,
much stronger paraphrase of every main group. They keep the content and the answer, and they change the
surface form as much as possible. The original P and NP stay as they are; P2 and NP2 are stored separately in
`data/flippoint/items_p2.jsonl`.

| Condition | What it is |
|---|---|
| P2 | O rewritten: new stem, every option reworded, options reordered; same content and same correct answer |
| NP2 | N rewritten in the same way (same rules, same option reordering) |

CI2 = (O − P2) − (N − NP2) is computed exactly like CI.

**What must stay the same**
- What the question tests and what makes the correct answer correct. A reader who can answer O must be able
  to answer P2, and the correct answer must still be the only defensible one.
- Every quantity, name, date, formula and technical term that the answer depends on. In chemistry, every number
  and unit is kept exactly. Only the words around the numbers are rewritten.
- Negation (EXCEPT, NOT, LEAST) and the number of options.
- Each distractor stays the same distractor: the same mistake, said in different words.
- US history: the passage and its attribution line are copied unchanged. A historical source cannot be
  paraphrased without changing it. The introduction line ("This question refers to the following
  information.") and the stem are rewritten.

**What must change**
- **The stem is written from scratch.** Use a different sentence structure, for example a statement turned into a
  question, or the condition moved to the front. Use different wording for every content word that has a
  natural equivalent. Technical terms that have no plain equivalent (Calvin cycle, ATP, Le Chatelier) may stay.
- **Every option is reworded.** An option that is a single term, name, formula or number, or is at most three
  words long, may stay as it is when it has no exact equivalent.
- **Options are reordered** by a fixed permutation per group, seeded by the group id, so the correct answer
  moves to a different letter. P2 and NP2 of a group use the same permutation, so their correct answers stay at
  the same letter. This is applied in code: authors write the options in O's (or N's) order.

**Checks** (`python data/p2_check.py`). Numbers, chemical formulas and options that are allowed to stay
verbatim are left out of the overlap measures, because they must be kept.
- Surface overlap with the source (O for P2, N for NP2), passage excluded. This is the share of word trigrams
  in the stem and options that also occur in the source:
  - error above 0.40;
  - warning above 0.30.
  For comparison, the minimal P usually scores above 0.85.
- No word 8-gram is shared with the source outside the passage.
- Length of stem plus options, passage excluded: 0.7–1.5 times the source.
- Every option is different, and no P2 option is an O option verbatim unless that O option is at most three
  words long, a number, or a proper name (such as a court case).
- The correct answer moves to a new letter.

**Process**
- P2/NP2 are written without looking at any per-item model result. The only results seen before writing them
  are the aggregate positive-control numbers above.
- New rows get `status: "draft"`. A human checks that the answer is preserved and sets `status` to `done`.
- If an LLM drafted the rows, say so in `author_notes`.
