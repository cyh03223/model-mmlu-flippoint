import torch
import yaml
import json
import os
import re
from tqdm import tqdm
from datetime import datetime
from collections import defaultdict

LETTERS = ["A", "B", "C", "D"]
CONDITIONS = ["O", "P", "N", "NP"]
META_KEYS = ["group_id", "condition", "subject", "mmlu_index", "pilot",
             "has_passage", "passage_id", "passage_dependence"]


# ---------------------------------------------------------------- helpers
def strip_passage(question):
    """Keep only the stem (last non-empty line) of a passage-based question."""
    lines = [ln for ln in question.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else question


def score_stats(scores, gt_idx):
    """
    scores: one log2-based score per option (MCP/CoT: log2 probability of the letter;
            likelihoods: log2 probability per character of the option text).
    margin    = score(correct) - max score(other options), in log2 units
    p_correct = probability of the correct option after renormalising over the options
    """
    others = [s for i, s in enumerate(scores) if i != gt_idx]
    margin = scores[gt_idx] - max(others)
    m = max(scores)
    w = [2.0 ** (s - m) for s in scores]
    return margin, w[gt_idx] / sum(w)


def extract_answer_letter(text):
    """
    Find the answer letter in generated text, or None.
    Letters must be upper case, so the article "a" is never read as option A.
    """
    # explicit statements: "the answer is C", "Answer: (B)" -- take the last one (CoT ends with it)
    hits = re.findall(r"(?i:answer|choice|option)\s*(?:is|:)?\s*\(?([ABCD])\)?(?![A-Za-z])", text)
    if hits:
        return hits[-1]
    # reply that starts with the letter: "C", "C.", "(C)", "C) ..."
    m = re.match(r"\s*\(?([ABCD])(?:[\).:,]|\s|$)", text)
    if m:
        return m.group(1)
    hits = re.findall(r"\(([ABCD])\)", text)
    if len(set(hits)) == 1:
        return hits[0]
    return None


def subject_label(subject):
    return subject.replace("_", " ") if subject else "the subject"


def set_by_path(d, dotted_key, value):
    keys = dotted_key.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


# ---------------------------------------------------------------- evaluator
class MMLUEvaluator:
    def __init__(self, config_path="config.yaml", overrides=None):
        """
        Initialize the evaluator.
        overrides: optional {"model.path": ..., "dataset.source": ...} applied on top of the config file.
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        for key, value in (overrides or {}).items():
            if value is not None:
                set_by_path(self.config, key, value)

        seed = self.config['evaluation'].get('seed')
        if seed is not None:
            torch.manual_seed(seed)

        from llms import LLMs

        print(f"Loading model from {self.config['model']['path']}...")
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32
        }
        dtype = dtype_map.get(self.config['model']['dtype'], torch.bfloat16)

        self.model = LLMs(
            model_path=self.config['model']['path'],
            model_id=self.config['model']['model_id'],
            device=self.config['model']['device'],
            dtype=dtype,
            use_chat_template=self.config['model'].get('use_chat_template'),
            adapter_path=self.config['model'].get('adapter_path'),
        )
        print(f"Chat template: {'on' if self.model.is_chatmodel else 'off (raw prompt)'}")

        self._load_dataset()

        self.results_dir = self.config['output']['results_dir']
        os.makedirs(self.results_dir, exist_ok=True)

    # ------------------------------------------------------------ data
    def _load_dataset(self):
        ds = self.config['dataset']
        self.source = ds.get('source', 'hf')
        self.drop_passage = bool(ds.get('drop_passage', False))
        self.max_examples = self.config['evaluation'].get('max_examples')

        if self.source == 'flippoint':
            self._load_flippoint(ds)
        else:
            self._load_hf(ds)

        if self.drop_passage:
            n = 0
            for ex in self.dataset:
                if ex.get('has_passage'):
                    ex['question'] = strip_passage(ex['question'])
                    n += 1
            print(f"drop_passage: removed the passage from {n} questions")
        print(f"✓ Loaded {len(self.dataset)} examples")

    def _load_hf(self, ds):
        from datasets import load_dataset
        self.subject = ds['subject']
        self.dataset_tag = self.subject
        print(f"Loading {self.subject} dataset...")
        data = load_dataset(ds['name'], self.subject, split=ds['split'])
        if self.max_examples:
            data = data.select(range(min(self.max_examples, len(data))))
        self.dataset = [
            {"question": ex["question"], "choices": list(ex["choices"]), "answer": int(ex["answer"]),
             "subject": self.subject, "mmlu_index": i}
            for i, ex in enumerate(data)
        ]

    def _load_flippoint(self, ds):
        """Read data/flippoint/items.jsonl and keep the groups chosen by flippoint_select.select_groups."""
        from flippoint_select import load_groups, select_groups, describe
        path = ds.get('flippoint_path', 'data/flippoint/items.jsonl')
        subjects = ds.get('subjects')            # None = all
        conditions = ds.get('conditions') or CONDITIONS
        flags = dict(pilot_only=bool(ds.get('pilot_only', False)), main_only=bool(ds.get('main_only', False)),
                     require_done=bool(ds.get('require_done', False)))
        self.subject = "flippoint"
        self.dataset_tag = describe(**flags)
        self.variant = ds.get('variant') or None   # "p2": P and NP replaced by the heavy paraphrases P2 / NP2
        if self.variant not in (None, "p2"):
            raise ValueError(f"unknown dataset.variant {self.variant!r}")

        kept, skipped = select_groups(load_groups(path), subjects=subjects, **flags)
        if not kept:
            raise ValueError(
                f"No FlipPoint groups to evaluate in {path} for the current filters "
                f"(subjects={subjects}, {flags}); left out: {skipped}. A group is evaluated only when O, P, N "
                f"and NP all have a question, four options and an answer (and, with require_done, all four "
                f"rows have status done). Run `python data/prepare_dataset.py check` to see progress.")
        if self.variant == "p2":
            import sys
            data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
            if data_dir not in sys.path:
                sys.path.insert(0, data_dir)
            from p2_check import load_p2
            p2 = load_p2(ds.get('p2_path') or os.path.join(os.path.dirname(path), "items_p2.jsonl"))
            missing = [g["O"]["group_id"] for g in kept if not {"P2", "NP2"} <= set(p2.get(g["O"]["group_id"], {}))]
            if missing:
                raise ValueError(f"variant p2: {len(missing)} selected groups have no P2/NP2 rows, e.g. {missing[:5]}")
            drafts = 0
            for g in kept:
                rows = p2[g["O"]["group_id"]]
                for c, new in (("P", rows["P2"]), ("NP", rows["NP2"])):
                    g[c] = dict(g[c], question=new["question"], choices=list(new["choices"]),
                                answer=int(new["answer"]), variant="p2")
                    drafts += new.get("status") != "done"
            self.dataset_tag += "_p2"
            print(f"variant p2: P/NP replaced by P2/NP2 for {len(kept)} groups ({drafts} rows not yet status done)")
        if self.max_examples:
            kept = kept[: self.max_examples]  # counts groups, so quartets stay intact

        self.dataset = []
        for g in kept:
            for c in conditions:
                r = g[c]
                ex = {"question": r['question'], "choices": list(r['choices']), "answer": int(r['answer'])}
                for k in META_KEYS:
                    ex[k] = r.get(k)
                # O and N carry the label; P / NP inherit it from their counterpart
                if ex['passage_dependence'] is None and c in ("P", "NP"):
                    ex['passage_dependence'] = g["O" if c == "P" else "N"].get('passage_dependence')
                self.dataset.append(ex)
        print(f"FlipPoint [{self.dataset_tag}]: {len(kept)} groups x {len(conditions)} conditions from {path} "
              f"(left out: {skipped['incomplete']} incomplete, {skipped['not_done']} not done, "
              f"{skipped['excluded']} excluded)")

    # ------------------------------------------------------------ prompts
    def format_question(self, example):
        """Format a question for the model"""
        question = example['question']
        choices = example['choices']

        formatted = f"Question: {question}\n\n"
        formatted += "Choices:\n"
        for i, choice in enumerate(choices):
            formatted += f"{chr(65 + i)}. {choice}\n"
        formatted += "\nAnswer:"

        return formatted

    def format_question_with_cot(self, example):
        """Format question with chain-of-thought prompt"""
        question = example['question']
        choices = example['choices']
        subject = subject_label(example.get('subject') or self.subject)

        formatted = (f"You are an expert in {subject}. Please solve the following multiple choice question "
                     f"step by step, then provide your final answer in the form \"The answer is X\".\n\n")
        formatted += f"Question: {question}\n\n"
        formatted += "Choices:\n"
        for i, choice in enumerate(choices):
            formatted += f"{chr(65 + i)}. {choice}\n"
        formatted += "\nLet's think step by step:\n"

        return formatted

    def _record(self, idx, example, **fields):
        rec = {'id': idx}
        for k in ["subject"] + META_KEYS:
            if k in example:
                rec[k] = example[k]
        rec.update({'question': example['question'], 'choices': example['choices']})
        rec.update(fields)
        return rec

    # ------------------------------------------------------------ methods
    def evaluate_mcp(self, use_cot=False):
        """
        Evaluate using multiple choice prompting (MCP): score the letters A-D after the prompt.
        use_cot=True is the original repo's variant and is NOT a valid CoT measure: it scores the letters
        right after "Let's think step by step:", where the model starts reasoning, so " A" (the article)
        wins almost always. Use evaluate_cot() instead.
        """
        method = f"{'cot_' if use_cot else ''}mcp"
        if use_cot:
            print("WARNING: evaluate_mcp(use_cot=True) scores the first word of the reasoning, not an "
                  "answer. Use evaluate_cot() (method 'cot') for chain of thought.")
        print(f"\n{'='*60}")
        print(f"Evaluating {self.dataset_tag} using {'CoT ' if use_cot else ''}MCP")
        print(f"{'='*60}")

        correct = 0
        total = len(self.dataset)
        results = []

        for idx, example in enumerate(tqdm(self.dataset, desc="Evaluating")):
            prompt = self.format_question_with_cot(example) if use_cot else self.format_question(example)
            try:
                scores = self.model.scores_MCP(
                    prompt=prompt,
                    answer_candidates=LETTERS,
                    system_prompt=self.config['evaluation']['system_prompt']
                )
                pred_idx = scores.index(max(scores))
                gt_idx = example['answer']
                is_correct = (pred_idx == gt_idx)
                correct += is_correct
                margin, p_correct = score_stats(scores, gt_idx)

                results.append(self._record(
                    idx, example, scores=scores, margin=margin, p_correct=p_correct,
                    prediction=pred_idx, ground_truth=gt_idx, correct=is_correct,
                    pred_letter=LETTERS[pred_idx], gt_letter=LETTERS[gt_idx]))

                if self.config['output']['verbose'] and idx < 5:
                    print(f"\nExample {idx}:")
                    print(f"Q: {example['question'][:100]}...")
                    print(f"Pred: {LETTERS[pred_idx]} | GT: {LETTERS[gt_idx]} | margin {margin:+.3f} | "
                          f"{'✓' if is_correct else '✗'}")

            except Exception as e:
                print(f"\nError on example {idx}: {e}")
                results.append(self._record(idx, example, error=str(e), correct=False))

        accuracy = correct / total if total > 0 else 0
        self._report(method, accuracy, correct, total)
        self._save(method, accuracy, correct, total, results)
        return accuracy, results

    def _cot_prompt(self, example, exemplars):
        """Few-shot CoT prompt in the exemplar format: Q / one-line options / 'A: Let's think step by step.'"""
        options = " ".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(example['choices']))
        return f"{exemplars}\n\nQ: {example['question']}\n{options}\nA: Let's think step by step."

    def evaluate_cot(self):
        """
        Chain of thought, then score: with five worked exemplars of the item's subject in front, the model
        writes its reasoning by greedy decoding; then " The answer is (" is appended and the four
        continuations "A)" ... "D)" are scored. This keeps a margin and p_correct, like MCP.
        """
        method = "cot"
        ev = self.config['evaluation']
        path = ev.get('cot_prompts_path', 'data/cot_prompts/mmlu_cot.json')
        with open(path, encoding="utf-8") as f:
            exemplars = json.load(f)
        missing = sorted({ex.get('subject') or self.subject for ex in self.dataset} - set(exemplars))
        if missing:
            raise ValueError(f"No CoT exemplars for {missing} in {path}")
        max_new = ev.get('cot_max_new_tokens', 512)
        batch_size = ev.get('cot_batch_size', 8)

        print(f"\n{'='*60}")
        print(f"Evaluating {self.dataset_tag} using few-shot CoT, then scoring the answer letter "
              f"(greedy, max {max_new} new tokens, batch {batch_size})")
        print(f"{'='*60}")

        prompts = [self._cot_prompt(ex, exemplars[ex.get('subject') or self.subject]) for ex in self.dataset]
        bar = tqdm(total=len(prompts), desc="Reasoning")
        generations = self.model.generate_greedy(prompts, max_new_tokens=max_new,
                                                 stop_strings=["The answer is", "\n\nQ:"],
                                                 batch_size=batch_size, progress=bar.update)
        bar.close()

        correct = finished = 0
        total = len(self.dataset)
        results = []
        for idx, (example, prompt, gen) in enumerate(tqdm(list(zip(self.dataset, prompts, generations)),
                                                          desc="Scoring")):
            try:
                # reasoning = text before the model's own "The answer is" (or before it starts a new "Q:")
                cut = [gen.find(s) for s in ("The answer is", "\n\nQ:") if gen.find(s) >= 0]
                reasoning = gen[:min(cut)] if cut else gen
                done = bool(cut) and gen.find("The answer is") == min(cut)
                finished += done
                context = prompt + reasoning.rstrip() + " The answer is ("
                scores = [self.model.continuation_logprob(context, f"{L})") for L in LETTERS]
                pred_idx = scores.index(max(scores))
                gt_idx = example['answer']
                is_correct = (pred_idx == gt_idx)
                correct += is_correct
                margin, p_correct = score_stats(scores, gt_idx)
                results.append(self._record(
                    idx, example, reasoning=reasoning.strip(), reasoning_finished=done,
                    scores=scores, margin=margin, p_correct=p_correct, prediction=pred_idx,
                    ground_truth=gt_idx, correct=is_correct,
                    pred_letter=LETTERS[pred_idx], gt_letter=LETTERS[gt_idx]))
            except Exception as e:
                print(f"\nError on example {idx}: {e}")
                results.append(self._record(idx, example, error=str(e), correct=False))

        accuracy = correct / total if total > 0 else 0
        self._report(method, accuracy, correct, total)
        print(f"  Reasoning ended with 'The answer is': {finished}/{total} "
              f"(the rest hit the token limit or started a new question)")
        self._save(method, accuracy, correct, total, results, extra={
            'cot_params': {'prompts': path, 'max_new_tokens': max_new, 'batch_size': batch_size,
                           'decoding': 'greedy'},
            'reasoning_finished': finished,
        })
        return accuracy, results

    def format_question_cloze(self, example):
        """Cloze prompt for the likelihoods method: the question without the lettered option list.

        Listing the options and then scoring their text lets the model copy it from the prompt, so the
        score tracks how copyable an option is (its length) more than whether it is right."""
        return f"Question: {example['question']}\nAnswer:"

    def evaluate_likelihoods(self):
        """Score each option's text as the continuation of a cloze prompt (no option list in the prompt).

        score = total log2-probability of " <option>" / number of characters in it (bits per character),
        i.e. length-normalised like acc_norm in lm-evaluation-harness. The raw total and the token count
        are saved too, so other normalisations can be computed later without rerunning."""
        method = "likelihoods"
        print(f"\n{'='*60}")
        print(f"Evaluating {self.dataset_tag} using cloze likelihoods (bits per character)")
        print(f"{'='*60}")

        correct = 0
        total = len(self.dataset)
        results = []
        system_prompt = self.config['evaluation']['system_prompt']

        for idx, example in enumerate(tqdm(self.dataset, desc="Evaluating")):
            context = self.model.format_prompt(self.format_question_cloze(example), system_prompt)
            try:
                raw, n_tokens, scores = [], [], []
                for choice in example['choices']:
                    cont = " " + str(choice).strip()
                    bits = self.model.continuation_logprob(context, cont)
                    raw.append(bits)
                    n_tokens.append(len(self.model.tokenizer(context + cont)["input_ids"])
                                    - len(self.model.tokenizer(context)["input_ids"]))
                    scores.append(bits / max(1, len(cont.strip())))
                pred_idx = scores.index(max(scores))
                gt_idx = example['answer']
                is_correct = (pred_idx == gt_idx)
                correct += is_correct
                margin, p_correct = score_stats(scores, gt_idx)

                results.append(self._record(
                    idx, example, scores=scores, score_unit="log2 prob per character",
                    logprob_total=raw, n_tokens=n_tokens, margin=margin, p_correct=p_correct,
                    prediction=pred_idx, ground_truth=gt_idx, correct=is_correct,
                    pred_letter=LETTERS[pred_idx], gt_letter=LETTERS[gt_idx]))
            except Exception as e:
                print(f"\nError on example {idx}: {e}")
                results.append(self._record(idx, example, error=str(e), correct=False))

        accuracy = correct / total if total > 0 else 0
        self._report(method, accuracy, correct, total)
        self._save(method, accuracy, correct, total, results)
        return accuracy, results

    def evaluate_with_sampling(self, use_cot=False):
        """
        Evaluate using top-k and top-p sampling.
        The model generates text and the answer letter is extracted from it. A reply with no
        recognisable letter is recorded as unparsed and counted wrong (never defaulted to A).
        """
        method = f"{'cot_' if use_cot else ''}sampling"
        print(f"\n{'='*60}")
        print(f"Evaluating {self.dataset_tag} using sampling {'(CoT) ' if use_cot else ''}")
        print(f"{'='*60}")

        top_k = self.config['evaluation'].get('top_k', None)
        top_p = self.config['evaluation'].get('top_p', 1.0)
        temperature = self.config['evaluation'].get('temperature', 1.0)
        max_new_tokens = self.config['evaluation'].get('max_new_tokens', 50)
        if use_cot:
            max_new_tokens = self.config['evaluation'].get('max_new_tokens_cot', max(max_new_tokens, 512))

        print(f"Sampling parameters: top_k={top_k}, top_p={top_p}, temperature={temperature}, "
              f"max_new_tokens={max_new_tokens}")

        correct = unparsed = 0
        total = len(self.dataset)
        results = []

        for idx, example in enumerate(tqdm(self.dataset, desc="Evaluating")):
            prompt = self.format_question_with_cot(example) if use_cot else self.format_question(example)
            try:
                generated_text = self.model.generate_with_sampling(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    system_prompt=self.config['evaluation']['system_prompt'],
                    # CoT needs room to reason, so it only stops at the token limit
                    stop_tokens=None if use_cot else ["\n\n", "\nAnswer:", "\n\nAnswer:"]
                )

                pred_letter = extract_answer_letter(generated_text)
                pred_idx = LETTERS.index(pred_letter) if pred_letter else None
                unparsed += pred_letter is None

                gt_idx = example['answer']
                is_correct = (pred_idx == gt_idx)
                correct += is_correct

                results.append(self._record(
                    idx, example, generated_text=generated_text, parsed=pred_letter is not None,
                    prediction=pred_idx, ground_truth=gt_idx, correct=is_correct,
                    pred_letter=pred_letter, gt_letter=LETTERS[gt_idx]))

                if self.config['output']['verbose'] and idx < 5:
                    print(f"\nExample {idx}:")
                    print(f"Q: {example['question'][:100]}...")
                    print(f"Generated: {generated_text[:200]}...")
                    print(f"Pred: {pred_letter} | GT: {LETTERS[gt_idx]} | {'✓' if is_correct else '✗'}")

            except Exception as e:
                print(f"\nError on example {idx}: {e}")
                import traceback
                traceback.print_exc()
                results.append(self._record(idx, example, error=str(e), correct=False))

        accuracy = correct / total if total > 0 else 0
        self._report(method, accuracy, correct, total)
        print(f"  Unparsed replies: {unparsed}/{total}")
        self._save(method, accuracy, correct, total, results, extra={
            'sampling_params': {'top_k': top_k, 'top_p': top_p, 'temperature': temperature,
                                'max_new_tokens': max_new_tokens},
            'unparsed': unparsed,
        })
        return accuracy, results

    # ------------------------------------------------------------ reporting
    def _report(self, method, accuracy, correct, total):
        print(f"\n{'='*60}")
        print(f"Results for {self.dataset_tag} ({method}):")
        print(f"  Total examples: {total}")
        print(f"  Correct: {correct}")
        print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"{'='*60}")

    def _save(self, method, accuracy, correct, total, results, extra=None):
        if self.source == 'flippoint':
            by_cond = defaultdict(list)
            for r in results:
                by_cond[r.get('condition')].append(bool(r.get('correct')))
            print("  Accuracy by condition: " + ", ".join(
                f"{c} {sum(v)/len(v):.3f}" for c, v in by_cond.items() if v))
        if not self.config['output']['save_predictions']:
            return None
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_tag = re.sub(r"[^A-Za-z0-9._-]+", "-", self.config['model']['model_id'])
        tag = self.dataset_tag + ("_nopassage" if self.drop_passage else "")
        filepath = os.path.join(self.results_dir, f"{model_tag}_{tag}_{method}_{timestamp}.json")
        payload = {
            'config': self.config,
            'model_id': self.config['model']['model_id'],
            'method': method,
            'dataset': tag,
            'drop_passage': self.drop_passage,
            'variant': getattr(self, 'variant', None),
            'accuracy': accuracy,
            'correct': correct,
            'total': total,
            'results': results,
        }
        payload.update(extra or {})
        with open(filepath, 'w') as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {filepath}")
        self.last_saved = filepath
        return filepath

    def analyze_errors(self, results):
        """Analyze error patterns"""
        errors = [r for r in results if not r.get('correct', True)]

        if not errors:
            print("\nNo errors to analyze!")
            return

        print(f"\nError Analysis ({len(errors)} errors):")

        confusion = defaultdict(int)
        for error in errors:
            if error.get('gt_letter'):
                key = f"{error['gt_letter']}->{error.get('pred_letter') or '?'}"
                confusion[key] += 1

        print("\nConfusion Matrix (GT->Pred, ? = unparsed):")
        for key, count in sorted(confusion.items(), key=lambda x: x[1], reverse=True):
            print(f"  {key}: {count}")
