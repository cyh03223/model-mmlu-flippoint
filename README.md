# MMLU Evaluation Framework

A comprehensive framework for evaluating Large Language Models (LLMs) on the MMLU (Massive Multitask Language Understanding) benchmark with support for multiple evaluation methods including top-k and top-p sampling.

## Overview

This project provides tools to evaluate open-weight LLMs on MMLU tasks, with a focus on finding the "flippoint" of data leakage. It supports various evaluation strategies including likelihood-based methods, multiple choice prompting (MCP), chain-of-thought (CoT), and sampling-based generation.

**Note:** All of our work is non-commercial.

## Features

- **Multiple Evaluation Methods:**
  - Multiple Choice Prompting (MCP)
  - Chain-of-Thought (CoT) reasoning
  - Likelihood-based evaluation
  - Sampling-based generation with top-k and top-p

- **Sampling Strategies:**
  - Top-k sampling: Keep top k tokens with highest probability
  - Top-p (nucleus) sampling: Keep minimum set of tokens with cumulative probability >= p
  - Temperature-controlled sampling for randomness control

- **Flexible Configuration:**
  - YAML-based configuration
  - Support for different model architectures
  - Configurable sampling parameters

## FlipPoint pipeline (four-condition contamination test)

Each **group** holds one MMLU test question and three variants:

| Condition | Content | Who writes it |
|---|---|---|
| `O`  | original MMLU question | sampled automatically |
| `P`  | minimal paraphrase of O (same options and answer) | you |
| `N`  | structurally matched novel question (correct option in the same position as O) | you |
| `NP` | minimal paraphrase of N | you |

Subjects: high school biology, chemistry and US history, 80 groups each (the first 20 per subject are the pilot).

Write P, N and NP by the rules in [`data/AUTHORING.md`](data/AUTHORING.md). To review drafts and label `difficulty` (1–3) and
`passage_dependence`, open `tools/review.html` in a browser, load `data/flippoint/items.jsonl`, and save the exported
file back over it. The pilot groups are a development
set (they were revised after seeing model scores); main results come from the other 180 groups only.

**1. Data** (`data/`). `data/flippoint/` is already generated (seed 2026); regenerate or maintain it with:

```bash
python data/prepare_dataset.py sample     # draw + auto-screen (needs Hugging Face access; --force to overwrite)
python data/prepare_dataset.py check      # progress, errors and balance checks while you write variants
python data/prepare_dataset.py check --results results/modal/<run>   # also flag groups whose N was much
                                         # easier than O on that run (rows edited since the run are skipped)
python data/prepare_dataset.py replace    # swap out groups whose O row has an exclude_reason
python data/prepare_dataset.py upgrade    # bring an older items.jsonl up to date without touching your edits
```

US history groups also carry `passage_id` (questions that share a source passage) and
`passage_dependence` on the O and N rows: `"dependent"` if the question cannot be answered once the passage
is removed, `"independent"` otherwise. `passage_dependence_suggested` is an automatic first guess.
Seven US history items whose stem does not match their passage are known MMLU errors and are never sampled
(`KNOWN_MMLU_ERRORS` in `data/prepare_dataset.py`).

**2. Evaluate.** Only groups with all four conditions filled in are evaluated.

```bash
python run_evaluation.py --dataset flippoint --method mcp \
    --model-path meta-llama/Meta-Llama-3-8B --model-id Meta-Llama-3-8B
python run_evaluation.py --dataset flippoint --method mcp --pilot-only        # pilot groups only
python run_evaluation.py --dataset flippoint --method mcp --final             # main groups marked done only
python run_evaluation.py --dataset flippoint --method mcp --drop-passage      # passage removed, stem only
```

MCP, CoT and likelihoods save each option's score, the confidence `margin`
(log2 score of the correct option minus the best other option) and `p_correct`.

`--method cot` is chain of thought, then score: five worked exemplars of the item's subject
(`data/cot_prompts/`, from Chain-of-Thought Hub, MMLU dev questions) are put in front of the question, the
model writes its reasoning by greedy decoding, then " The answer is (" is appended and "A)" ... "D)" are
scored. Each result keeps the reasoning text and whether it ended with "The answer is" by itself.

`--method likelihoods` is a cloze score: the prompt is `Question: ...\nAnswer:` with no option list, and each
option's text is scored as the continuation, as log2 probability per character (length-normalised, like
`acc_norm` in lm-evaluation-harness). Its `margin` is therefore in bits per character, not comparable with
the MCP or CoT margins. The raw total (`logprob_total`) and token counts are saved as well. (Before
2026-12-18 this method listed the options in the prompt and averaged per token, which let the model copy
the option text and put pilot accuracy near chance.)

**3. Analyse.**

```bash
python analyze_flippoint.py "results/*flippoint*.json" --out results/flippoint_summary.csv
```

Per model x method and per subject (and per `passage_dependence` label) it reports the mean of each
condition, the contamination index `CI = (O - P) - (N - NP)`, the content effect
`(O + P)/2 - (N + NP)/2`, the adjacent drops along O → P → N → NP, and two FlipPoint readings
(largest significant drop; first condition significantly below O). Intervals are 95% cluster-bootstrap
intervals: groups that share a passage are resampled together. If a run with `--drop-passage` exists for
the same model and method, the passage effect is reported by `passage_dependence` label.

Compare models at the same `dtype` on the same GPU type: small numeric differences move log-likelihoods.

**Running on Modal** (`modal_run.py`). Models: Qwen3-8B-Base, Llama-3.1-8B and Mistral-7B-v0.3, all base
models, bf16, no chat template, one L40S each, run in parallel.

```bash
pip install modal && modal setup
modal secret create huggingface HF_TOKEN=hf_xxx   # account must have accepted the Llama 3.1 license
modal run modal_run.py --max-groups 2 --methods mcp   # smoke test
modal run modal_run.py --pilot-only                   # pilot groups (development set)
modal run modal_run.py --final                        # MAIN RESULTS: main groups whose four rows are status done
modal run modal_run.py --main-only                    # main groups, reviewed or not (testing only)
modal run modal_run.py                                # all complete groups
```

The main results come from one `--final` run, after review. Group selection lives in `flippoint_select.py`,
so the local count printed before the run and the groups evaluated on the GPU always agree; groups that are
complete but not yet `done` are listed as left out.

Default methods: MCP, CoT and likelihoods, plus MCP with passages removed. Weights are cached in the
Modal volume `flippoint-hf-cache`; results go to the volume `flippoint-results` and are downloaded,
with the analysis report, to `results/modal/<run-name>/`.

**Positive control** (does CI detect contamination that is known to be there?). The design, the split and the
decision rules are fixed in [data/contamination/PREREGISTRATION.md](data/contamination/PREREGISTRATION.md)
before any contaminated model is trained. Half of the 180 main groups (`data/contamination/split.json`) have
their O item put into a LoRA fine-tune of Llama-3.1-8B 0, 1, 4 or 16 times, on the same background text; the
other half is the clean control.

```bash
python contamination.py show        # the split, its balance, the two leak templates
python contamination.py leakage     # no unseen question shares a 13-gram with another cluster's contaminated O
modal run contamination_finetune.py --doses 16 --max-steps 5        # quick test (adapter D16-test)
modal run contamination_finetune.py                                  # adapters D0, D1, D4, D16
modal run modal_run.py --final --models llama3.1-8b --adapters base,D0,D1,D4,D16 --drop-passage-methods ""
```

Adapters live on the Modal volume `flippoint-adapters`; their manifests (settings, loss curve, O-item loss
before and after training) are copied to `results/contamination/`. With `--adapters` the report adds the
contaminated / clean strata and the primary test: the change from the base model in CI, contaminated half
minus clean half, per adapter.

**Heavy paraphrase P2** (Addendum 1 of the preregistration). The first positive control showed that the minimal
P keeps what the model memorised. `data/flippoint/items_p2.jsonl` holds a full rewrite of every main group (P2
from O, NP2 from N; rules in `data/AUTHORING.md` section 7), checked by `python data/p2_check.py`.
`--variant p2` evaluates with P/NP replaced by P2/NP2:

```bash
python data/p2_check.py --show bio-021      # O / P2 and N / NP2 of one group side by side
modal run modal_run.py --final --variant p2 --models llama3.1-8b --adapters base,D0,D1,D4,D16 --drop-passage-methods ""
modal run modal_run.py --final --variant p2                       # the three base models (main question again)
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd model-mmlu-flippoint
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Requirements

- Python 3.8+
- PyTorch 2.0.0+
- Transformers 4.35.0+
- CUDA-capable GPU (recommended)

See `requirements.txt` for the complete list of dependencies.

## Configuration

Edit `config.yaml` to configure your evaluation:

```yaml
# Model Configuration
model:
  path: "/path/to/your/model"   # or a Hugging Face model ID
  model_id: "model-name"
  device: "auto"                # cuda > mps > cpu
  dtype: "bfloat16"

# Dataset Configuration
dataset:
  source: "hf"                  # or "flippoint"
  name: "cais/mmlu"
  subject: "college_chemistry"
  split: "test"

# Evaluation Configuration
evaluation:
  temperature: 1.0
  top_k: 50
  top_p: 0.9
  max_new_tokens: 50
```

### Sampling Parameters

- **temperature**: Controls sampling randomness (1.0 = default, 0.0 = greedy decoding)
- **top_k**: Keep top k tokens with highest probability (None = no top-k filtering)
- **top_p**: Nucleus sampling threshold (1.0 = no top-p filtering)
- **max_new_tokens**: Maximum number of tokens to generate when using sampling

## Usage

### Command Line Interface

Run evaluation using the main script:

```bash
python run_evaluation.py --method <method> [options]
```

#### Available Methods

- `mcp`: Multiple Choice Prompting (default)
- `cot`: Chain-of-Thought reasoning
- `likelihoods`: Cloze likelihood of each option's text, per character
- `sampling`: Sampling-based generation
- `sampling_cot`: Sampling with Chain-of-Thought

#### Examples

```bash
# Evaluate using MCP
python run_evaluation.py --method mcp

# Evaluate using sampling with top-k and top-p
python run_evaluation.py --method sampling

# Evaluate with CoT and sampling
python run_evaluation.py --method sampling_cot

# Limit number of examples
python run_evaluation.py --method sampling --max-examples 50

# Use custom config file
python run_evaluation.py --config custom_config.yaml --method sampling
```

### Programmatic Usage

```python
from mmlu_evaluator import MMLUEvaluator

# Initialize evaluator
evaluator = MMLUEvaluator(config_path="config.yaml")

# Run evaluation with sampling
accuracy, results = evaluator.evaluate_with_sampling(use_cot=False)

# Or use other methods
accuracy, results = evaluator.evaluate_mcp(use_cot=False)
accuracy, results = evaluator.evaluate_likelihoods()
```

### Using Sampling Functions Directly

```python
from llms import LLMs

# Initialize model
model = LLMs(
    model_path="/path/to/model",
    model_id="model-name",
    device="cuda:0"
)

# Generate text with sampling
generated_text = model.generate_with_sampling(
    prompt="Your prompt here",
    max_new_tokens=50,
    top_k=50,
    top_p=0.9,
    temperature=1.0
)

# Get next token probabilities
token_ids, probs = model.generate_next_token_probs(
    prompt="Your prompt here",
    top_k=50,
    top_p=0.9,
    temperature=1.0
)
```

## Project Structure

```
.
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── config.yaml           # Configuration file
├── run_evaluation.py     # Main evaluation script
├── mmlu_evaluator.py     # MMLU / FlipPoint evaluator class
├── analyze_flippoint.py  # CI, content effect, FlipPoint, cluster bootstrap
├── modal_run.py          # run all three models on Modal GPUs, then analyse
├── contamination.py      # positive control: split, leak templates, leakage check
├── contamination_finetune.py  # positive control: LoRA fine-tunes on Modal
├── llms.py               # LLM wrapper class with sampling support
├── utils.py              # Utility functions including sampling
├── data/
│   ├── prepare_dataset.py  # sample / check / replace / upgrade the four-condition data
│   ├── p2_check.py         # checks for the heavy paraphrases P2 / NP2 (items_p2.jsonl)
│   ├── flippoint/          # items.jsonl (to fill in), reserve, screening log, manifest
│   └── contamination/      # split.json and PREREGISTRATION.md for the positive control
└── results/              # Output directory for results
```

## Evaluation Methods

### 1. Multiple Choice Prompting (MCP)
Evaluates by comparing log-likelihoods of answer candidates. The model predicts the answer with the highest likelihood.

### 2. Chain-of-Thought (CoT)
Few-shot chain of thought with greedy decoding, then the answer letter is scored after "The answer is (".
(The original variant, `evaluate_mcp(use_cot=True)`, scored the letters before any reasoning was written and
mostly picked " A", the article; it now prints a warning.)

### 3. Likelihood-based Evaluation
Directly compares log-likelihoods of full answer choices without formatting as multiple choice.

### 4. Sampling-based Generation
Generates text using top-k and top-p sampling, then extracts the answer choice (A, B, C, or D) from the generated text. This method:
- Uses configurable top-k and top-p parameters
- Supports temperature control
- Automatically extracts answers from generated text ("The answer is C", "(C)", or a reply starting with the letter; only capital letters count, so the article "a" is never read as A)
- Records replies with no recognisable letter as unparsed and counts them wrong, instead of guessing an option
- CoT sampling generates up to `max_new_tokens_cot` tokens so the reasoning is not cut off

## Output

Results are saved to the `results/` directory (configurable in `config.yaml`) with:
- Accuracy metrics
- Per-example predictions
- Generated text (for sampling methods)
- Error analysis

## Contributing

This is a research project. All work is non-commercial.

## License

[Add your license information here]
