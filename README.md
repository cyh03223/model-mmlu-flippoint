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
  path: "/path/to/your/model"
  model_id: "model-name"
  device: "cuda:0"
  dtype: "bfloat16"

# Dataset Configuration
dataset:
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
- `likelihoods`: Likelihood-based evaluation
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
├── mmlu_evaluator.py     # MMLU evaluator class
├── llms.py               # LLM wrapper class with sampling support
├── utils.py              # Utility functions including sampling
└── results/              # Output directory for results
```

## Evaluation Methods

### 1. Multiple Choice Prompting (MCP)
Evaluates by comparing log-likelihoods of answer candidates. The model predicts the answer with the highest likelihood.

### 2. Chain-of-Thought (CoT)
Similar to MCP but with step-by-step reasoning prompts to encourage the model to think through the problem.

### 3. Likelihood-based Evaluation
Directly compares log-likelihoods of full answer choices without formatting as multiple choice.

### 4. Sampling-based Generation
Generates text using top-k and top-p sampling, then extracts the answer choice (A, B, C, or D) from the generated text. This method:
- Uses configurable top-k and top-p parameters
- Supports temperature control
- Automatically extracts answers from generated text
- Falls back to probability-based selection if direct extraction fails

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
