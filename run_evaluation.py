#!/usr/bin/env python3
"""
Run one evaluation: one model x one method x one dataset.

Examples
  # original behaviour: an MMLU subject from Hugging Face (config.yaml)
  python run_evaluation.py --method mcp

  # FlipPoint four-condition data, pilot groups only
  python run_evaluation.py --dataset flippoint --pilot-only --method mcp \
      --model-path meta-llama/Meta-Llama-3-8B --model-id Meta-Llama-3-8B

  # same, with the history passages removed (stem only)
  python run_evaluation.py --dataset flippoint --method mcp --drop-passage
"""

import argparse
from mmlu_evaluator import MMLUEvaluator


def main():
    parser = argparse.ArgumentParser(description="Evaluate an LLM on MMLU or the FlipPoint dataset")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--method", type=str, default="mcp",
                        choices=["mcp", "cot", "likelihoods", "sampling", "sampling_cot"],
                        help="Evaluation method")
    parser.add_argument("--dataset", choices=["hf", "flippoint"], default=None,
                        help="hf = an MMLU subject from Hugging Face; flippoint = data/flippoint/items.jsonl")
    parser.add_argument("--flippoint-path", default=None, help="Path to the FlipPoint items.jsonl")
    parser.add_argument("--subjects", nargs="+", default=None, help="FlipPoint subjects to include")
    parser.add_argument("--pilot-only", action="store_true", default=None, help="FlipPoint pilot groups only")
    parser.add_argument("--main-only", action="store_true", default=None, help="FlipPoint main (non-pilot) groups only")
    parser.add_argument("--done-only", action="store_true", default=None,
                        help="FlipPoint groups whose four rows all have status done")
    parser.add_argument("--final", action="store_true",
                        help="Main results: --main-only plus --done-only")
    parser.add_argument("--drop-passage", action="store_true", default=None,
                        help="Remove the passage from passage-based questions (stem only)")
    parser.add_argument("--model-path", default=None, help="Local path or Hugging Face ID of the model")
    parser.add_argument("--model-id", default=None, help="Name used in result file names")
    parser.add_argument("--device", default=None, help="cuda:0, mps, cpu or auto")
    parser.add_argument("--max-examples", type=int, default=None,
                        help="Max examples (for FlipPoint: max groups, so the four conditions stay together)")
    parser.add_argument("--no-save", action="store_true", help="Do not write a results file")

    args = parser.parse_args()

    overrides = {
        "dataset.source": args.dataset,
        "dataset.flippoint_path": args.flippoint_path,
        "dataset.subjects": args.subjects,
        "dataset.pilot_only": args.pilot_only,
        "dataset.main_only": True if args.final else args.main_only,
        "dataset.require_done": True if args.final else args.done_only,
        "dataset.drop_passage": args.drop_passage,
        "model.path": args.model_path,
        "model.model_id": args.model_id,
        "model.device": args.device,
        "evaluation.max_examples": args.max_examples,
        "output.save_predictions": False if args.no_save else None,
    }
    evaluator = MMLUEvaluator(config_path=args.config, overrides=overrides)

    if args.method == "mcp":
        accuracy, results = evaluator.evaluate_mcp(use_cot=False)
    elif args.method == "cot":
        accuracy, results = evaluator.evaluate_cot()
    elif args.method == "likelihoods":
        accuracy, results = evaluator.evaluate_likelihoods()
    elif args.method == "sampling":
        accuracy, results = evaluator.evaluate_with_sampling(use_cot=False)
    elif args.method == "sampling_cot":
        accuracy, results = evaluator.evaluate_with_sampling(use_cot=True)

    evaluator.analyze_errors(results)
    return accuracy


if __name__ == "__main__":
    accuracy = main()
    print(f"\nFinal accuracy: {accuracy:.4f}")
