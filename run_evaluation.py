#!/usr/bin/env python3
"""
Main script to run MMLU college chemistry evaluation
"""

import argparse
from mmlu_evaluator import MMLUEvaluator

def main():
    parser = argparse.ArgumentParser(description="Evaluate LLM on MMLU College Chemistry")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--method", type=str, default="mcp", choices=["mcp", "cot", "likelihoods", "sampling", "sampling_cot"], 
                       help="Evaluation method")
    parser.add_argument("--max-examples", type=int, default=None, help="Max examples to evaluate")
    parser.add_argument("--save-results", action="store_true", default=True, help="Save results to file")
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = MMLUEvaluator(config_path=args.config)
    
    # Update config if needed
    if args.max_examples:
        evaluator.config['evaluation']['max_examples'] = args.max_examples
    evaluator.config['output']['save_predictions'] = args.save_results
    
    # Run evaluation
    if args.method == "mcp":
        accuracy, results = evaluator.evaluate_mcp(use_cot=False)
    elif args.method == "cot":
        accuracy, results = evaluator.evaluate_mcp(use_cot=True)
    elif args.method == "likelihoods":
        accuracy, results = evaluator.evaluate_likelihoods()
    elif args.method == "sampling":
        accuracy, results = evaluator.evaluate_with_sampling(use_cot=False)
    elif args.method == "sampling_cot":
        accuracy, results = evaluator.evaluate_with_sampling(use_cot=True)
    
    # Analyze errors
    evaluator.analyze_errors(results)
    
    return accuracy

if __name__ == "__main__":
    accuracy = main()
    print(f"\nFinal accuracy: {accuracy:.4f}")
