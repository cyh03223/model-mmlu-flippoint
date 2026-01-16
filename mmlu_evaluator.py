import torch
import yaml
import json
import os
from tqdm import tqdm
from datetime import datetime
from collections import defaultdict

class MMLUEvaluator:
    def __init__(self, config_path="config.yaml"):
        """Initialize the MMLU evaluator"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Import LLMs class from your provided file
        from llms import LLMs
        
        # Initialize model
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
            dtype=dtype
        )
        
        # Initialize dataset loader
        from datasets import load_dataset
        self.dataset_name = self.config['dataset']['name']
        self.subject = self.config['dataset']['subject']
        self.split = self.config['dataset']['split']
        
        print(f"Loading {self.subject} dataset...")
        self.dataset = load_dataset(
            self.dataset_name,
            self.subject,
            split=self.split
        )
        
        # Limit examples if specified
        self.max_examples = self.config['evaluation']['max_examples']
        if self.max_examples:
            self.dataset = self.dataset.select(range(min(self.max_examples, len(self.dataset))))
        
        print(f"✓ Loaded {len(self.dataset)} examples")
        
        # Create results directory
        self.results_dir = self.config['output']['results_dir']
        os.makedirs(self.results_dir, exist_ok=True)
        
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
        
        formatted = f"You are an expert in college chemistry. Please solve the following multiple choice question step by step, then provide your final answer.\n\n"
        formatted += f"Question: {question}\n\n"
        formatted += "Choices:\n"
        for i, choice in enumerate(choices):
            formatted += f"{chr(65 + i)}. {choice}\n"
        formatted += "\nLet's think step by step:\n"
        
        return formatted
    
    def evaluate_mcp(self, use_cot=False):
        """Evaluate using multiple choice prompting (MCP)"""
        print(f"\n{'='*60}")
        print(f"Evaluating {self.subject} using {'CoT ' if use_cot else ''}MCP")
        print(f"{'='*60}")
        
        correct = 0
        total = len(self.dataset)
        results = []
        
        for idx, example in enumerate(tqdm(self.dataset, desc="Evaluating")):
            # Format the prompt
            if use_cot:
                prompt = self.format_question_with_cot(example)
            else:
                prompt = self.format_question(example)
            
            # Answer candidates are just the letters
            answer_candidates = ["A", "B", "C", "D"]
            return_candidates = [0, 1, 2, 3]  # Indices for mapping back
            
            # Get prediction
            try:
                pred_idx = self.model.pred_MCP(
                    prompt=prompt,
                    answer_candidates=answer_candidates,
                    return_candidates=return_candidates,
                    system_prompt=self.config['evaluation']['system_prompt']
                )
                
                # Ground truth
                gt_idx = example['answer']
                
                # Check if correct
                is_correct = (pred_idx == gt_idx)
                if is_correct:
                    correct += 1
                
                # Store result
                result = {
                    'id': idx,
                    'question': example['question'],
                    'choices': example['choices'],
                    'prediction': pred_idx,
                    'ground_truth': gt_idx,
                    'correct': is_correct,
                    'pred_letter': chr(65 + pred_idx),
                    'gt_letter': chr(65 + gt_idx)
                }
                results.append(result)
                
                # Print if verbose
                if self.config['output']['verbose'] and idx < 5:  # Show first 5
                    print(f"\nExample {idx}:")
                    print(f"Q: {example['question'][:100]}...")
                    print(f"Pred: {chr(65 + pred_idx)} | GT: {chr(65 + gt_idx)} | {'✓' if is_correct else '✗'}")
                    
            except Exception as e:
                print(f"\nError on example {idx}: {e}")
                results.append({
                    'id': idx,
                    'error': str(e),
                    'correct': False
                })
        
        # Calculate metrics
        accuracy = correct / total if total > 0 else 0
        
        print(f"\n{'='*60}")
        print(f"Results for {self.subject}:")
        print(f"  Total examples: {total}")
        print(f"  Correct: {correct}")
        print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"{'='*60}")
        
        # Save results
        if self.config['output']['save_predictions']:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.subject}_{'cot_' if use_cot else ''}mcp_{timestamp}.json"
            filepath = os.path.join(self.results_dir, filename)
            
            with open(filepath, 'w') as f:
                json.dump({
                    'config': self.config,
                    'accuracy': accuracy,
                    'correct': correct,
                    'total': total,
                    'results': results
                }, f, indent=2)
            
            print(f"\nResults saved to: {filepath}")
        
        return accuracy, results
    
    def evaluate_likelihoods(self):
        """Evaluate using raw likelihoods comparison"""
        print(f"\n{'='*60}")
        print(f"Evaluating {self.subject} using raw likelihoods")
        print(f"{'='*60}")
        
        correct = 0
        total = len(self.dataset)
        results = []
        
        for idx, example in enumerate(tqdm(self.dataset, desc="Evaluating")):
            # Format the prompt without the answer
            prompt = self.format_question(example).replace("\nAnswer:", "")
            
            # Get likelihoods for each choice text
            choices = example['choices']
            likelihoods = self.model.pred_likelihoods(
                prompt=prompt,
                answer_candidates=choices,
                system_prompt=self.config['evaluation']['system_prompt']
            )
            
            # Find max likelihood
            pred_idx = likelihoods.index(max(likelihoods))
            gt_idx = example['answer']
            
            # Check if correct
            is_correct = (pred_idx == gt_idx)
            if is_correct:
                correct += 1
            
            # Store result
            result = {
                'id': idx,
                'question': example['question'],
                'choices': example['choices'],
                'likelihoods': likelihoods,
                'prediction': pred_idx,
                'ground_truth': gt_idx,
                'correct': is_correct,
                'pred_letter': chr(65 + pred_idx),
                'gt_letter': chr(65 + gt_idx)
            }
            results.append(result)
        
        # Calculate metrics
        accuracy = correct / total if total > 0 else 0
        
        print(f"\n{'='*60}")
        print(f"Results (Likelihoods):")
        print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"{'='*60}")
        
        return accuracy, results
    
    def evaluate_with_sampling(self, use_cot=False):
        """
        Evaluate using top-k and top-p sampling
        Model generates answer text, then extracts answer choice (A, B, C, D) from generated text
        """
        print(f"\n{'='*60}")
        print(f"Evaluating {self.subject} using sampling {'(CoT) ' if use_cot else ''}")
        print(f"{'='*60}")
        
        # Get sampling parameters
        top_k = self.config['evaluation'].get('top_k', None)
        top_p = self.config['evaluation'].get('top_p', 1.0)
        temperature = self.config['evaluation'].get('temperature', 1.0)
        max_new_tokens = self.config['evaluation'].get('max_new_tokens', 50)
        
        print(f"Sampling parameters: top_k={top_k}, top_p={top_p}, temperature={temperature}")
        
        correct = 0
        total = len(self.dataset)
        results = []
        
        for idx, example in enumerate(tqdm(self.dataset, desc="Evaluating")):
            # Format prompt
            if use_cot:
                prompt = self.format_question_with_cot(example)
            else:
                prompt = self.format_question(example)
            
            try:
                # Generate text using sampling
                generated_text = self.model.generate_with_sampling(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    system_prompt=self.config['evaluation']['system_prompt'],
                    stop_tokens=["\n\n", "\nAnswer:", "\n\nAnswer:"]
                )
                
                # Extract answer from generated text (look for A, B, C, D)
                pred_letter = None
                pred_idx = None
                
                # Try to extract answer letter from generated text
                import re
                # Find first occurrence of A, B, C, or D (possibly with parentheses or dots)
                match = re.search(r'\b([ABCD])\b', generated_text.upper())
                if match:
                    pred_letter = match.group(1)
                    pred_idx = ord(pred_letter) - ord('A')
                else:
                    # If not found, try to find pattern like "answer: A"
                    match = re.search(r'(?:answer|choice|option)[:\s]+([ABCD])', generated_text.upper())
                    if match:
                        pred_letter = match.group(1)
                        pred_idx = ord(pred_letter) - ord('A')
                    else:
                        # If still not found, use probability distribution of first token
                        token_ids, probs = self.model.generate_next_token_probs(
                            prompt=prompt,
                            top_k=top_k,
                            top_p=top_p,
                            temperature=temperature,
                            system_prompt=self.config['evaluation']['system_prompt']
                        )
                        # Find tokens corresponding to A, B, C, D
                        choices = ['A', 'B', 'C', 'D']
                        choice_probs = {}
                        for choice in choices:
                            choice_tokens = self.model.tokenizer.encode(choice, add_special_tokens=False)
                            if choice_tokens and choice_tokens[0] in token_ids:
                                token_idx = token_ids.index(choice_tokens[0])
                                choice_probs[choice] = probs[token_idx]
                        
                        if choice_probs:
                            pred_letter = max(choice_probs, key=choice_probs.get)
                            pred_idx = ord(pred_letter) - ord('A')
                        else:
                            # If still not found, default to first option
                            pred_idx = 0
                            pred_letter = 'A'
                
                # Ensure pred_idx is within valid range
                if pred_idx is None or pred_idx < 0 or pred_idx >= len(example['choices']):
                    pred_idx = 0
                    pred_letter = 'A'
                
                # Ground truth
                gt_idx = example['answer']
                gt_letter = chr(65 + gt_idx)
                
                # Check if correct
                is_correct = (pred_idx == gt_idx)
                if is_correct:
                    correct += 1
                
                # Store result
                result = {
                    'id': idx,
                    'question': example['question'],
                    'choices': example['choices'],
                    'generated_text': generated_text,
                    'prediction': pred_idx,
                    'ground_truth': gt_idx,
                    'correct': is_correct,
                    'pred_letter': pred_letter,
                    'gt_letter': gt_letter
                }
                results.append(result)
                
                # Print detailed information (if verbose)
                if self.config['output']['verbose'] and idx < 5:
                    print(f"\nExample {idx}:")
                    print(f"Q: {example['question'][:100]}...")
                    print(f"Generated: {generated_text[:200]}...")
                    print(f"Pred: {pred_letter} | GT: {gt_letter} | {'✓' if is_correct else '✗'}")
                    
            except Exception as e:
                print(f"\nError on example {idx}: {e}")
                import traceback
                traceback.print_exc()
                results.append({
                    'id': idx,
                    'error': str(e),
                    'correct': False
                })
        
        # 计算指标
        accuracy = correct / total if total > 0 else 0
        
        print(f"\n{'='*60}")
        print(f"Results for {self.subject} (Sampling):")
        print(f"  Total examples: {total}")
        print(f"  Correct: {correct}")
        print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"{'='*60}")
        
        # 保存结果
        if self.config['output']['save_predictions']:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.subject}_{'cot_' if use_cot else ''}sampling_{timestamp}.json"
            filepath = os.path.join(self.results_dir, filename)
            
            with open(filepath, 'w') as f:
                json.dump({
                    'config': self.config,
                    'accuracy': accuracy,
                    'correct': correct,
                    'total': total,
                    'sampling_params': {
                        'top_k': top_k,
                        'top_p': top_p,
                        'temperature': temperature
                    },
                    'results': results
                }, f, indent=2)
            
            print(f"\nResults saved to: {filepath}")
        
        return accuracy, results
    
    def analyze_errors(self, results):
        """Analyze error patterns"""
        errors = [r for r in results if not r.get('correct', True)]
        
        if not errors:
            print("\nNo errors to analyze!")
            return
        
        print(f"\nError Analysis ({len(errors)} errors):")
        
        # Group by predicted vs ground truth
        confusion = defaultdict(int)
        for error in errors:
            if 'pred_letter' in error and 'gt_letter' in error:
                key = f"{error['gt_letter']}->{error['pred_letter']}"
                confusion[key] += 1
        
        print("\nConfusion Matrix (GT->Pred):")
        for key, count in sorted(confusion.items(), key=lambda x: x[1], reverse=True):
            print(f"  {key}: {count}")
