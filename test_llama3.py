#!/usr/bin/env python3
"""
Quick test to verify Llama-3-8B is working correctly
"""

from llms import LLMs
import torch

def test_llama3():
    # Update with your model path
    MODEL_PATH = "/model-weights/Meta-Llama-3-8B"
    
    print("Testing Llama-3-8B loading...")
    
    # Initialize model
    llm = LLMs(
        model_path=MODEL_PATH,
        model_id="Meta-Llama-3-8B",
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        dtype=torch.bfloat16
    )
    
    print(f" Model loaded successfully")
    print(f" Model ID: {llm.model_id}")
    print(f" Device: {llm.device}")
    print(f" Is chat model: {llm.is_chatmodel}")
    
    # Test a simple prompt
    test_prompt = "What is the atomic number of carbon?"
    answer_candidates = ["A. 4", "B. 6", "C. 12", "D. 14"]
    
    print(f"\nTesting prompt formatting...")
    formatted = llm.format_prompt(test_prompt, system_prompt="You are a helpful chemistry assistant.")
    print(f"Formatted prompt (first 200 chars):\n{formatted[:200]}...\n")
    
    # Test MCP
    print("Testing Multiple Choice Prompting...")
    pred = llm.pred_MCP(
        prompt=test_prompt,
        answer_candidates=answer_candidates,
        return_candidates=["A", "B", "C", "D"],
        system_prompt="You are a helpful chemistry assistant."
    )
    
    print(f"Prediction: {pred} (should be B for carbon)")
    
    # Test likelihoods
    print("\nTesting likelihoods...")
    likelihoods = llm.pred_likelihoods(
        prompt=test_prompt,
        answer_candidates=answer_candidates,
        system_prompt="You are a helpful chemistry assistant."
    )
    
    print(f"Likelihoods: {likelihoods}")
    print(f"Max likelihood index: {likelihoods.index(max(likelihoods))}")
    
    return llm

if __name__ == "__main__":
    test_llama3()
