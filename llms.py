import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import log_likelihood, sample_with_top_k_top_p, apply_top_k_top_p


def resolve_device(device):
    """'auto' picks cuda, then Apple-silicon mps, then cpu."""
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class LLMs:
    def __init__(self, model_path, model_id, device, dtype=None, use_chat_template=None):
        """
        use_chat_template: None = use it if the tokenizer has one; False = always send the raw prompt
        (use this for base models, some of which ship a chat template they were never trained on);
        True = always use it.
        """
        device = resolve_device(device)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype or torch.bfloat16).to(device)
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model_id = model_id
        self.device = device
        has_template = getattr(self.tokenizer, "chat_template", None) is not None
        self.is_chatmodel = has_template if use_chat_template is None else (bool(use_chat_template) and has_template)

    def format_prompt(self, prompt, system_prompt="You are a helpful assistant."):
        if self.is_chatmodel:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
            # open the assistant turn, so the answer is scored where the model would start replying
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            return prompt
        
    def calculate_loglikelihood(self, context, ans):
        return log_likelihood(self.model, self.tokenizer, context, ans, self.device)

    def scores_MCP(self, prompt, answer_candidates, system_prompt="You are a helpful assistant."):
        """Mean log2-probability of each answer candidate (e.g. the letters A-D) after the prompt."""
        context = self.format_prompt(prompt, system_prompt)
        return [self.calculate_loglikelihood(context, ans) for ans in answer_candidates]

    def pred_MCP(self, prompt, answer_candidates, return_candidates, system_prompt="You are a helpful assistant."):
        pred = self.scores_MCP(prompt, answer_candidates, system_prompt)
        return return_candidates[pred.index(max(pred))]
    
    def pred_likelihoods(self, prompt, answer_candidates, system_prompt="You are a helpful assistant."):
        context = self.format_prompt(prompt, system_prompt)
        return [self.calculate_loglikelihood(context, ans) for ans in answer_candidates]
    
    def generate_with_sampling(
        self, 
        prompt, 
        max_new_tokens=50, 
        top_k=None, 
        top_p=None, 
        temperature=1.0,
        system_prompt="You are a helpful assistant.",
        stop_tokens=None
    ):
        """
        Generate text using top-k and top-p sampling
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum number of tokens to generate
            top_k: Keep top k tokens with highest probability
            top_p: Nucleus sampling threshold
            temperature: Temperature parameter to control sampling randomness
            system_prompt: System prompt
            stop_tokens: List of stop tokens (e.g., ["\n", "."])
        
        Returns:
            Generated text string
        """
        context = self.format_prompt(prompt, system_prompt)
        input_ids = self.tokenizer.encode(context, return_tensors="pt").to(self.device)
        
        generated_tokens = []
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Get model output
                outputs = self.model(input_ids)
                logits = outputs.logits[0, -1, :]  # Get logits for the last position
                
                # Sample using top-k and top-p
                next_token_id = sample_with_top_k_top_p(
                    logits, 
                    top_k=top_k, 
                    top_p=top_p, 
                    temperature=temperature
                )
                
                generated_tokens.append(next_token_id)
                
                # Check stop condition
                if stop_tokens:
                    current_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=False)
                    if any(stop_token in current_text for stop_token in stop_tokens):
                        break
                
                # Add new token to input
                next_token_tensor = torch.tensor([[next_token_id]]).to(self.device)
                input_ids = torch.cat([input_ids, next_token_tensor], dim=1)
        
        # Decode generated text
        generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return generated_text.strip()
    
    def generate_next_token_probs(
        self,
        prompt,
        top_k=None,
        top_p=None,
        temperature=1.0,
        system_prompt="You are a helpful assistant."
    ):
        """
        Get probability distribution for next token (after applying top-k and top-p)
        
        Args:
            prompt: Input prompt
            top_k: Keep top k tokens with highest probability
            top_p: Nucleus sampling threshold
            temperature: Temperature parameter
            system_prompt: System prompt
        
        Returns:
            (token_ids, probs): List of token ids and corresponding probabilities
        """
        import torch.nn.functional as F
        
        context = self.format_prompt(prompt, system_prompt)
        input_ids = self.tokenizer.encode(context, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits[0, -1, :]  # Get logits for the last position
            
            # Apply temperature
            if temperature != 1.0:
                logits = logits / temperature
            
            # Apply top-k and top-p
            filtered_logits = apply_top_k_top_p(logits.clone(), top_k=top_k, top_p=top_p)
            
            # Calculate probabilities
            probs = F.softmax(filtered_logits, dim=-1)
            
            # Get tokens with non-zero probability and their probabilities
            nonzero_mask = probs > 0
            nonzero_probs = probs[nonzero_mask]
            nonzero_token_ids = torch.arange(len(probs))[nonzero_mask]
            
            # Sort by probability
            sorted_indices = torch.argsort(nonzero_probs, descending=True)
            sorted_token_ids = nonzero_token_ids[sorted_indices].cpu().tolist()
            sorted_probs = nonzero_probs[sorted_indices].cpu().tolist()
            
            return sorted_token_ids, sorted_probs
