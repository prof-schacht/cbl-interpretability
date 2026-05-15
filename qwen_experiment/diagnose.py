"""Diagnostic: Can we load Qwen2.5-3B on CPU?"""
import os
os.environ['HF_HUB_CACHE'] = '/home/sschacht/qwen_experiment/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/sschacht/qwen_experiment/hf_cache'

import torch
print(f"torch: {torch.__version__}, CUDA: {torch.cuda.is_available()}")

print("Loading model on CPU...")
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", trust_remote_code=True)
print("Tokenizer OK")

# Load on CPU first to verify it works
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    torch_dtype=torch.float32,
    trust_remote_code=True,
    low_cpu_mem_usage=True
)
print(f"Model loaded on CPU! Hidden dim: {model.config.hidden_size}")
print("DONE - model works!")