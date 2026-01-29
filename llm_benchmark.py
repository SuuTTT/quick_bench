import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def benchmark_llm(model_id="facebook/opt-125m", prompt="The future of AI is", num_tokens=100):
    print(f"Benchmarking LLM on {model_id}...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # Warmup
    _ = model.generate(**inputs, max_new_tokens=10)
    
    start_time = time.time()
    outputs = model.generate(**inputs, max_new_tokens=num_tokens, do_sample=True)
    end_time = time.time()
    
    generated_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
    duration = end_time - start_time
    tps = generated_tokens / duration
    
    print(f"Total time: {duration:.2f}s")
    print(f"Tokens per second (TPS): {tps:.2f}")
    
    return tps

if __name__ == "__main__":
    benchmark_llm()
