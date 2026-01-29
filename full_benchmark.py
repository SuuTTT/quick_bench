import time
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import os

def cpu_benchmark(size=4000):
    print(f"Running CPU Matrix Multiplication (size {size}x{size})...")
    A = np.random.rand(size, size).astype(np.float32)
    B = np.random.rand(size, size).astype(np.float32)
    start = time.time()
    C = np.dot(A, B)
    end = time.time()
    duration = end - start
    flops = 2 * (size ** 3)
    gflops = (flops / duration) / 1e9
    print(f"CPU GFLOPS: {gflops:.2f} (Time: {duration:.2f}s)")
    return gflops

def gpu_benchmark(size=10000):
    if not torch.cuda.is_available():
        print("GPU not available for matrix multiplication.")
        return 0
    print(f"Running GPU Matrix Multiplication (size {size}x{size})...")
    A = torch.randn(size, size, device="cuda", dtype=torch.float32)
    B = torch.randn(size, size, device="cuda", dtype=torch.float32)
    
    # Warmup
    _ = torch.matmul(A, B)
    torch.cuda.synchronize()
    
    start = time.time()
    for _ in range(10):
        _ = torch.matmul(A, B)
    torch.cuda.synchronize()
    end = time.time()
    
    duration = (end - start) / 10
    flops = 2 * (size ** 3)
    tflops = (flops / duration) / 1e12
    print(f"GPU TFLOPS: {tflops:.2f} (Time per matmul: {duration:.4f}s)")
    return tflops

def rl_benchmark(total_timesteps=20000):
    results = {}
    for device in ["cpu", "cuda"]:
        if device == "cuda" and not torch.cuda.is_available():
            continue
        print(f"Running RL PPO benchmark on {device}...")
        try:
            envs = make_vec_env("CartPole-v1", n_envs=8)
            model = PPO("MlpPolicy", envs, verbose=0, device=device)
            start = time.time()
            model.learn(total_timesteps=total_timesteps)
            end = time.time()
            sps = total_timesteps / (end - start)
            print(f"RL SPS ({device}): {sps:.2f}")
            results[device] = sps
        except Exception as e:
            print(f"RL Error on {device}: {e}")
    return results

def llm_benchmark(model_id="facebook/opt-125m"):
    if not torch.cuda.is_available():
        print("GPU not available for LLM benchmark.")
        return 0
    print(f"Running LLM benchmark ({model_id})...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id).to("cuda")
        inputs = tokenizer("Benchmarking the compute power of this instance.", return_tensors="pt").to("cuda")
        
        # Warmup
        _ = model.generate(**inputs, max_new_tokens=10)
        
        start = time.time()
        outputs = model.generate(**inputs, max_new_tokens=100, do_sample=True)
        end = time.time()
        
        tps = 100 / (end - start)
        print(f"LLM TPS: {tps:.2f}")
        return tps
    except Exception as e:
        print(f"LLM Error: {e}")
        return 0

if __name__ == "__main__":
    cpu_res = cpu_benchmark()
    gpu_res = gpu_benchmark()
    rl_res = rl_benchmark()
    llm_res = llm_benchmark()
    
    print("\n--- FINAL RESULTS ---")
    print(f"CPU GFLOPS: {cpu_res:.2f}")
    print(f"GPU TFLOPS: {gpu_res:.2f}")
    for dev, sps in rl_res.items():
        print(f"RL SPS ({dev}): {sps:.2f}")
    print(f"LLM TPS: {llm_res:.2f}")
