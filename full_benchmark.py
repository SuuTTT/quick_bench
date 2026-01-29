import time
import torch
import numpy as np
import os
import threading
import psutil
import datetime
import subprocess
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

class SystemMonitor(threading.Thread):
    def __init__(self, log_file, main_pid, interval=0.5):
        super().__init__()
        self.log_file = log_file
        self.main_pid = main_pid
        self.interval = interval
        self.stopped = threading.Event()

    def run(self):
        proc = psutil.Process(self.main_pid)
        with open(self.log_file, "w") as f:
            f.write("timestamp,pid,cpu_usage_pct,mem_used_gb,gpu_usage_pct,gpu_mem_used_mb\n")
            # Initialize cpu_percent
            psutil.cpu_percent(interval=None)
            while not self.stopped.is_set():
                try:
                    cpu = psutil.cpu_percent(interval=None)
                    mem = psutil.virtual_memory().used / (1024**3)
                    
                    gpu_usage = "0"
                    gpu_mem = "0"
                    try:
                        gpu_out = subprocess.check_output(
                            "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits", 
                            shell=True
                        ).decode().strip().split(",")
                        gpu_usage = gpu_out[0].strip()
                        gpu_mem = gpu_out[1].strip()
                    except:
                        pass

                    f.write(f"{datetime.datetime.now().isoformat()},{self.main_pid},{cpu},{mem:.2f},{gpu_usage},{gpu_mem}\n")
                    f.flush()
                except Exception as e:
                    f.write(f"Error: {e}\n")
                
                time.sleep(self.interval)

    def stop(self):
        self.stopped.set()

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

def rl_benchmark(total_timesteps=10000):
    results = {}
    for device in ["cpu", "cuda"]:
        if device == "cuda" and not torch.cuda.is_available():
            continue
        print(f"Running RL PPO benchmark on {device}...")
        try:
            envs = make_vec_env("CartPole-v1", n_envs=2)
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
    import datetime
    import subprocess
    import sys

    # Get CPU name
    try:
        cpu_info = subprocess.check_output("lscpu | grep 'Model name:'", shell=True).decode().split(":")[1].strip()
    except:
        cpu_info = "UnknownCPU"
    
    # Get GPU name
    try:
        gpu_info = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True).decode().strip()
    except:
        gpu_info = "NoGPU"

    # Create filename
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_cpu = cpu_info.replace(" ", "_").replace("(", "").replace(")", "").replace("@", "")
    safe_gpu = gpu_info.replace(" ", "_")
    report_filename = f"report/{safe_cpu}_{safe_gpu}_{timestamp}.txt"
    usage_filename = f"report/usage_{safe_cpu}_{safe_gpu}_{timestamp}.csv"

    os.makedirs("report", exist_ok=True)

    # Start system monitor
    monitor = SystemMonitor(usage_filename, os.getpid())
    monitor.start()

    # Output capture
    class Logger(object):
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.log = open(filename, "a")

        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)

        def flush(self):
            pass

    sys.stdout = Logger(report_filename)

    try:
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
        print(f"\nReport saved to: {report_filename}")
        print(f"Usage log saved to: {usage_filename}")
    finally:
        monitor.stop()
        monitor.join()
