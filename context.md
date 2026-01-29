# Quick Benchmarks: RL & LLM

## Overview
This repository contains a suite of lightweight benchmark scripts designed to evaluate the compute capabilities of an instance for machine learning workloads, specifically Reinforcement Learning (RL) and Large Language Models (LLM).

## Design Documentation
The project aims to provide a baseline for both raw hardware throughput and framework-level efficiency.

### Components
1.  **Raw Compute (`full_benchmark.py`)**: Measures floating-point operations per second (FLOPS) for both CPU and GPU using matrix multiplication.
2.  **Reinforcement Learning (`rl_benchmark.py`)**: Measures "Steps Per Second" (SPS) using the Proximal Policy Optimization (PPO) algorithm from **Stable Baselines3** on the `CartPole-v1` environment.
3.  **Large Language Models (`llm_benchmark.py`)**: Measures "Tokens Per Second" (TPS) during inference using a small transformer model (**OPT-125m**) via the Hugging Face `transformers` library.

## Launch Documentation

### Installation
Install the necessary dependencies using pip:
```bash
pip install torch transformers stable-baselines3 gymnasium shimmy numpy
```

### Execution
You can run the comprehensive benchmark suite using:
```bash
python full_benchmark.py
```

Outputs will be displayed in the terminal, including GFLOPS for CPU, TFLOPS for GPU, and throughput metrics for RL and LLM.

## Hardware Specifications (Current Instance)
These benchmarks were developed and tested on an instance with the following hardware:
- **CPU**: Dual Intel Xeon E5-2687W v4 (48 logical cores)
- **GPU**: NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)
- **Memory**: 251 GB RAM

## Benchmarking Best Practices
- **Warmup**: Always include a "warmup" phase (as implemented in the scripts) to ensure GPU kernels are compiled and the hardware is at peak clock speeds.
- **Precision**: For LLM benchmarks, using `float16` or `bfloat16` is recommended to mirror production inference scenarios.
- **Concurrent Environments**: In RL, scaling the number of parallel environments (`n_envs`) is critical to saturating the hardware.
- **Monitoring**: Use `nvidia-smi` and `htop` alongside these scripts to identify whether the CPU or GPU is the bottleneck.
