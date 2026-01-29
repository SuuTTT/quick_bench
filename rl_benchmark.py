import time
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

def benchmark_rl(env_id="CartPole-v1", total_timesteps=50000, n_envs=8):
    results = {}
    for device in ["cpu", "cuda"]:
        print(f"Benchmarking RL on {env_id} with {n_envs} environments on {device}...")
        try:
            envs = make_vec_env(env_id, n_envs=n_envs)
            model = PPO("MlpPolicy", envs, verbose=0, device=device)
            
            # Warmup
            model.learn(total_timesteps=1000)
            
            start_time = time.time()
            model.learn(total_timesteps=total_timesteps)
            end_time = time.time()
            
            duration = end_time - start_time
            sps = total_timesteps / duration
            
            print(f"{device} Total time: {duration:.2f}s")
            print(f"{device} Steps per second (SPS): {sps:.2f}")
            results[device] = sps
        except Exception as e:
            print(f"Error on {device}: {e}")
    
    return results

if __name__ == "__main__":
    benchmark_rl()
