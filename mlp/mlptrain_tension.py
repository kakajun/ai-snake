"""
单模型动态紧张度训练脚本
"""
from mlpsnake_env import SnakeEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import os
import multiprocessing
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob

# 配置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 修复OpenMP错误
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# 禁用GPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""


class EarlyStoppingCallback(BaseCallback):
    """简化版早停回调"""

    def __init__(self, check_freq_steps: int, total_timesteps: int, min_delta: float = 1.0, patience: int = 15, verbose: int = 1):
        super().__init__(verbose)
        self.check_freq_steps = check_freq_steps
        self.total_timesteps = total_timesteps
        self.min_delta = min_delta
        self.patience = patience
        self.wait_count = 0
        self.last_mean_reward = -np.inf
        self.next_check = check_freq_steps
        self.start_time = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_check:
            self.next_check += self.check_freq_steps

            elapsed_time = time.time() - self.start_time
            if elapsed_time > 0:
                fps = self.num_timesteps / elapsed_time
                remaining_steps = self.total_timesteps - self.num_timesteps
                eta_seconds = remaining_steps / fps
                eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
            else:
                eta_str = "..."

            if len(self.model.ep_info_buffer) >= 50:
                mean_reward = np.mean(
                    [ep_info["r"] for ep_info in list(self.model.ep_info_buffer)[-50:]])
                if self.verbose > 0:
                    print(
                        f"[{self.num_timesteps}] Mean Reward: {mean_reward:.2f}, Last: {self.last_mean_reward:.2f}, ETA: {eta_str}")

                if mean_reward - self.last_mean_reward < self.min_delta:
                    self.wait_count += 1
                    if self.wait_count >= self.patience:
                        if self.verbose > 0:
                            print("Early Stopping Triggered")
                        return False
                else:
                    self.wait_count = 0
                self.last_mean_reward = mean_reward
        return True


def make_env(rank, seed=0, log_dir=None):
    def _init():
        # 关键：开启 random 混合开局
        env = SnakeEnv(start_length="random")
        env.reset(seed=seed + rank)
        if log_dir is not None:
            log_file = os.path.join(log_dir, f"monitor_{rank}")
            env = Monitor(env, log_file)
        return env
    set_random_seed(seed)
    return _init


def plot_results(log_dir):
    monitor_files = glob.glob(os.path.join(log_dir, "monitor_*.csv"))
    if not monitor_files:
        return

    data_frames = []
    for file in monitor_files:
        try:
            df = pd.read_csv(file, skiprows=1)
            data_frames.append(df)
        except Exception:
            pass

    if data_frames:
        df_all = pd.concat(data_frames)
        df_all = df_all.sort_values(by='t')
        df_all['total_steps'] = df_all['l'].cumsum()

        plt.figure(figsize=(10, 5))
        plt.plot(df_all['total_steps'], df_all['r'],
                 label='Score', alpha=0.3, color='blue')
        df_all['r_mean'] = df_all['r'].rolling(
            window=100, min_periods=1).mean()
        plt.plot(df_all['total_steps'], df_all['r_mean'],
                 label='Avg Score (100 eps)', color='red', linewidth=2)

        plt.xlabel('Steps')
        plt.ylabel('Score')
        plt.title('Training Progress (Smooth Reward)')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(log_dir, "reward_plot.png"))
        plt.close()


def main():
    model_name = "snake_smooth_reward"  # 改名
    total_timesteps = 4000000
    learning_rate = 0.0003

    print(f"\n{'='*20} Start Training: {model_name} {'='*20}")

    models_dir = "models/MLP_Smooth"
    log_dir = f"logs/Smooth_{model_name}"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    try:
        cpu_core_num = multiprocessing.cpu_count()
    except:
        cpu_core_num = 8
    num_cpu = max(1, cpu_core_num - 2)

    print(f"Using {num_cpu} environments...")

    env = SubprocVecEnv(
        [make_env(i, log_dir=log_dir) for i in range(num_cpu)],
        start_method='spawn'
    )

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=2048,
        batch_size=1024,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        # 加深网络：处理更复杂的逻辑 (512, 512, 256)
        policy_kwargs=dict(net_arch=[512, 512, 256]),
        verbose=1,
        device="cpu"
    )

    callback = EarlyStoppingCallback(
        check_freq_steps=50000, total_timesteps=total_timesteps)

    model.learn(total_timesteps=total_timesteps, callback=callback)

    save_path = f"{models_dir}/{model_name}"
    model.save(save_path)
    print(f"Model saved to {save_path}.zip")
    env.close()

    plot_results(log_dir)
    print(f"Results plotted to {log_dir}/reward_plot.png")


if __name__ == "__main__":
    main()
