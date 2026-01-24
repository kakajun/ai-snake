"""
双脑训练脚本：分别训练“短思维”和“长思维”模型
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
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 修复OpenMP错误
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# 禁用GPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""


class EarlyStoppingCallback(BaseCallback):
    """简化版早停回调"""

    def __init__(self, check_freq_steps: int, total_timesteps: int, min_delta: float = 0.5, patience: int = 20, verbose: int = 1):
        super().__init__(verbose)
        self.check_freq_steps = check_freq_steps
        self.total_timesteps = total_timesteps
        self.min_delta = min_delta  # 降低阈值，长蛇训练改进较慢
        self.patience = patience   # 增加耐心
        self.wait_count = 0
        self.last_mean_reward = -np.inf
        self.next_check = check_freq_steps
        self.start_time = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_check:
            self.next_check += self.check_freq_steps

            # 计算ETA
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


def make_env(rank, start_length=3, seed=0, log_dir=None):
    def _init():
        # 传入 start_length
        env = SnakeEnv(start_length=start_length)
        env.reset(seed=seed + rank)
        if log_dir is not None:
            log_file = os.path.join(log_dir, f"monitor_{rank}")
            env = Monitor(env, log_file)
        return env
    set_random_seed(seed)
    return _init


def plot_results(log_dir):
    """简化绘图逻辑"""
    # 1. 绘制得分曲线
    monitor_files = glob.glob(os.path.join(log_dir, "monitor_*.csv"))
    if not monitor_files:
        print("无监控文件，跳过绘图")
        return

    data_frames = []
    for file in monitor_files:
        try:
            df = pd.read_csv(file, skiprows=1)
            data_frames.append(df)
        except Exception as e:
            print(f"读取{file}失败: {e}")

    if data_frames:
        df_all = pd.concat(data_frames)
        df_all = df_all.sort_values(by='t')
        df_all['total_steps'] = df_all['l'].cumsum()

        plt.figure(figsize=(10, 5))
        plt.plot(df_all['total_steps'], df_all['r'],
                 label='单局得分', alpha=0.3, color='blue')
        df_all['r_mean'] = df_all['r'].rolling(
            window=50, min_periods=1).mean()
        plt.plot(df_all['total_steps'], df_all['r_mean'],
                 label='50局平均得分', color='red', linewidth=2)

        plt.xlabel('训练步数')
        plt.ylabel('得分')
        plt.title('训练进度')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(log_dir, "reward_plot.png"))
        plt.close()


def train_model(model_name, start_length, total_timesteps, learning_rate=0.0003):
    print(f"\n{'='*20} 开始训练 {model_name} (Start Length: {start_length}) {'='*20}")

    models_dir = "models/MLP_Dual"
    log_dir = f"logs/Dual_{model_name}"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    try:
        cpu_core_num = multiprocessing.cpu_count()
    except:
        cpu_core_num = 8
    num_cpu = max(1, cpu_core_num - 2)  # 留点余地

    print(f"Using {num_cpu} environments...")

    env = SubprocVecEnv(
        [make_env(i, start_length=start_length, log_dir=log_dir)
         for i in range(num_cpu)],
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
        policy_kwargs=dict(net_arch=[256, 256]),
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

    # 训练结束后绘图
    plot_results(log_dir)
    print(f"Results plotted to {log_dir}/reward_plot.png")


if __name__ == "__main__":
    # 1. 训练“短思维”模型 (Short Mind) - 暂时跳过，直接进入长模型训练
    # 目标：快速吃食，容忍度高，从长度3开始
    # train_model(
    #     model_name="snake_short",
    #     start_length=3,
    #     total_timesteps=1000000  # 100万步足够学会基本吃食
    # )

    # 2. 训练“长思维”模型 (Long Mind)
    # 目标：生存第一，从长度30开始
    # 注意：这里我们使用相同的网络结构，但它会学习适应长蛇的特征分布
    train_model(
        model_name="snake_long",
        start_length=30,  # 修改为从30开始
        total_timesteps=2000000  # 长蛇更难练，给多点时间
    )
