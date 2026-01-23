"""
本文件实现了使用 PPO 算法训练贪吃蛇 AI 的完整流程。

实现思路：
1.  **环境准备**：首先检查并创建用于存储训练模型 (`models/PPO`) 和 TensorBoard 日志 (`logs`) 的目录。
2.  **环境初始化**：实例化自定义的 `SnakeEnv` 游戏环境。
    *   使用 `make_vec_env` 创建 4 个并行环境，这样可以在同一时间内收集更多的样本，从而加快训练速度。
3.  **模型构建**：初始化 `stable_baselines3` 库中的 PPO (Proximal Policy Optimization) 模型。
    *   使用 `CnnPolicy` (卷积神经网络策略)，因为观察空间现在是 3 通道的网格图像 (Head, Body, Food)。
    *   CNN 能更好地理解空间结构，避免死胡同和围困。
4.  **模型训练**：调用 `model.learn` 开始训练，总共进行 2,000,000 个时间步 (Timesteps)。
5.  **模型保存**：训练完成后，将模型保存为 zip 文件，供后续推理使用。
"""

from snake_env import SnakeEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch as th
import torch.nn as nn
import gymnasium as gym
import os
import pandas as pd
import matplotlib.pyplot as plt
import glob
import numpy as np
import multiprocessing

# 修复 OpenMP 错误 (在某些 Windows 环境下可能需要)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class CustomCNN(BaseFeaturesExtractor):
    """
    自定义 CNN 特征提取器，适用于 20x20 的小网格输入。
    默认的 NatureCNN (适用于 Atari 84x84) 会因为 kernel 缩小过多而导致错误。
    """
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256):
        super(CustomCNN, self).__init__(observation_space, features_dim)
        # 假设输入是 CxHxW (由 SB3 的 VecTransposeImage 自动处理)
        n_input_channels = observation_space.shape[0]

        self.cnn = nn.Sequential(
            # Layer 1: 3x20x20 -> 32x20x20 (Padding=1, Stride=1, 不缩小尺寸)
            nn.Conv2d(n_input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            # Layer 2: 32x20x20 -> 64x10x10 (Kernel=3, Stride=2)
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Layer 3: 64x10x10 -> 64x5x5 (Kernel=3, Stride=2)
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # 计算 Flatten 后的大小
        with th.no_grad():
            n_flatten = self.cnn(th.as_tensor(observation_space.sample()[None]).float()).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(observations))


class EarlyStoppingCallback(BaseCallback):
    """
    自定义早停回调函数
    当模型在连续 `patience` 轮检查中，平均得分提升低于 `min_delta` 时停止训练。
    """
    def __init__(self, check_freq_steps: int, min_delta: float = 5.0, patience: int = 3, verbose: int = 1):
        super(EarlyStoppingCallback, self).__init__(verbose)
        self.check_freq_steps = check_freq_steps  # 多少步检查一次 (一个"Round")
        self.min_delta = min_delta                # 最小提升阈值
        self.patience = patience                  # 容忍多少轮
        self.wait_count = 0                       # 当前连续未达标次数
        self.last_mean_reward = -np.inf           # 上一次的平均得分
        self.next_check = check_freq_steps        # 下一次检查的步数

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_check:
            self.next_check += self.check_freq_steps

            # 获取最近 100 个 episode 的平均奖励
            # ep_info_buffer 由 Monitor 包装器自动维护
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep_info["r"] for ep_info in self.model.ep_info_buffer])

                if self.verbose > 0:
                    print(f"[{self.num_timesteps} steps] Current Mean Reward: {mean_reward:.2f}, Last: {self.last_mean_reward:.2f}")

                # 检查提升幅度
                improvement = mean_reward - self.last_mean_reward
                if improvement < self.min_delta:
                    self.wait_count += 1
                    if self.verbose > 0:
                        print(f"  Improvement {improvement:.2f} < {self.min_delta}. Patience: {self.wait_count}/{self.patience}")

                    if self.wait_count >= self.patience:
                        if self.verbose > 0:
                            print("  Stopping training early due to lack of improvement.")
                        return False # 返回 False 以停止训练
                else:
                    self.wait_count = 0 # 如果有足够提升，重置计数器
                    if self.verbose > 0:
                        print(f"  Improvement {improvement:.2f} >= {self.min_delta}. Patience reset.")

                # 更新上一次的平均得分 (注意：即使没有提升，我们也更新基准？)
                # 策略 1: 总是更新。这样是检测 "增长速度"。如果变成平原，diff 接近 0 < 5，会触发。
                # 策略 2: 只有提升才更新。这样是检测 "是否达到更高的高原"。
                # 用户说 "平均得分提升 < 5"，暗示是增长速度。
                # 如果得分从 10 -> 12 -> 14 -> 16。每次提升 2，都 < 5。
                # 这是否应该停止？是的，因为增长太慢（或者已经收敛）。
                # 但如果用户希望它是 "总共提升"，那逻辑就不一样了。
                # 这里假设是 "每轮增量"。
                self.last_mean_reward = mean_reward
            else:
                 if self.verbose > 0:
                    print(f"[{self.num_timesteps} steps] No episodes completed yet to check.")

        return True


def make_env(rank, seed=0, log_dir=None):
    """
    用于创建多进程环境的辅助函数
    :param rank: 环境的索引 (用于设置种子和日志文件名)
    :param seed: 随机种子基数
    :param log_dir: 日志目录
    """
    def _init():
        env = SnakeEnv()
        # 为每个环境设置不同的种子
        env.reset(seed=seed + rank)
        # 如果提供了 log_dir，则使用 Monitor 包装环境
        if log_dir is not None:
            # 每个环境使用独立的文件名，避免冲突
            log_file = os.path.join(log_dir, f"monitor_{rank}")
            env = Monitor(env, log_file)
        return env
    set_random_seed(seed)
    return _init


def plot_results(log_dir):
    """
    绘制并保存训练结果图表
    """
    # 1. 绘制 步数(Steps) vs 得分(Reward)
    # 读取所有 monitor_*.csv 文件并合并
    monitor_files = glob.glob(os.path.join(log_dir, "monitor_*.csv"))
    if not monitor_files:
        print("No monitor files found.")
        return

    data_frames = []
    for file in monitor_files:
        try:
            # Monitor CSV 通常前两行是元数据，skiprows=1
            df = pd.read_csv(file, skiprows=1)
            data_frames.append(df)
        except Exception as e:
            print(f"Error reading {file}: {e}")

    if data_frames:
        # 合并所有环境的数据
        df_all = pd.concat(data_frames)
        # 按时间排序（如果有时间戳）或者简单地把它们当作样本点
        # 这里我们简单地绘制所有点，或者计算移动平均
        # 为了绘图清晰，我们按步数排序（但这在多进程下可能不严格对应时间）
        # 更好的方法是绘制 total_timesteps vs reward，但 monitor.csv 里只有 episode 长度

        # 简单起见，我们只绘制所有 episode 的奖励分布或移动平均
        # 或者我们假设每个 episode 结束的时间点大致均匀

        # 重新计算一个全局的 cumulative steps 近似值
        # 这在多进程下比较复杂，因为它们是并行的。
        # 这里我们只绘制 "Episode" vs "Reward" (将所有 episode 串联)
        # 或者直接使用 stable-baselines3 自带的 plot 逻辑 (通常是 total_timesteps)

        # 让我们尝试恢复一个大致的 total_timesteps
        # 这只是一个近似，用于可视化
        df_all = df_all.sort_values(by='t') # 按挂钟时间排序
        df_all['total_steps'] = df_all['l'].cumsum()

        plt.figure(figsize=(12, 6))
        plt.plot(df_all['total_steps'], df_all['r'], label='Score (Reward)', alpha=0.3, color='blue')

        # 移动平均
        df_all['r_mean'] = df_all['r'].rolling(window=100, min_periods=1).mean()
        plt.plot(df_all['total_steps'], df_all['r_mean'], label='Mean Score (100 ep)', color='red', linewidth=2)

        plt.xlabel('Timesteps (Approx)')
        plt.ylabel('Score')
        plt.title('Training Progress: Score over Timesteps (8 Parallel Envs)')
        plt.legend()
        plt.grid(True)

        save_path = os.path.join(log_dir, "reward_plot.png")
        plt.savefig(save_path)
        plt.close()
        print(f"Reward plot saved to {save_path}")

    # 2. 绘制 Loss 和 Value Loss (同前)
    progress_path = os.path.join(log_dir, "progress.csv")
    if os.path.exists(progress_path):
        try:
            df = pd.read_csv(progress_path)
            if 'train/loss' in df.columns and 'train/value_loss' in df.columns:
                plt.figure(figsize=(12, 6))
                plt.plot(df['time/total_timesteps'], df['train/loss'], label='Loss')
                plt.plot(df['time/total_timesteps'], df['train/value_loss'], label='Value Loss')

                plt.xlabel('Timesteps')
                plt.ylabel('Loss Value')
                plt.title('Training Metrics: Loss & Value Loss')
                plt.legend()
                plt.grid(True)

                save_path = os.path.join(log_dir, "loss_plot.png")
                plt.savefig(save_path)
                plt.close()
                print(f"Loss plot saved to {save_path}")
        except Exception as e:
            print(f"Error plotting losses: {e}")


def main():
    # 创建目录
    models_dir = "models/PPO"
    log_dir = "logs"

    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # 配置 logger 以输出 CSV (包含 Loss 等信息)
    # 这将生成 logs/progress.csv
    new_logger = configure(log_dir, ["stdout", "csv", "tensorboard"])

    # 创建环境
    # 使用 SubprocVecEnv 实现多进程并行训练
    # Intel i9-9980HK 是 8 核 16 线程
    # 为了最大化训练速度，我们可以使用接近 CPU 核心数的并行数
    # 但建议保留 1-2 个线程给操作系统，以免电脑卡死
    # 这里我们设置为 14 (16 - 2)
    # 注意：multiprocessing.cpu_count() 需要 import multiprocessing
    # 但我们已经在顶部 import 了
    try:
        max_threads = multiprocessing.cpu_count()
    except:
        max_threads = 8 # fallback

    num_cpu = max(1, max_threads - 2) # 保留 2 个线程给系统
    print(f"System has {max_threads} threads. Using {num_cpu} parallel environments...")

    env = SubprocVecEnv([make_env(i, log_dir=log_dir) for i in range(num_cpu)])

    # 初始化 PPO 模型
    # CnnPolicy 适用于图像/网格观察
    # 我们将 batch_size 增加到 256 或 512 以稳定 CNN 训练
    # n_steps 也可以适当增加
    print("Initializing PPO model with CustomCNN...")

    # 配置自定义 CNN
    policy_kwargs = dict(
        features_extractor_class=CustomCNN,
        features_extractor_kwargs=dict(features_dim=256),
    )

    model = PPO(
        "CnnPolicy",
        env,
        policy_kwargs=policy_kwargs, # 使用自定义 CNN
        learning_rate=0.0003,
        n_steps=2048, # 每次更新收集的步数
        batch_size=256, # 每次梯度下降的 batch 大小
        n_epochs=10,
        gamma=0.99,
        verbose=1,
        tensorboard_log=log_dir,
        device="cuda"  # 如果可用，使用 CUDA
    )
    # 设置 logger
    model.set_logger(new_logger)

    # 开始训练
    # CNN 训练较慢，且需要更多步数才能收敛
    # 我们设置为 2,000,000 步 (200万)
    TIMESTEPS = 2000000
    print(f"Starting training for {TIMESTEPS} timesteps...")

    # 实例化早停回调
    # 每 50,000 步检查一次
    # 如果连续 5 次提升都小于 5 分，则停止 (更有耐心的早停)
    early_stop_callback = EarlyStoppingCallback(check_freq_steps=50000, min_delta=5.0, patience=5)

    model.learn(total_timesteps=TIMESTEPS, callback=early_stop_callback)

    # 保存模型
    save_path = f"{models_dir}/snake_ppo"
    model.save(save_path)
    print(f"Training finished and model saved to {save_path}.zip")

    # 绘制并保存图表
    print("Generating training plots...")
    plot_results(log_dir)

    # 关闭环境
    env.close()


if __name__ == "__main__":
    main()
