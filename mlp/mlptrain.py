"""
纯CPU环境下优化的PPO训练贪吃蛇代码
核心改动：
1. 移除CNN，改用MLP策略（适配CPU+贪吃蛇低维状态）
2. 优化CPU并行环境数、超参数，提升训练效率
3. 简化早停逻辑，降低CPU计算开销
4. 明确指定device="cpu"，关闭GPU相关逻辑
"""
from mlpsnake_env import SnakeEnv  # 保留你的环境，仅修改策略
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3 import PPO
import gymnasium as gym
import os
import pandas as pd
import matplotlib.pyplot as plt
import glob
import numpy as np
import multiprocessing
import time

# 配置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 修复OpenMP错误（Windows CPU环境必加）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# 禁用GPU相关优化，强制使用CPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""


class EarlyStoppingCallback(BaseCallback):
    """
    简化版早停回调（适配CPU，减少计算开销）
    连续patience轮平均得分提升<min_delta则停止训练
    """

    def __init__(self, check_freq_steps: int, total_timesteps: int, min_delta: float = 5.0, patience: int = 3, verbose: int = 1):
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

            # 计算ETA
            elapsed_time = time.time() - self.start_time
            if elapsed_time > 0:
                fps = self.num_timesteps / elapsed_time
                remaining_steps = self.total_timesteps - self.num_timesteps
                eta_seconds = remaining_steps / fps
                eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
            else:
                eta_str = "计算中..."

            # 仅保留核心逻辑，减少CPU计算
            if len(self.model.ep_info_buffer) >= 50:  # 至少50个episode再评估，减少波动
                mean_reward = np.mean(
                    [ep_info["r"] for ep_info in list(self.model.ep_info_buffer)[-50:]])
                if self.verbose > 0:
                    print(
                        f"[{self.num_timesteps}步] 平均得分: {mean_reward:.2f}, 上一轮: {self.last_mean_reward:.2f}, 预计剩余: {eta_str}")

                improvement = mean_reward - self.last_mean_reward
                if improvement < self.min_delta:
                    self.wait_count += 1
                    if self.wait_count >= self.patience:
                        if self.verbose > 0:
                            print("早停：得分提升不足，停止训练")
                        return False
                else:
                    self.wait_count = 0
                self.last_mean_reward = mean_reward
        return True


def make_env(rank, seed=0, log_dir=None):
    """简化版环境创建函数（适配CPU）"""
    def _init():
        env = SnakeEnv()
        env.reset(seed=seed + rank)
        if log_dir is not None:
            log_file = os.path.join(log_dir, f"monitor_{rank}")
            env = Monitor(env, log_file)
        return env
    set_random_seed(seed)
    return _init


def plot_results(log_dir):
    """简化绘图逻辑，减少CPU计算"""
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

        plt.figure(figsize=(10, 5))  # 缩小画布，减少CPU渲染开销
        plt.plot(df_all['total_steps'], df_all['r'],
                 label='单局得分', alpha=0.3, color='blue')
        df_all['r_mean'] = df_all['r'].rolling(
            window=50, min_periods=1).mean()  # 缩小滑动窗口
        plt.plot(df_all['total_steps'], df_all['r_mean'],
                 label='50局平均得分', color='red', linewidth=2)

        plt.xlabel('训练步数')
        plt.ylabel('得分')
        plt.title('训练进度（纯CPU）')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(log_dir, "reward_plot.png"))
        plt.close()

    # 2. 绘制损失曲线
    progress_path = os.path.join(log_dir, "progress.csv")
    if os.path.exists(progress_path):
        try:
            df = pd.read_csv(progress_path)
            if 'train/loss' in df.columns and 'train/value_loss' in df.columns:
                plt.figure(figsize=(10, 5))
                plt.plot(df['time/total_timesteps'],
                         df['train/loss'], label='总损失')
                plt.plot(df['time/total_timesteps'],
                         df['train/value_loss'], label='价值损失')
                plt.xlabel('训练步数')
                plt.ylabel('损失值')
                plt.title('训练损失（纯CPU）')
                plt.legend()
                plt.grid(True)
                plt.savefig(os.path.join(log_dir, "loss_plot.png"))
                plt.close()
        except Exception as e:
            print(f"绘制损失曲线失败: {e}")


def main():
    # 1. 创建目录
    models_dir = "models/MLP_CPU"
    log_dir = "logs/CPU_logs"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 2. 配置日志（仅保留必要输出，减少CPU开销）
    new_logger = configure(log_dir, ["stdout", "csv"])

    # 3. 创建高性能并行环境 (针对Intel Core Ultra 7 265KF优化)
    # 265KF拥有20核心(8P+12E)，我们可以充分利用
    try:
        cpu_core_num = multiprocessing.cpu_count()
    except:
        cpu_core_num = 20  # 265KF默认核心数

    # 留1-2个核心给系统和后台，其余全部用于训练
    # 对于混合架构(P+E核)，操作系统通常会自动调度，无需手动绑定
    num_cpu = max(1, cpu_core_num - 1)
    print(f"检测到CPU核心数: {cpu_core_num}，将使用{num_cpu}个并行环境榨干性能")

    # 改用SubprocVecEnv
    # 核心优化：对于 Windows + 多核 CPU，SubprocVecEnv 的默认启动方式可能导致 GIL 锁竞争
    # 显式指定 'spawn' 启动方式通常更稳定，虽然启动慢一点，但运行更独立
    # 另外，对于 265KF 这种大小核架构，增加每个环境的负载 (n_steps) 比增加环境数更有效
    env = SubprocVecEnv(
        [make_env(i, log_dir=log_dir) for i in range(num_cpu)],
        start_method='spawn'
    )

    # 4. 初始化PPO模型（高性能CPU配置）
    print("初始化高性能CPU配置的PPO模型...")
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=0.0003,
        n_steps=4096,    # 翻倍！让每个 CPU 核心一次跑更久，减少进程间通信频率
        batch_size=2048,  # 翻倍！265KF 的 L3 缓存很大，大 Batch 能减少 Python 开销
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[512, 512, 256]),
        verbose=1,
        tensorboard_log=None,
        device="cpu"
    )
    model.set_logger(new_logger)

    # 5. 训练配置（适配CPU，降低总步数）
    # 纯CPU下100万步足够收敛，无需200万步
    TIMESTEPS = 5000000
    print(f"开始纯CPU训练，总步数: {TIMESTEPS}")

    # 6. 早停回调（适配CPU，降低检查频率）
    early_stop_callback = EarlyStoppingCallback(
        check_freq_steps=100000,  # 每10万步检查一次
        total_timesteps=TIMESTEPS,
        min_delta=2.0,  # 降低提升阈值，只要有微小进步就不停
        patience=10     # 大幅增加耐心，给AI更多时间去突破瓶颈
    )

    # 7. 开始训练
    model.learn(total_timesteps=TIMESTEPS, callback=early_stop_callback)

    # 8. 保存模型+绘图
    save_path = f"{models_dir}/snake_ppo_cpu"
    model.save(save_path)
    print(f"训练完成，模型保存至: {save_path}.zip")

    plot_results(log_dir)
    env.close()


if __name__ == "__main__":
    main()
