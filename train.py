"""
本文件实现了使用 PPO 算法训练贪吃蛇 AI 的完整流程。

实现思路：
1.  **环境准备**：首先检查并创建用于存储训练模型 (`models/PPO`) 和 TensorBoard 日志 (`logs`) 的目录。
2.  **环境初始化**：实例化自定义的 `SnakeEnv` 游戏环境。
    *   使用 `make_vec_env` 创建 4 个并行环境，这样可以在同一时间内收集更多的样本，从而加快训练速度。
3.  **模型构建**：初始化 `stable_baselines3` 库中的 PPO (Proximal Policy Optimization) 模型。
    *   使用 `MlpPolicy` (多层感知机策略)，因为我们的观察空间是 11 维的数值向量，适合全连接网络。
    *   配置了学习率、训练步数、Batch 大小等超参数。
4.  **模型训练**：调用 `model.learn` 开始训练，总共进行 100,000 个时间步 (Timesteps)。
5.  **模型保存**：训练完成后，将模型保存为 zip 文件，供后续推理使用。
"""

from snake_env import SnakeEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3 import PPO
import os

# 修复 OpenMP 错误 (在某些 Windows 环境下可能需要)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main():
    # 创建目录
    models_dir = "models/PPO"
    log_dir = "logs"

    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # 创建环境
    # 使用 4 个并行环境以加速训练
    env = make_vec_env(lambda: SnakeEnv(), n_envs=4)

    # 初始化 PPO 模型
    # MlpPolicy 适用于网格观察（默认会被展平）
    print("Initializing PPO model...")
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=0.0003,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
        tensorboard_log=log_dir,
        device="cuda"  # 如果可用，使用 CUDA
    )

    # 开始训练
    # 根据 readme 建议，训练 100,000 个时间步
    TIMESTEPS = 100000
    print(f"Starting training for {TIMESTEPS} timesteps...")
    model.learn(total_timesteps=TIMESTEPS)

    # 保存模型
    save_path = f"{models_dir}/snake_ppo"
    model.save(save_path)
    print(f"Training finished and model saved to {save_path}.zip")


if __name__ == "__main__":
    main()
