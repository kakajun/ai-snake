# AI Snake - PPO Reinforcement Learning

这是一个基于 **Reinforcement Learning (强化学习)** 的贪吃蛇 AI 项目。使用了 **PPO (Proximal Policy Optimization)** 算法，配合自定义的 `Gymnasium` 环境，在极短时间内（约 1-2 分钟）训练出高分策略。

## 🚀 核心亮点

相比于传统的“像素输入”训练（需要数百万步且难以收敛），本项目进行了以下关键优化：

1.  **特征工程 (Feature Engineering)**:
    *   不使用原始图像 (Grid)，而是将状态抽象为 **11 维向量**（如：前方是否有危险、食物在哪个方向）。
    *   大大降低了状态空间复杂度，加速收敛。
2.  **奖励塑形 (Reward Shaping)**:
    *   引入“引导性奖励”：向食物移动 **+1**，远离食物 **-1**。
    *   避免了 AI 在地图上漫无目的地乱撞，使其学会“直奔目标”。

## 🛠️ 环境安装

本项目推荐使用 `conda` 管理环境。

```bash
# 1. 创建并激活环境 (如果已有环境可跳过)
conda create -n snake_ai python=3.10
conda activate snake_ai

# 2. 安装依赖
# 注意：本项目依赖 gymnasium, stable-baselines3, pygame, tensorboard
pip install gymnasium stable-baselines3 pygame tensorboard
```

*(注：如果你使用的是 CUDA 环境，请确保安装了对应的 PyTorch 版本)*

## 🏃‍♂️ 快速开始

### 1. 训练模型 (Train)

训练脚本会自动创建 cpu线程-2 个并行环境进行加速，通常 **10万步 (约1分钟)** 即可收敛。

```bash
python train.py
```

训练完成后，模型将保存至 `models/PPO/snake_ppo.zip`。
训练日志将保存至 `logs/`，可通过 Tensorboard 查看：`tensorboard --logdir=logs`

### 2. 观看 AI 玩游戏 (Play)

加载训练好的模型，以图形化界面观看 AI 的表现。

```bash
python play.py
```

## 🧠 技术细节

### 观察空间 (Observation Space)
AI 看到的不是画面，而是以下 **11 个布尔/数值特征**：
1.  **危险探测 (3)**: 正前方/左方/右方是否有障碍（墙或身体）。
2.  **当前方向 (4)**: 正在向 左/右/上/下 移动。
3.  **食物方位 (4)**: 食物在当前位置的 左/右/上/下。

### 奖励函数 (Reward Function)
*   **吃到食物**: +10
*   **撞墙/撞身体**: -10
*   **靠近食物**: +1
*   **远离食物**: -1

## 📊 效果展示

训练 10万步后的典型表现：
*   **平均得分**: > 130 分 (相当于吃到 ~12 个食物)
*   **生存能力**: 极少撞墙，能灵活避障。

## 参数的含义。
- **ep_len_mean** (Episode Length Mean): 表示平均每个episode的步数（即时间步数）。
- **ep_rew_mean** (Episode Reward Mean): 表示平均每个episode的奖励总和。
- **episodes**: 表示已经完成的episode数。
- **fps** (Frames Per Second): 表示每秒处理的训练步数。
- **time_elapsed**: 表示训练已经花费的时间（以秒为单位）。
- **total_timesteps**: 表示已经执行的总训练步数。
- **actor_loss** (Actor Loss): 表示Actor网络的损失值。
- **critic_loss** (Critic Loss): 表示Critic网络的损失值。
- **ent_coef** (Entropy Coefficient): 表示当前的entropy系数。
- **ent_coef_loss** (Entropy Coefficient Loss): 表示entropy系数的损失值。
- **learning_rate** (Learning Rate): 表示当前的学习率。
- **n_updates** (Number of Updates): 表示已经执行的优化步数。
