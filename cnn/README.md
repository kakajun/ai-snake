# AI Snake - PPO + 自定义 CNN 实现方案

本目录包含了一个基于 **PPO (Proximal Policy Optimization)** 算法和 **自定义卷积神经网络 (CNN)** 的进阶版贪吃蛇 AI 实现。

与使用简单距离向量的传统实现不同，这个版本能够像人类一样“看”到游戏画面，从而理解复杂的空间结构、陷阱和死胡同。

## 🧠 核心架构

### 1. 大脑：PPO (近端策略优化)
我们使用的是 Stable-Baselines3 库提供的 PPO 实现。PPO 是一种策略梯度算法，它在实现难度、样本效率和调参简易性之间取得了很好的平衡。

### 2. 眼睛：自定义 CNN (卷积神经网络)
我们没有使用默认的特征提取器，而是专门为 20x20 的游戏网格实现了一个 `CustomCNN`。

*   **输入**: 20x20x3 图像 (网格大小 x 通道数)
*   **通道定义**:
    1.  **蛇头通道**: 蛇头位置的像素值为 255，其余为 0。
    2.  **蛇身通道**: 蛇身位置的像素值为 255。
    3.  **食物通道**: 食物位置的像素值为 255。
*   **网络结构**:
    *   `Conv2d(3 -> 32, kernel=3, stride=1, padding=1)`: 保持空间尺寸不变 (20x20)。
    *   `Conv2d(32 -> 64, kernel=3, stride=2, padding=1)`: 下采样至 10x10。
    *   `Conv2d(64 -> 64, kernel=3, stride=2, padding=1)`: 下采样至 5x5。
    *   `Linear(1600 -> 256)`: 将提取的特征展平，输入给 PPO 的策略网络。

> **为什么要自定义 CNN？**
> 标准的 CNN（如用于 Atari 游戏的 NatureCNN）通常期望较大的输入尺寸（例如 84x84）并进行激进的下采样。如果直接将其应用于 20x20 的网格，特征图会迅速缩小到 1x1 甚至报错（"Kernel size can't be greater than actual input size"）。我们的自定义架构保留了小网格的关键空间细节。

## 📁 文件结构

*   `cnntrain.py`: 主训练脚本。负责设置并行环境、PPO 模型和自定义 CNN。
*   `cnnplay.py`: 推理/演示脚本。加载训练好的模型并展示 AI 游玩过程。
*   `cnnsnake_env.py`: Gymnasium 环境文件，定义了游戏规则、奖励机制和 3 通道观察空间。

## 🚀 运行指南

### 前置要求
确保已安装必要的依赖库 (Gymnasium, Stable-Baselines3, Pygame, Torch)。

### 1. 训练模型
此命令将启动多进程并行训练（默认使用 `CPU核心数 - 2` 个进程）。

```bash
python cnn/cnntrain.py
```

*   **输出**:
    *   最佳模型将保存至 `models/CNN/snake_ppo.zip`。
    *   TensorBoard 日志和 CSV 日志将保存至 `logs/`。
    *   训练结束后会自动生成训练曲线图 (`reward_plot.png`, `loss_plot.png`)。
*   **训练时长**: 约 2,000,000 步 (Timesteps)。包含早停机制 (Early Stopping)，如果性能不再提升会提前结束。

### 2. 观看 AI 游玩
训练完成后，运行此脚本查看 AI 的实际表现。

```bash
python cnn/cnnplay.py
```

## ⚙️ 超参数与配置

| 参数 | 值 | 说明 |
| :--- | :--- | :--- |
| **算法** | PPO | Proximal Policy Optimization |
| **策略** | CnnPolicy | 使用卷积神经网络策略 |
| **网格大小** | 20x20 | 游戏地图尺寸 |
| **训练步数** | 2,000,000 | 总训练帧数 |
| **Batch Size** | 256 | 增大批次大小以稳定 CNN 更新 |
| **学习率** | 0.0003 | 标准 Adam 优化器学习率 |
| **Gamma** | 0.99 | 未来奖励折扣因子 |
| **奖励函数** | +10 (吃到食物), -10 (死亡), ±1 (距离变化) | 稠密奖励设计 |

## 📊 结果与可视化

训练日志保存在 `logs/` 目录下。您可以使用 TensorBoard 进行可视化：

```bash
tensorboard --logdir=logs
```

训练脚本也会在结束后自动生成 `reward_plot.png`，展示得分随时间的变化趋势。
