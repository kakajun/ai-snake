import time
import os
import gymnasium as gym
import torch as th
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from cnnsnake_env import SnakeEnv

# Fix OpenMP error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

class CustomCNN(BaseFeaturesExtractor):
    """
    自定义 CNN 特征提取器，适用于 20x20 的小网格输入。
    必须与训练时定义的类一致，以便加载模型。
    """
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256):
        super(CustomCNN, self).__init__(observation_space, features_dim)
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

        with th.no_grad():
            n_flatten = self.cnn(th.as_tensor(observation_space.sample()[None]).float()).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(observations))

def main():
    # 模型路径需与 cnntrain.py 中一致
    model_path = "models/CNN/snake_ppo.zip"

    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please run cnntrain.py first.")
        return

    # Create environment with human render mode
    env = SnakeEnv(render_mode="human")

    print(f"Loading model from {model_path}...")

    # 加载模型
    # 注意：因为训练时使用了 CustomCNN，加载时需要环境中有该类的定义
    # 或者该类定义在 __main__ 作用域中与训练时一致
    try:
        model = PPO.load(model_path, env=env)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("尝试显式传递 custom_objects...")
        model = PPO.load(model_path, env=env, custom_objects={"CustomCNN": CustomCNN})

    episodes = 5
    print(f"Running {episodes} episodes...")

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        total_reward = 0

        while not done and not truncated:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            env.render()
            # time.sleep(0.05) # 可选：控制播放速度

        print(f"Episode {ep + 1}: Score = {env.score}, Reward = {total_reward:.2f}")
        time.sleep(1)  # Pause between episodes

    env.close()

if __name__ == "__main__":
    main()
