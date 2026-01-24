import time
import os
import pygame
from stable_baselines3 import PPO
from mlpsnake_env import SnakeEnv

# Fix OpenMP error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main():
    model_path = "models/MLP_Smooth/snake_smooth_reward.zip"

    if not os.path.exists(model_path):
        print(
            f"Model not found at {model_path}. Please run mlptrain_tension.py first.")
        # Fallback for demo
        fallback_path = "models/MLP_CPU/snake_ppo_cpu.zip"
        if os.path.exists(fallback_path):
            print(f"Fallback: Loading {fallback_path}")
            model_path = fallback_path
        else:
            return

    # Create environment
    # Play mode starts from small snake
    env = SnakeEnv(render_mode="human", start_length=3)

    print(f"Loading model from {model_path}...")
    try:
        model = PPO.load(model_path, env=env)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    episodes = 5

    pygame.font.init()
    font = pygame.font.SysFont("Arial", 20)

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        total_reward = 0

        while not done and not truncated:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            # Render
            env.render()

            # 移除 Tension 条绘制，因为它已经从 observation 中移除了
            # 只显示分数

            time.sleep(0.05)

        print(
            f"Episode {ep + 1}: Score = {env.score}, Reward = {total_reward:.2f}")
        time.sleep(1)

    env.close()


if __name__ == "__main__":
    main()
