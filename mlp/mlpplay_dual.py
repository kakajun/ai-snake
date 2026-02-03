import time
import os
import pygame
from stable_baselines3 import PPO
from mlpsnake_env import SnakeEnv

# Fix OpenMP error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main():
    model_short_path = "models/MLP_Dual/snake_short.zip"
    model_long_path = "models/MLP_Dual/snake_long.zip"

    # 检查模型是否存在并处理缺失情况
    short_exists = os.path.exists(model_short_path)
    long_exists = os.path.exists(model_long_path)

    if not short_exists and not long_exists:
        print("Both models not found! Checking fallback...")
        fallback_path = "models/PPO/snake_ppo.zip"  # Updated fallback path
        if os.path.exists(fallback_path):
            print(f"Fallback: Loading {fallback_path} for both minds.")
            model_short_path = fallback_path
            model_long_path = fallback_path
        else:
            print("No models found. Please run mlptrain_dual.py first.")
            return
    elif not short_exists:
        print(f"Short mind model not found. Using Long mind model ({model_long_path}) for both.")
        model_short_path = model_long_path
    elif not long_exists:
        print(f"Long mind model not found. Using Short mind model ({model_short_path}) for both.")
        model_long_path = model_short_path

    # Create environment
    env = SnakeEnv(render_mode="human")

    print("Loading Dual Minds...")
    try:
        model_short = PPO.load(model_short_path, env=env)
        model_long = PPO.load(model_long_path, env=env)
        print("Dual Minds Loaded Successfully!")
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    episodes = 5

    # 字体初始化用于显示状态
    pygame.font.init()
    font = pygame.font.SysFont("Arial", 24)

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        total_reward = 0

        while not done and not truncated:
            # === 双脑切换逻辑 ===
            current_len = len(env.snake)

            if current_len < 30:  # 阈值调整为 30
                # 短思维：激进
                action, _ = model_short.predict(obs, deterministic=True)
                mind_state = "SHORT MIND (Aggressive)"
                color = (0, 255, 255)  # 青色
            else:
                # 长思维：保守
                action, _ = model_long.predict(obs, deterministic=True)
                mind_state = "LONG MIND (Survival)"
                color = (255, 100, 100)  # 红色警告色

            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            # 渲染画面
            env.render()

            # 额外绘制当前思维状态
            if env.window:
                text_surface = font.render(mind_state, True, color)
                env.window.blit(text_surface, (10, 40))  # 显示在分数下方
                pygame.display.update()

            time.sleep(0.05)

        print(
            f"Episode {ep + 1}: Score = {env.score}, Reward = {total_reward:.2f}")
        time.sleep(1)

    env.close()


if __name__ == "__main__":
    main()
