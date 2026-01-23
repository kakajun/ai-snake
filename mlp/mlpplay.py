import time
import os
import gymnasium as gym
from stable_baselines3 import PPO
from mlpsnake_env import SnakeEnv

# Fix OpenMP error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def main():
    # 模型路径需与 mlptrain.py 中一致
    model_path = "models/MLP_CPU/snake_ppo_cpu.zip"

    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please run mlptrain.py first.")
        return

    # Create environment with human render mode
    env = SnakeEnv(render_mode="human")

    print(f"Loading model from {model_path}...")

    # 加载模型
    try:
        model = PPO.load(model_path, env=env)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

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
            time.sleep(0.05) # 可选：控制播放速度

        print(f"Episode {ep + 1}: Score = {env.score}, Reward = {total_reward:.2f}")
        time.sleep(1)  # Pause between episodes

    env.close()

if __name__ == "__main__":
    main()
