import time
from pposnake_env import SnakeEnv
from stable_baselines3 import PPO
import os

# Fix OpenMP error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main():
    model_path = "models/PPO/snake_ppo.zip"

    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please run train.py first.")
        return

    # Create environment with human render mode
    env = SnakeEnv(render_mode="human")

    print("Loading model...")
    model = PPO.load(model_path, env=env)

    episodes = 5
    print(f"Running {episodes} episodes...")

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False

        while not done and not truncated:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            env.render()

        print(f"Episode {ep + 1}: Score = {env.score}")
        time.sleep(1)  # Pause between episodes

    env.close()


if __name__ == "__main__":
    main()
