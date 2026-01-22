from snake_env import SnakeEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3 import PPO
import os

# Fix OpenMP error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main():
    # Create directories
    models_dir = "models/PPO"
    log_dir = "logs"

    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # Create environment
    # Use 4 parallel environments for faster training
    env = make_vec_env(lambda: SnakeEnv(), n_envs=4)

    # Initialize PPO model
    # MlpPolicy is suitable for the grid observation (flattened by default)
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
        device="cuda"  # Use CUDA if available
    )

    # Train
    # 100,000 timesteps as suggested in readme
    TIMESTEPS = 100000
    print(f"Starting training for {TIMESTEPS} timesteps...")
    model.learn(total_timesteps=TIMESTEPS)

    # Save model
    save_path = f"{models_dir}/snake_ppo"
    model.save(save_path)
    print(f"Training finished and model saved to {save_path}.zip")


if __name__ == "__main__":
    main()
