import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from environment import DoublePendulumEnv


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--timesteps", type=int, default=10000)
    parser.add_argument("--reward_type", type=str, default="shaped")
    parser.add_argument("--save_path", type=str, default="models/ppo_model.zip")

    args = parser.parse_args()

    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    env = DoublePendulumEnv(reward_type=args.reward_type)

    env = Monitor(env, f"logs/{args.reward_type}/")
    model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=4096,
    batch_size=128,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
)

    model.learn(total_timesteps=args.timesteps)

    model.save(args.save_path)

    print("Model saved to:", args.save_path)


if __name__ == "__main__":
    main()
