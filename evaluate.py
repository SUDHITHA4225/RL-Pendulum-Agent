import argparse
import time
import imageio
import numpy as np
import pygame
import os
from stable_baselines3 import PPO
from environment import DoublePendulumEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    args = parser.parse_args()

    os.makedirs("media", exist_ok=True)

    env = DoublePendulumEnv()
    model = PPO.load(args.model_path, env=env)

    obs, _ = env.reset()
    frames = []

    for _ in range(1000):   # fixed loop (important)

        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, _ = env.step(action)

        env.render()

        # Capture frame
        frame = pygame.surfarray.array3d(env.screen)
        frame = np.transpose(frame, (1, 0, 2))
        frames.append(frame)

        time.sleep(0.02)

        if done:
            obs, _ = env.reset()

    #  Save GIF AFTER loop
    imageio.mimsave("media/agent_final.gif", frames, fps=30)

    env.close()


if __name__ == "__main__":
    main()