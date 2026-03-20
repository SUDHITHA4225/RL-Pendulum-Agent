import pandas as pd
import matplotlib.pyplot as plt

def smooth(data, window=10):
    return data.rolling(window=window).mean()

baseline = pd.read_csv("logs/baseline/monitor.csv", skiprows=1)
shaped = pd.read_csv("logs/shaped/monitor.csv", skiprows=1)

baseline['timesteps'] = baseline['l'].cumsum()
shaped['timesteps'] = shaped['l'].cumsum()

# Apply smoothing
baseline['smooth'] = smooth(baseline['r'])
shaped['smooth'] = smooth(shaped['r'])

plt.plot(baseline['timesteps'], baseline['smooth'], label="Baseline")
plt.plot(shaped['timesteps'], shaped['smooth'], label="Shaped")

plt.xlabel("Timesteps")
plt.ylabel("Mean Reward")
plt.title("Reward Comparison (Smoothed)")
plt.legend()

plt.savefig("reward_comparison.png")
plt.show()
