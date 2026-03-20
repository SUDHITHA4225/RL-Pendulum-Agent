
# Reinforcement Learning Agent for Double Inverted Pendulum

This project implements a reinforcement learning (RL) agent using Proximal Policy Optimization (PPO) to solve a control problem: balancing a double inverted pendulum on a cart using a custom physics environment built with pymunk and pygame.

---

## Objective

The objective is to train an RL agent to apply forces to a cart such that two connected poles remain balanced upright. This is a highly unstable system and a well-known problem in control systems and robotics.

---

## Technologies Used

- Python
- Pymunk (Physics Engine)
- Pygame (Visualization)
- Stable-Baselines3 (PPO Algorithm)
- NumPy, Pandas, Matplotlib
- Docker

---

## Environment Design

The environment simulates:

- A cart constrained to horizontal movement
- Two poles connected via pivot joints
- Gravity and physics handled by pymunk

### Observation Space (6 values)

- Cart position
- Cart velocity
- Pole 1 angle and angular velocity
- Pole 2 angle and angular velocity

### Action Space

- Continuous force applied to the cart  
- Range: [-1, 1]

---

## Reward Function Design

### Baseline Reward

The baseline reward encourages upright poles:

cos(theta1) + cos(theta2)

This provides a basic signal but is relatively sparse.

---

### Shaped Reward

The shaped reward includes:

- Upright reward using cosine of angles
- Penalty for cart deviation from center
- Penalty for angular velocity (reduces oscillations)
- Penalty for large actions (reduces excessive force)

This results in faster learning and more stable behavior.

---

## Training

Training is performed using PPO from Stable-Baselines3.

Without Docker:
```

python train.py --reward_type shaped --timesteps 300000

```

With Docker:
```

docker-compose build
docker-compose run train

```

---

## Evaluation

To evaluate a trained model:

```

python evaluate.py --model_path models/ppo_model.zip

```

---



## Project Structure

```

.
├── environment.py
├── train.py
├── evaluate.py
├── plot_results.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
├── reward_comparison.png
├── media/
│   ├── agent_initial.gif
│   └── agent_final.gif

```

---

## How to Run

### Without Docker

```

pip install -r requirements.txt
python train.py
python evaluate.py --model_path models/ppo_model.zip

```

### With Docker

```

docker-compose build
docker-compose run train
docker-compose run evaluate

```

---

## Key Learnings

- Reinforcement learning can solve complex control problems
- Reward shaping improves learning speed and stability
- PPO is effective for continuous action spaces
- Physics simulation is useful for modeling control systems

---

## Conclusion

This project demonstrates how a reinforcement learning agent can learn to control a double inverted pendulum system. With proper reward design and training, the agent achieves stable balancing behavior.

