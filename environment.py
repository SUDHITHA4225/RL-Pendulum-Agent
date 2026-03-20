import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pymunk
import pygame


class DoublePendulumEnv(gym.Env):

    def __init__(self, reward_type="shaped"):
        super(DoublePendulumEnv, self).__init__()

        self.reward_type = reward_type

        self.dt = 1 / 60.0

        self.width = 800
        self.height = 600
        self.screen = None
        self.clock = None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(6,),
            dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.space = pymunk.Space()
        self.space.gravity = (0, -300)

        # Cart
        cart_mass = 5
        cart_size = (60, 30)

        moment = pymunk.moment_for_box(cart_mass, cart_size)
        self.cart_body = pymunk.Body(cart_mass, moment)
        self.cart_body.position = (400, 200)

        cart_shape = pymunk.Poly.create_box(self.cart_body, cart_size)

        # Pole settings
        pole_mass = 1
        pole_length = 150

        # Pole 1
        moment1 = pymunk.moment_for_box(pole_mass, (10, pole_length))
        self.pole1_body = pymunk.Body(pole_mass, moment1)
        self.pole1_body.position = (400, 350)
        self.pole1_body.angle = np.random.uniform(-0.05, 0.05)

        pole1_shape = pymunk.Poly.create_box(self.pole1_body, (10, pole_length))

        # Pole 2
        moment2 = pymunk.moment_for_box(pole_mass, (10, pole_length))
        self.pole2_body = pymunk.Body(pole_mass, moment2)
        self.pole2_body.position = (400, 500)
        self.pole2_body.angle = np.random.uniform(-0.05, 0.05)

        pole2_shape = pymunk.Poly.create_box(self.pole2_body, (10, pole_length))

        # Joints
        joint1 = pymunk.PivotJoint(self.cart_body, self.pole1_body, (400, 200))
        joint2 = pymunk.PivotJoint(self.pole1_body, self.pole2_body, (400, 350))

        self.space.add(self.cart_body, cart_shape)
        self.space.add(self.pole1_body, pole1_shape)
        self.space.add(self.pole2_body, pole2_shape)
        self.space.add(joint1, joint2)

        return self._get_obs(), {}

    def _get_obs(self):
        return np.array([
            (self.cart_body.position.x - 400) / 400,
            self.cart_body.velocity.x / 100,
            self.pole1_body.angle,
            self.pole1_body.angular_velocity / 10,
            self.pole2_body.angle,
            self.pole2_body.angular_velocity / 10
        ], dtype=np.float32)

    def step(self, action):
        force = float(action[0]) * 1000
        self.cart_body.apply_force_at_local_point((force, 0), (0, 0))

        self.space.step(self.dt)

        obs = self._get_obs()

        cart_x = self.cart_body.position.x
        theta1 = self.pole1_body.angle
        omega1 = self.pole1_body.angular_velocity
        theta2 = self.pole2_body.angle
        omega2 = self.pole2_body.angular_velocity

        # 🔥 Strong reward
        upright = np.cos(theta1) + np.cos(theta2)

        center_penalty = (cart_x - 400) ** 2 * 0.00001
        velocity_penalty = (omega1**2 + omega2**2) * 0.001
        action_penalty = (force**2) * 0.0000005

        reward = upright - center_penalty - velocity_penalty - action_penalty

        if abs(theta1) < 0.1 and abs(theta2) < 0.1:
            reward += 2.0

        done = (
            abs(theta1) > np.pi / 2
            or abs(theta2) > np.pi / 2
            or abs(cart_x - 400) > 350
        )

        return obs, reward, done, False, {}

    def render(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            self.clock = pygame.time.Clock()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()

        self.screen.fill((255, 255, 255))

        def to_pygame(p):
            return int(p.x), int(self.height - p.y)

        # Cart
        cart_pos = to_pygame(self.cart_body.position)
        pygame.draw.rect(self.screen, (0, 0, 0), (cart_pos[0] - 30, cart_pos[1], 60, 30))

        # Pole 1
        p1_pos = to_pygame(self.pole1_body.position)
        pygame.draw.line(self.screen, (255, 0, 0), cart_pos, p1_pos, 4)

        # Pole 2
        p2_pos = to_pygame(self.pole2_body.position)
        pygame.draw.line(self.screen, (0, 0, 255), p1_pos, p2_pos, 4)

        pygame.display.flip()
        self.clock.tick(60)

    def close(self):
        pygame.quit()