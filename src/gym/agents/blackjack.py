from collections import defaultdict
import gymnasium as gym
import numpy as np


class BlackjackAgent:
    def __init__(
        self,
        env: gym.Env,
        epsilon_decay: float,
        lr: float = 0.01,
        epsilon_range: tuple[float, float] = (1.0, 0.1),
        discount_factor: float = 0.95,
    ):
        """Initialize a Q-Learning agent.

        Args:
            env: training environment
            lr: learning rate
            epsilon_range: initial and minimum exploration rates
            epsilon_decay: decay rate of epsilon each episode
            discount_factor: how much to value future rewards (0-1)
        """
        self.env = env

        # q-table: maps (state, action) to expected reward
        # defaultdict automatically creates entries with zeros for new states
        self.q_values = defaultdict(lambda: np.zeros(env.action_space.n))

        self.lr = lr
        self.discount_factor = discount_factor

        # exploration parameters
        self.epsilon = max(epsilon_range)
        self.final_epsilon = min(epsilon_range)
        self.epsilon_decay = epsilon_decay

        # error tracking
        self.training_error = []

    def get_action(self, obs: tuple[int, int, bool]) -> int:
        """Choose an action using epsilon-greedy strategy.

        Returns:
            action: 0 (stand) or 1 (hit)
        """
        # explore (random action)
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()

        # exploit (best known action)
        else:
            return int(np.argmax(self.q_values[obs]))

    def update(
        self,
        obs: tuple[int, int, bool],
        action: int,
        reward: float,
        terminated: bool,
        next_obs: tuple[int, int, bool],
    ) -> None:
        """Update Q-value based on experience."""
        # best action given next state?
        future_reward = (not terminated) * np.max(self.q_values[next_obs])

        # estimate current reward using bellman equation
        est_reward = reward + self.discount_factor * future_reward

        # error is difference of estimated reward and learned reward
        error = est_reward - self.q_values[obs][action]

        # update estimated reward in the direction of the error
        self.q_values[obs][action] = self.q_values[obs][action] + self.lr * error

        # track learning progress
        self.training_error.append(error)

    def decay_epsilon(self):
        """reduce exploration rate after each episode."""
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)
