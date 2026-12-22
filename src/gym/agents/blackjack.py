from collections import defaultdict
import numpy as np

import gymnasium as gym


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


def get_moving_avgs(arr, window, convolution_mode):
    """Compute moving average to smooth noisy data."""
    return (
        np.convolve(np.array(arr).flatten(), np.ones(window), mode=convolution_mode)
        / window
    )


def render_metrics(agent: BlackjackAgent, env: gym.Env):
    from matplotlib import pyplot as plt

    # smooth over a 500-episode window
    rolling_length = 500
    fig, axs = plt.subplots(ncols=3, figsize=(12, 5))

    # episode rewards (win/loss performance)
    axs[0].set_title("Episode rewards")
    reward_moving_average = get_moving_avgs(env.return_queue, rolling_length, "valid")
    axs[0].plot(range(len(reward_moving_average)), reward_moving_average)
    axs[0].set_ylabel("Average Reward")
    axs[0].set_xlabel("Episode")

    # episode lengths
    axs[1].set_title("Episode lengths")
    length_moving_average = get_moving_avgs(env.length_queue, rolling_length, "valid")
    axs[1].plot(range(len(length_moving_average)), length_moving_average)
    axs[1].set_ylabel("Average Episode Length")
    axs[1].set_xlabel("Episode")

    # training error
    axs[2].set_title("Training Error")
    training_error_moving_average = get_moving_avgs(
        agent.training_error, rolling_length, "same"
    )
    axs[2].plot(
        range(len(training_error_moving_average)), training_error_moving_average
    )
    axs[2].set_ylabel("Temporal Difference Error")
    axs[2].set_xlabel("Step")

    plt.tight_layout()
    plt.show()


def train(agent: BlackjackAgent, env: gym.Env, n_episodes: int = 100_000) -> None:
    from tqdm import tqdm
    from gymnasium.wrappers import RecordVideo

    with RecordVideo(
        env,
        video_folder="videos/blackjack",
        name_prefix="train",
        episode_trigger=lambda x: x % 1000 == 0,  # record every 1k episodes
    ) as wenv:
        for episode in tqdm(range(n_episodes)):
            # start new hand
            obs, info = wenv.reset()
            done = False

            # play one hand to completion
            while not done:
                action = agent.get_action(obs)

                next_obs, reward, terminated, truncated, info = wenv.step(action)

                agent.update(obs, action, reward, terminated, next_obs)

                done = terminated or truncated
                obs = next_obs

            # reduce exploration rate
            agent.decay_epsilon()


def eval(agent: BlackjackAgent, env: gym.Env, n_episodes: int = 1000):
    """Test agent performance without learning or exploration."""
    from gymnasium.wrappers import RecordVideo

    total_rewards = []

    # disable exploration
    prev_epsilon = agent.epsilon
    agent.epsilon = 0.0  # pure exploitation

    with RecordVideo(
        env,
        video_folder="videos/blackjack",
        name_prefix="eval",
        episode_trigger=lambda x: True,  # record every episode
    ) as wenv:
        for _ in range(n_episodes):
            obs, info = wenv.reset()
            episode_reward = 0
            done = False

            while not done:
                action = agent.get_action(obs)
                obs, reward, terminated, truncated, info = wenv.step(action)
                episode_reward += reward
                done = terminated or truncated

            total_rewards.append(episode_reward)

    # restore epsilon
    agent.epsilon = prev_epsilon

    win_rate = np.mean(np.array(total_rewards) > 0)
    average_reward = np.mean(total_rewards)

    print(f"Test Results over {n_episodes} episodes:")
    print(f"Win Rate: {win_rate:.1%}")
    print(f"Average Reward: {average_reward:.3f}")
    print(f"Standard Deviation: {np.std(total_rewards):.3f}")
