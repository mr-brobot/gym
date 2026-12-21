import numpy as np
import gymnasium as gym
from tqdm import tqdm
from matplotlib import pyplot as plt

from .agents.blackjack import BlackjackAgent

NUM_STEPS = 1000


def lander() -> None:
    env = gym.make("LunarLander-v3", render_mode="human")

    # reset environment
    observation, info = env.reset(seed=42)

    for _ in range(NUM_STEPS):
        # this is where you would insert your policy
        action = env.action_space.sample()

        # step (transition) through the environment with the action
        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            print("episode ended")
            observation, info = env.reset()

    env.close()


def control() -> None:
    env = gym.make("CartPole-v1", render_mode="human")

    # discrite action space (left/right signals)
    print(f"action space: {env.action_space}")

    # continuous observation space (4d box)
    print(f"observation space: {env.observation_space}")  # Box with 4 values

    # reset environment
    observation, info = env.reset()
    # observation: what the agent can "see" - cart position, velocity, pole angle, etc.
    # info: extra debugging information (usually not needed for basic learning)

    # [cart_position, cart_velocity, pole_angle, pole_angular_velocity]
    print(f"initial observation: {observation}")

    episode_over = False
    total_reward = 0
    total_actions = 0

    while not episode_over:
        # action space: 0 = push cart left, 1 = push cart right
        action = env.action_space.sample()

        # Take the action and see what happens
        observation, reward, terminated, truncated, info = env.step(action)

        if truncated:
            print("episode reached time limit")

        if terminated:
            print("episode terminated")

        episode_over = terminated or truncated
        total_reward += reward
        total_actions += 1

    print(f"episode finished - {total_reward=} {total_actions=}")
    env.close()


def get_moving_avgs(arr, window, convolution_mode):
    """Compute moving average to smooth noisy data."""
    return (
        np.convolve(np.array(arr).flatten(), np.ones(window), mode=convolution_mode)
        / window
    )

def blackjack() -> None:
    # hyperparameters
    learning_rate = 0.01
    n_episodes = 100_000
    start_epsilon = 1.0
    epsilon_decay = start_epsilon / (n_episodes / 2)  # Reduce exploration over time
    final_epsilon = 0.1

    env = gym.make("Blackjack-v1", sab=False)
    env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=n_episodes)

    agent = BlackjackAgent(
        env=env,
        lr=learning_rate,
        epsilon_range=(start_epsilon, final_epsilon),
        epsilon_decay=epsilon_decay,
    )

    for episode in tqdm(range(n_episodes)):
        # start new hand
        obs, info = env.reset()
        done = False

        # play one hand to completion
        while not done:
            action = agent.get_action(obs)

            next_obs, reward, terminated, truncated, info = env.step(action)

            agent.update(obs, action, reward, terminated, next_obs)

            done = terminated or truncated
            obs = next_obs

        # reduce exploration rate
        agent.decay_epsilon()

    # Smooth over a 500-episode window
    rolling_length = 500
    fig, axs = plt.subplots(ncols=3, figsize=(12, 5))

    # Episode rewards (win/loss performance)
    axs[0].set_title("Episode rewards")
    reward_moving_average = get_moving_avgs(env.return_queue, rolling_length, "valid")
    axs[0].plot(range(len(reward_moving_average)), reward_moving_average)
    axs[0].set_ylabel("Average Reward")
    axs[0].set_xlabel("Episode")

    # Episode lengths (how many actions per hand)
    axs[1].set_title("Episode lengths")
    length_moving_average = get_moving_avgs(env.length_queue, rolling_length, "valid")
    axs[1].plot(range(len(length_moving_average)), length_moving_average)
    axs[1].set_ylabel("Average Episode Length")
    axs[1].set_xlabel("Episode")

    # Training error (how much we're still learning)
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
