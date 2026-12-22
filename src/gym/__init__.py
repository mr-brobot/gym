import gymnasium as gym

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
