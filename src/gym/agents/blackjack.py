from typing import Any
from time import sleep
import shutil
from pathlib import Path
import trackio
from collections import defaultdict
import numpy as np

import gymnasium as gym


VIDEO_DIR = Path("videos") / "blackjack"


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

    def params(self) -> dict[str, Any]:
        """agent hyperparams"""
        return {
            "learning_rate": self.lr,
            "discount_factor": self.discount_factor,
            "epsilon_range": (self.epsilon, self.final_epsilon),
            "epsilon_decay": self.epsilon_decay,
        }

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

    def get_error(
        self,
        obs: tuple[int, int, bool],
        action: int,
        reward: float,
        terminated: bool,
        next_obs: tuple[int, int, bool],
    ) -> float:
        """compute error by comparing learned reward with estimated reward"""
        # best action given next state
        future_reward = (not terminated) * np.max(self.q_values[next_obs])

        # estimate current reward using bellman equation
        est_reward = reward + self.discount_factor * future_reward

        # difference of estimated reward and learned reward
        return est_reward - self.q_values[obs][action]

    def update(
        self,
        obs: tuple[int, int, bool],
        action: int,
        error: float,
    ) -> None:
        """update q-value based on error"""
        self.q_values[obs][action] = self.q_values[obs][action] + self.lr * error

    def decay_epsilon(self):
        """reduce exploration rate after each episode"""
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)


def train(
    agent: BlackjackAgent,
    env: gym.Env,
    run: trackio.Run,
    n_episodes: int = 100_000,
    recording_interval: int = 1000,
) -> trackio.Run:
    """
    Returns: A completed `trackio.Run`
    """
    from tqdm import tqdm
    from gymnasium.wrappers import RecordVideo

    run = trackio.init(project=run.project, name=run.name, resume="allow")

    with RecordVideo(
        env,
        video_folder=str(VIDEO_DIR),
        name_prefix="train",
        episode_trigger=lambda x: x % recording_interval == 0,
    ) as wenv:
        for episode in tqdm(range(n_episodes)):
            # start new hand
            obs, info = wenv.reset()
            done = False

            # play one hand to completion
            while not done:
                action = agent.get_action(obs)

                next_obs, reward, terminated, truncated, info = wenv.step(action)

                error = agent.get_error(obs, action, reward, terminated, next_obs)

                agent.update(obs, action, error)

                # experiment tracking
                run.log({"train_error": error, "train_abs_error": abs(error)})
                if einfo := info.get("episode"):
                    run.log(
                        {
                            "train_reward": einfo["r"],
                            "train_length": einfo["l"],
                            "train_duration": einfo["t"],
                        }
                    )

                done = terminated or truncated
                obs = next_obs

            # reduce exploration rate
            agent.decay_epsilon()

            # upload video
            _ = wenv.reset()  # video files are written on reset
            if episode % recording_interval == 0:
                video_path = VIDEO_DIR / f"train-episode-{episode}.mp4"
                if not video_path.exists():
                    raise FileNotFoundError(f"video does not exist: {video_path}")

                trackio.log(
                    {
                        "train_video": trackio.Video(
                            video_path, caption=f"episode {episode}"
                        )
                    }
                )

    # delete videos folder
    shutil.rmtree(VIDEO_DIR)

    run.finish()
    return run


def eval(
    agent: BlackjackAgent, env: gym.Env, run: trackio.Run, n_episodes: int = 1000
) -> trackio.Run:
    """Test agent performance without learning or exploration."""
    from gymnasium.wrappers import RecordVideo

    # disable exploration
    prev_epsilon = agent.epsilon
    agent.epsilon = 0.0  # pure exploitation

    run = trackio.init(project=run.project, name=run.name, resume="must")

    with RecordVideo(
        env,
        video_folder="videos/blackjack",
        name_prefix="eval",
        episode_trigger=lambda x: True,  # record every episode
    ) as wenv:
        for episode in range(n_episodes):
            obs, info = wenv.reset()
            done = False

            while not done:
                action = agent.get_action(obs)
                obs, _reward, terminated, truncated, info = wenv.step(action)
                done = terminated or truncated

            # experiment tracking
            if einfo := info.get("episode"):
                run.log(
                    {
                        "eval_reward": einfo["r"],
                        "eval_length": einfo["l"],
                        "eval_duration": einfo["t"],
                    }
                )

            # upload video
            _ = wenv.reset()  # video files are written on reset
            video_path = VIDEO_DIR / f"eval-episode-{episode}.mp4"
            if not video_path.exists():
                raise FileNotFoundError(f"video does not exist: {video_path}")

            trackio.log(
                {"eval_video": trackio.Video(video_path, caption=f"episode {episode}")}
            )

    # restore epsilon
    agent.epsilon = prev_epsilon

    # delete videos folder
    shutil.rmtree(VIDEO_DIR)

    run.finish()
    return run
