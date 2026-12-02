import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import trange
from pathlib import Path

from rl_benchmark.algorithms.dqn import DQNAgent
from rl_benchmark.buffers.replay_buffer import ReplayBuffer
from rl_benchmark.policies.epsilon_greedy import EpsilonGreedyPolicy
from rl_benchmark.training.dqn import train_episode


def main() -> None:
    seed = 42
    num_episodes = 500
    batch_size = 64
    window = 100

    torch.manual_seed(seed)

    env = gym.make("CartPole-v1")
    env.reset(seed=seed)

    state_dim = env.observation_space.shape[0]
    num_actions = env.action_space.n

    policy = EpsilonGreedyPolicy(
        epsilon=1.0,
        seed=seed,
    )
    double_dqn = True

    agent = DQNAgent(
        state_dim=state_dim,
        num_actions=num_actions,
        hidden_dim=128,
        policy=policy,
        lr=1e-3,
        gamma=0.99,
        device="cpu",
        seed=seed,
        double_dqn=True,
    )

    buffer = ReplayBuffer(
        capacity=50_000,
        state_dim=state_dim,
        seed=seed,
    )

    episode_rewards: list[float] = []

    progress = trange(num_episodes, desc="DQN Training")

    try:
        for episode in progress:
            reward = train_episode(
                env=env,
                agent=agent,
                buffer=buffer,
                batch_size=batch_size,
                learning_starts=1000,
                target_update_freq=500,
            )

            episode_rewards.append(reward)

            if len(buffer) >= 1000:
                policy.epsilon = max(
                    0.05,
                    policy.epsilon * 0.99,
                )

            avg_reward = np.mean(
                episode_rewards[-window:]
            )

            progress.set_postfix(
                reward=f"{reward:.0f}",
                avg_reward=f"{avg_reward:.2f}",
                epsilon=f"{policy.epsilon:.3f}",
                buffer_size=len(buffer),
            )

    finally:
        env.close()

    # Visualization
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        episode_rewards,
        alpha=0.2,
        label="Episode Reward",
    )

    if len(episode_rewards) >= window:
        moving_avg = np.convolve(
            episode_rewards,
            np.ones(window) / window,
            mode="valid",
        )

        ax.plot(
            np.arange(window - 1, len(episode_rewards)),
            moving_avg,
            label=f"{window}-Episode Moving Average",
        )

    ax.set_title("DQN on CartPole-v1")
    if double_dqn:
        ax.set_title("Double DQN on CartPole-v1")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    fig.savefig(output_dir /"dqn_cartpole.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()