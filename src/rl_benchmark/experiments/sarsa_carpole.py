import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from rl_benchmark.algorithms.sarsa import SARSAControl
from rl_benchmark.policies.epsilon_greedy import EpsilonGreedyPolicy
from rl_benchmark.representations.discretizer import StateDiscretizer
from rl_benchmark.training.sarsa import train_episode
env = gym.make("CartPole-v1", render_mode="rgb_array")

discretizer = StateDiscretizer(
    low =( -2.4, -3.0, -0.20944,-3.5),
    high=(2.4, 3.0, 0.20944, 3.5),
    bins=(6,6,6,6))

agent = SARSAControl(
    num_states=discretizer.num_states,
    num_actions=env.action_space.n,
    alpha=0.1,
    gamma=0.99)

policy = EpsilonGreedyPolicy(
    q_values=agent.q_values,
    epsilon=0.1,
    seed=42)

episode_rewards = []
for episode in range(1000):
    total_reward = train_episode(env,agent,policy,discretizer, seed = 42 if episode == 0 else None)
    episode_rewards.append(total_reward)
    
env.close()

def main():
    window = 100
    moving_average = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')

    plt.plot(
        episode_rewards,
        alpha=0.2,
        label="Episode Reward"
    )

    plt.plot(
        np.arange(window-1, len(episode_rewards)),
        moving_average,
        alpha=0.5,
        label=f"{window}-Episode Moving Average",
        color="orange"
    )

    plt.title("SARSA on CartPole-v1")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.grid(alpha=0.3)
    output = Path("output")
    output.mkdir(exist_ok=True, parents=True)
    plt.savefig(output / "sarsa_cartpole.png", dpi=300)