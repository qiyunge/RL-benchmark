
from dataclasses import dataclass
import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt

from rl_benchmark.algorithms.n_step_td import NStepTDPrediction
from rl_benchmark.algorithms.temporal_difference import TD0Prediction
from rl_benchmark.envs.random_walk import RandomWalkEnv
from rl_benchmark.evaluation.metrics import rmse
from rl_benchmark.policies.random import RandomPolicy
from rl_benchmark.sampling.collector import iter_transitions

num_episodes = 10000

@dataclass(frozen=True)
class PredictionResult:
    values: np.ndarray[np.float64]
    errors: np.ndarray[np.float64]
    alpha: float
    n: int
    
def main() -> None:
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
   
    alphas = [0.01,  0.2]
    ns = [1, 3, 5]
    results = [
        run_one(alpha, num_episodes=num_episodes, n=n)
        for alpha in alphas for n in ns
    ]

    true_values = RandomWalkEnv().uniform_policy_true_values

    plot_rmse(results, output_dir)

    plot_estimated_values(
        results,
        true_values,
        output_dir,
    )

    for result in results:
        tail = result.errors[-500:]

        print(
            f"alpha={result.alpha:.2f} | "
            f"mean_rmse={tail.mean():.4f} | "
            f"std_rmse={tail.std():.4f} | "
            f"final_rmse={result.errors[-1]:.4f}"
        )


if __name__ == "__main__":
    main()

def plot_rmse(results: PredictionResult,output_dir: Path ):
    fig,ax = plt.subplots(figsize=(8,6))
    
    for result in results:
        ax.plot(result.errors, label=f"n={result.n}, alpha={result.alpha}", alpha=0.7)
        
    ax.set_xlabel("Episodes")
    ax.set_ylabel("RMSE")
    ax.set_title("n-step Prediction on Random Walk")
    ax.legend()
    ax.grid(alpha=0.3)
    
    fig.savefig(
        f"{output_dir}/nstep_random_walk_rmse.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
        
def plot_estimated_values(
    results: list[PredictionResult],
    true_values: np.ndarray[np.float64],
    output_dir: Path ,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))

    states = np.arange(1, len(true_values) - 1)

    for result in results:
        ax.plot(
            states,
            result.values[1:-1],
            label=f"n={result.n}, α = {result.alpha}",
            marker="o",
        )

    ax.plot(
        states,
        true_values[1:-1],
        label="True Values",
        marker="x",
        linestyle="--",
        color="black",
        linewidth=2,
    )

    ax.set_xlabel("State")
    ax.set_ylabel("State Value")
    ax.set_title("n-step Estimated Values")
    ax.set_xticks(states)

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "nstep_random_walk_values.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)    
        
    
def run_one(alpha: float,  num_episodes: int = 2000, n: int = 3) -> PredictionResult:
    """
    Run a single experiment with the given alpha and number of episodes.
    """
    env = RandomWalkEnv()
    policy = RandomPolicy()
    td = NStepTDPrediction(
        num_states= len(env.uniform_policy_true_values),
        n =3,
        gamma=1.0,
        alpha=alpha,
        initial_value=0.5
    )
    
    td.values[0] = 0.0
    td.values[-1] = 1.0
    
    errors = [rmse(td.values[1:-1], env.uniform_policy_true_values[1:-1])]
    
    for episode_idx in range(num_episodes):
        for transition in iter_transitions(env, policy,seed =42 if episode_idx == 0 else None):
            td.update(transition)
            
        error = rmse(td.values[1:-1], env.uniform_policy_true_values[1:-1])
        errors.append(error)
        
    return PredictionResult(values=td.values.copy(), errors=np.array(errors,dtype=np.float64), alpha=alpha,n=n)
    