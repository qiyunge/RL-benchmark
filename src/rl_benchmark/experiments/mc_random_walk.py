import matplotlib.pyplot as plt

from rl_benchmark.envs.random_walk import RandomWalkEnv
from rl_benchmark.policies.random import RandomPolicy
from rl_benchmark.algorithms.monte_carlo import MonteCarloPrediction, VisitMode
from rl_benchmark.sampling.collector import collect_episode
from rl_benchmark.evaluation.metrics import rmse

output_dir = "output"

def main():
    env = RandomWalkEnv()
    policy = RandomPolicy()
    mc = MonteCarloPrediction(
        num_states=env.num_states,
        gamma=1.0,
        alpha=None,
        visit_mode=VisitMode.EVERY_VISIT
    )
    
    true_values = env.uniform_policy_true_values
    errors = []
    errors.append(rmse(mc.values[1:-1], true_values[1:-1]))
    
    for _ in range(2000):
        episode = collect_episode(env, policy)
        mc.update(episode)
        
        error = rmse(mc.values[1:-1], true_values[1:-1])
        errors.append(error)
     
    plt.plot(errors, label="First-Visit MC")
    plt.xlabel("Episodes")
    plt.ylabel("RMSE")
    plt.title("Monte Carlo Prediction on Random Walk")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        f"{output_dir}/mc_random_walk_rmse.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    
    plt.plot( 
        mc.values[1:-1],
        label="Estimated",
        marker="o",
    )
    plt.plot(
        true_values[1:-1],
        label="True",
        marker="x",
    )
    
    plt.title("Monte Carlo Prediction on Random Walk")
    plt.legend()
    
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        f"{output_dir}/mc_random_walk_values.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    
if __name__ == "__main__":
    main()