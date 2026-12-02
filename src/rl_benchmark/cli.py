from rl_benchmark.experiments import mc_random_walk, nstep_random_walk, td0_random_walk
from rl_benchmark.experiments.sarsa_carpole import main as sarsa_carpole_main
from rl_benchmark.experiments.qlearning_carpole import main as qlearning_carpole_main
from rl_benchmark.experiments.dqn_carpole import main as dqn_carpole_main
def main():
    mc_random_walk.main()
    td0_random_walk.main()
    nstep_random_walk.main()
    
    
def run():
    sarsa_carpole_main()
    qlearning_carpole_main()
    dqn_carpole_main()
    