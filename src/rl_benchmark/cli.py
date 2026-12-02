from rl_benchmark.experiments import mc_random_walk, nstep_random_walk, td0_random_walk
from rl_benchmark.experiments.sarsa_carpole import main as sarsa_carpole_main
def main():
    mc_random_walk.main()
    td0_random_walk.main()
    nstep_random_walk.main()
    
    
def run():
    sarsa_carpole_main()