import numpy as np

from rl_benchmark.contracts import Episode

def compute_returns(episode: Episode, gamma: float = 1.0) -> np.ndarray:
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in the range [0, 1]")
    
    returns = np.zeros(len(episode), dtype=np.float64)
    
    g = 0.0
    
    for t in reversed(range(len(episode))):
        g = episode.transitions[t].reward + gamma * g
        returns[t] = g
        
    return returns
