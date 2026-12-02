import numpy as np
from numpy.typing import NDArray

class EpsilonGreedyPolicy:
    def __init__(self,
                 epsilon: float = 0.1,
                 seed: int | None = None):
        if epsilon < 0 or epsilon > 1:
            raise ValueError("Epsilon must be between 0 and 1")
       
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        

    def sample(self, action_values:np.ndarray) -> int:
       
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(action_values)))
        
        best_actions = np.flatnonzero(action_values == action_values.max())
        
        return int(self.rng.choice(best_actions))