import numpy as np
from numpy.typing import NDArray

class EpsilonGreedyPolicy:
    def __init__(self,
                 q_values: NDArray[np.float64],
                 epsilon: float = 0.1,
                 seed: int | None = None):
        if epsilon < 0 or epsilon > 1:
            raise ValueError("Epsilon must be between 0 and 1")
        
        self.q_values = q_values
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        

    def sample(self, state: int) -> int:
        action_values = self.q_values[state]
        if self.rng.random() < self.epsilon:
            return self.rng.integers(len(action_values))
        
        best_actions = np.flatnonzero(action_values == action_values.max())
        
        return int(self.rng.choice(best_actions))