import numpy as np

class RandomPolicy:
    def __init__(self, num_actions:int =2, seed:int | None = None):
        if num_actions < 1:
            raise ValueError("num_actions must be at least 1")
        self.num_actions = num_actions
        self.rng = np.random.default_rng(seed)
        
    def sample(self, state:int) -> int:
        return int(self.rng.integers(self.num_actions))
    
    def probability(self, state:int) ->np.ndarray:
        return np.full(
            self.num_actions,
            1.0 / self.num_actions,
            dtype=np.float64
        )
        
    