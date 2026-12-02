import numpy as np
from numpy.typing import ArrayLike

class StateDiscretizer:
    def __init__(self, 
                 low: ArrayLike, 
                 high: ArrayLike, 
                 bins: tuple[int, ...]):
        
        self.bins = bins
        self.boundaries = [np.linspace(lo, hi, n + 1)[1:-1] for lo,hi,n in zip(low, high, bins, strict=True) ]
        
    @property
    def num_states(self) -> int:
        return np.prod(self.bins)
    
    def encode(self, state: ArrayLike) -> int:
        indices = tuple(np.digitize(s, b) for s, b in zip(state, self.boundaries, strict=True))
        return int(np.ravel_multi_index(indices, self.bins))    
    