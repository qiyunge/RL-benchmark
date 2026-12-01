

from enum import StrEnum
import numpy as np
from rl_benchmark.algorithms.returns import compute_returns
from rl_benchmark.contracts import Episode

class VisitMode(StrEnum):
    FIRST_VISIT = "first_visit"
    EVERY_VISIT = "every_visit"
    
class MonteCarloPrediction:
    def __init__(self,
                 num_states:int,
                 gamma:float = 1.0,
                 alpha:float  | None = None,
                 init_value:float = 0.5,
                 visit_mode:VisitMode = VisitMode.EVERY_VISIT)-> None:
        
        if num_states < 1:
            raise ValueError("num_states must be at least 1")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in the range [0, 1]")
        if alpha is not None and not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in the range (0, 1]")
        
        self.gamma = gamma
        self.alpha = alpha
        self.visit_mode = visit_mode
        
        self.values = np.full(num_states +2,
                              init_value,
                              dtype=np.float64)
        
        self.visit_counts = np.zeros(
            num_states + 2,
            dtype=np.int64
        )
        
        self.values[0] = 0.0
        self.values[-1] = 0.0
        
    def update(self, episode: "Episode") -> None:
            if not episode.terminated:
                raise ValueError("Episode must be terminated to update values.")
            
            returns = compute_returns(episode, self.gamma)
            visited: set[int] = set()
            
            for transition, g in zip(episode.transitions, returns, strict=True):
                
                state = transition.state
                
                if not isinstance(state, int):
                    raise TypeError(f"State must be an integer, got {type(state)}")
                
                if self.visit_mode == VisitMode.FIRST_VISIT and state in visited:
                    if state in visited:
                        continue
                    visited.add(state)
                
                self.visit_counts[state] += 1
                
                alpha = self.alpha if self.alpha is not None else 1.0 / self.visit_counts[state]
                
                self.values[state] += alpha * (g - self.values[state])