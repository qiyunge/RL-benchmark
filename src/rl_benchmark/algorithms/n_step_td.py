import numpy as np
from collections import deque
from rl_benchmark.contracts import Transition

class NStepTDPrediction:
    def __init__(self, 
                 num_states: int,
                 n: int,
                 gamma: float = 1.0,
                 alpha: float = 0.1,
                 initial_value: float = 0.5):
        
        if n < 1:
            raise ValueError("n must be at least 1.")
        self.n = n
        self.gamma = gamma
        self.alpha = alpha
        self.values = np.full(num_states, initial_value, dtype=np.float64)
        self.buffer:deque[Transition] = deque()
        
    def update(self, transition: Transition):
        self.buffer.append(transition)
        
        if len(self.buffer) >= self.n:
            self._update_n_step_return()
            
        if transition.done:
            while self.buffer:
                self._update_n_step_return()
                
    def _update_n_step_return(self):
        target = 0.0
        discount = 1.0
        
        for transition in self.buffer:
            target += discount * transition.reward
            discount *= self.gamma
            
        last = self.buffer[-1]
        if not last.terminated:
            target += discount * self.values[int(last.next_state)]
            
        first = self.buffer.popleft()
        state = first.state
        
        td_error = target - self.values[int(state)]
        self.values[int(state)] += self.alpha * td_error
            
            
      