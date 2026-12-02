import numpy as np

from rl_benchmark.contracts import Transition



class TD0Prediction:
    def __init__(self, 
                 num_states: int, 
                 gamma: float, 
                 alpha: float,
                 initial_value: float = 0.5):
        self.num_states = num_states
        self.gamma = gamma
        self.alpha = alpha
        self.values = np.full(num_states, initial_value,dtype=np.float64)
        

    def update(self, transition: Transition):
        state = int(transition.state)
        next_state = int(transition.next_state)
        next_value = 0.0 if transition.done  else self.values[next_state]
        
        td_target = transition.reward + self.gamma * next_value
        td_error = td_target - self.values[state]
        self.values[state] += self.alpha * td_error