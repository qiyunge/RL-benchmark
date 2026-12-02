import numpy as np

class SARSAControl:
    def __init__(self, 
                 num_states: int,
                 num_actions: int,
                 alpha: float = 0.1,
                 gamma: float = 0.99):
        self.alpha = alpha
        self.gamma = gamma
        self.q_values = np.zeros((num_states, num_actions), dtype=np.float64)
        
        
    def update(self,
               state:int,
               action:int,
               reward:float,
               next_state:int,
               next_action:int|None,
               terminated:bool):
        
        target = reward
        if not terminated:
            if next_action is  None:
                raise ValueError("next_action must be provided if the episode is not terminated")
            target += self.gamma * self.q_values[next_state, next_action]
            
        td_error = target - self.q_values[state, action]
        self.q_values[state, action] += self.alpha * td_error
        return float(td_error)
        