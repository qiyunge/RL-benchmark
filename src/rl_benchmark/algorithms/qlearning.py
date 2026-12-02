import numpy as np

class QLearningControl:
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
               terminated:bool):
        
        target = reward
        if not terminated:
            target += self.gamma * max(self.q_values[next_state, :])
            
        td_error = target - self.q_values[state, action]
        self.q_values[state, action] += self.alpha * td_error
        return float(td_error)
        