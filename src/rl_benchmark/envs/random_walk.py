from enum import IntEnum
import numpy as np

class Action(IntEnum):
    LEFT = 0
    RIGHT = 1
    
class RandomWalkEnv:
    
    def __init__(self, num_states=5):
        if num_states < 1:
            raise ValueError("Number of states must be at least 1.")
        
        self.num_states = num_states
        self.left_terminal = 0
        self.right_terminal = num_states + 1
        
        self.start_state = (self.num_states + 1) // 2
        
        self.state =  self.start_state
        self.terminated = False
        
    def reset(self):
        self.state = self.start_state
        self.terminated = False
        return self.state,{}
    
    def step(self, action:int) -> tuple[int, float,bool, bool, dict]:
        if self.terminated:
            raise RuntimeError("Cannot step in a terminated environment. Please reset the environment.")
        
        action = Action(action)
        if action == Action.LEFT:
            self.state -= 1
        else:
            self.state += 1
            
        self.terminated = self.state in [self.left_terminal, self.right_terminal]
        
        reward = float(self.state == self.right_terminal)
        
        return self.state, reward, self.terminated, False, {}
    
    @property
    def uniform_policy_true_values(self) -> np.ndarray:
        values = np.arange(
            self.num_states + 2,
            dtype=np.float64
        )/(self.num_states + 1)
        values[0] = 0.0
        values[-1] = 0.0
        return values