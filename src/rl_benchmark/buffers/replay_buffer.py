from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

@dataclass(frozen=True,slots=True)
class Transition:
    state: NDArray[np.float32]
    action: int
    reward: float
    next_state: NDArray[np.float32]
    terminated: bool
    
@dataclass(frozen=True,slots=True)
class TransitionBatch:
    states: NDArray[np.float32]
    actions: NDArray[np.int64]
    rewards: NDArray[np.float32]
    next_states: NDArray[np.float32]
    terminateds: NDArray[np.bool_]
    
class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        state_dim: int,
        seed: int = 42
    ):
        self.capacity = capacity
        self.pos = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)
        
        self.states = np.empty((capacity, state_dim), dtype=np.float32)
        self.next_states = np.empty_like(self.states, dtype=np.float32)
        self.actions = np.empty((capacity,), dtype=np.int64)
        self.rewards = np.empty((capacity,), dtype=np.float32)
        self.terminateds = np.empty((capacity,), dtype=np.bool_)
        
    def __len__(self) -> int:
        return self.size
    
    def push(self, transition:Transition):
        i =  self.pos
        
        self.states[i] = transition.state
        self.actions[i] = transition.action
        self.rewards[i] = transition.reward
        self.next_states[i] = transition.next_state
        self.terminateds[i] = transition.terminated
        
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        
    def sample(self, batch_size:int) -> TransitionBatch:
        indices =  self.rng.choice(self.size, size=batch_size, replace=False)
        return TransitionBatch(
            states=self.states[indices],
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            next_states=self.next_states[indices],
            terminateds=self.terminateds[indices]
        )