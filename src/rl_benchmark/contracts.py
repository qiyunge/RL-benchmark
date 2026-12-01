from dataclasses import dataclass
from typing import Protocol
import numpy as np

type State = int | np.ndarray
type Action = int

@dataclass(frozen=True,slots=True)
class Transition:
    state: State
    action: Action
    reward: float
    next_state: State
    terminated: bool
    truncated: bool
    
    @property
    def done(self) -> bool:
        return self.terminated or self.truncated
    
@dataclass(frozen=True,slots=True)
class Episode:
    transitions: tuple[Transition,...]
    
    def __len__(self) -> int:
        return len(self.transitions)
    

    @property
    def total_reward(self) -> float:
        return sum(t.reward for t in self.transitions)
    
    @property
    def terminated(self) -> bool:
        return bool(self.transitions) and self.transitions[-1].terminated
    
    @property
    def truncated(self) -> bool:
        return bool(self.transitions) and self.transitions[-1].truncated
    
class Environment(Protocol):
    def reset(self) -> tuple[State, dict]:
        ...
    
    def step(self, action: Action) -> tuple[State, float, bool, bool, dict]:
        ... 
    
class Policy(Protocol):
    def sample(self, state: State) -> Action:
        ...
    