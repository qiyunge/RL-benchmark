import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, 
                 state_dim: int, 
                 num_actions: int, 
                 hidden_dim: int = 128):
        super(QNetwork, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions)
        )
        
    def forward(self, states:torch.Tensor) -> torch.Tensor:
        return self.layers(states)
    
    