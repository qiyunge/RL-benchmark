import torch
import numpy as np
from torch import nn
from rl_benchmark.buffers.replay_buffer import TransitionBatch
from rl_benchmark.networks.qnetwork import QNetwork
from rl_benchmark.policies.epsilon_greedy import EpsilonGreedyPolicy
class DQNAgent:
    def __init__(
        self, 
        state_dim: int,
        num_actions: int,
        policy:EpsilonGreedyPolicy,
        double_dqn: bool = False,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        device:str = "cpu",
        seed:int = 42):
        
        self.device = torch.device(device)
        self.gamma = gamma
        self.double_dqn = double_dqn
        self.policy = policy
        self.num_actions = num_actions
        self.rng = np.random.default_rng(seed)
        
        self.global_step = 0
        self.training_step = 0
        
        self.online_network = QNetwork(state_dim, num_actions, hidden_dim).to(self.device)
        
        self.target_network = QNetwork(state_dim, num_actions, hidden_dim).to(self.device)
        
        self.sync_target_network()
        
        self.target_network.requires_grad_(False)
        self.target_network.eval()
        
        self.optimizer = torch.optim.Adam(self.online_network.parameters(), lr=lr)
        
        self.criterion = nn.SmoothL1Loss()
        
    def sync_target_network(self):
        self.target_network.load_state_dict(self.online_network.state_dict())
    
    @torch.no_grad()    
    def select_action(self, state:np.ndarray) -> int:
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_values = self.online_network(state_tensor)
        q_values = q_values.squeeze(0).cpu().numpy()
        
        return self.policy.sample(q_values)
        
    def train_step(self, batch:TransitionBatch) -> float:
        states = torch.as_tensor(batch.states, dtype=torch.float32, device=self.device)
        
        actions = torch.as_tensor(batch.actions, dtype=torch.int64, device=self.device)
        
        rewards = torch.as_tensor(batch.rewards, dtype=torch.float32, device=self.device)
        
        next_states = torch.as_tensor(batch.next_states, dtype=torch.float32, device=self.device)
        
        terminateds = torch.as_tensor(batch.terminateds, dtype=torch.bool, device=self.device)
        
        q_values = self.online_network(states)
        q_selected = q_values.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        
        targets = self.compute_td_target(next_states, rewards, terminateds)   
        loss = self.criterion(q_selected, targets)
        
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_network.parameters(), max_norm=10.0)
        
        self.optimizer.step()
        
        return loss.item()
    
    @torch.no_grad()
    def compute_td_target(self,
                          next_states:torch.Tensor,
                          rewards:torch.Tensor,
                          terminateds:torch.Tensor) -> torch.Tensor:
        
        next_q_values = self.target_network(next_states)
        if self.double_dqn:
            next_actions = self.online_network(next_states).argmax(dim=1, keepdim=True)
            
            next_q = next_q_values.gather(1, next_actions).squeeze(-1)
            
        else:
            next_q = next_q_values.max(dim=1).values
            
        return rewards + self.gamma * next_q * (~terminateds).float()