from rl_benchmark.algorithms.dqn import DQNAgent
from rl_benchmark.buffers.replay_buffer import ReplayBuffer
from rl_benchmark.buffers.replay_buffer import Transition

def train_episode(env, 
                  agent:DQNAgent, 
                  buffer:ReplayBuffer,
                  batch_size:int = 64,
                  learning_starts:int = 1000,
                  target_update_freq:int = 500,
):
    state, info = env.reset()
    total_reward = 0.0
    
    while True:
        action = agent.select_action(state)
        
        next_state, reward, terminated, truncated, info = env.step(action)
        
        buffer.push(Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            terminated=terminated
        ))
        
        agent.global_step += 1
        
        if len(buffer) >= max(learning_starts, batch_size):
            batch = buffer.sample(batch_size)
            
            agent.train_step(batch)
            agent.training_step += 1
            
            if agent.training_step % target_update_freq == 0:
                agent.sync_target_network()
                
        total_reward += reward
        state = next_state
        if terminated or truncated:
            break
        
    return total_reward