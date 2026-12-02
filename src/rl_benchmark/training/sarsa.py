def train_episode(env, agent, policy, discretizer, seed=None):
    observation,info = env.reset(seed=seed)
    
    state = discretizer.encode(observation)
    action = policy.sample(agent.q_values[state])
    total_reward = 0.0
    
    while True:
        obs, reward, terminated, truncated, info = env.step(action)
        next_state = discretizer.encode(obs)
        next_action = None if terminated else policy.sample(agent.q_values[next_state])
        
        agent.update(state, action, reward, next_state, next_action, terminated)
        total_reward += reward
        
        if terminated or truncated:
            break
        
        state = next_state
        action = next_action
        
    return total_reward