def train_episode(env, agent, policy, discretizer, seed=None):
    observation,info = env.reset(seed=seed)
    
    state = discretizer.encode(observation)
    total_reward = 0.0
    
    while True:
        action = policy.sample(agent.q_values[state])

        obs, reward, terminated, truncated, info = env.step(action)
        next_state = discretizer.encode(obs)
      
        agent.update(state, action, reward, next_state, terminated)
        total_reward += reward
        
        if terminated or truncated:
            break
        
        state = next_state
       
        
    return total_reward