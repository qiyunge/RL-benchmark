from rl_benchmark.contracts import (
    Environment,
    Policy,
    Transition,
    Episode,
)

def iter_transitions(env: Environment, policy: Policy, *, seed: int | None = None):
    
       
    state, _ = env.reset()
    
    while True:
        action = policy.sample(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        
        transition = Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            terminated=terminated,
            truncated=truncated
        )
        
        yield transition
        
        if transition.done:
            break
        
        state = next_state
    

def collect_episode(env: Environment, policy: Policy) -> Episode:
    
    transitions = list(iter_transitions(env, policy))
        
    return Episode(transitions=tuple(transitions))