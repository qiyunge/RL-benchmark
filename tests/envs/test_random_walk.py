import pytest

from rl_benchmark.envs.random_walk import (RandomWalkEnv, Action)

def test_reset():
    env = RandomWalkEnv()
    state, info = env.reset()
    assert state == 3
    assert info == {}
    assert not env.terminated
    
@pytest.mark.parametrize(
    "action,expected_state",
    [
        (Action.LEFT, 2),
        (Action.RIGHT, 4),
    ]
)
def test_step(action, expected_state):
    env = RandomWalkEnv()
    env.reset()
    state, reward, terminated, truncated, info = env.step(action)
    assert state == expected_state
    assert reward == 0
    assert not terminated
    assert not truncated
    assert info == {}
    
@pytest.mark.parametrize(
    "action, expected_state, expected_reward",
    [
        (Action.LEFT, 0, 0.0),
        (Action.RIGHT, 6, 1.0),
    ]
)
def test_terminal_state(
    action,
    expected_state,
    expected_reward
):
    env = RandomWalkEnv()
    env.reset()
    
    for _ in range(3):
        state, reward, terminated, truncated, info = env.step(action)
    assert state == expected_state
    assert reward == expected_reward
    assert terminated
    assert not truncated