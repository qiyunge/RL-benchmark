from rl_benchmark.contracts import State
from rl_benchmark.envs.random_walk import RandomWalkEnv
from rl_benchmark.sampling.collector import collect_episode


class AlwaysRightPolicy:

    def sample(self, state: State) -> int:
        return 1


def test_collect_episode():
    env = RandomWalkEnv()
    policy = AlwaysRightPolicy()

    episode = collect_episode(env, policy)

    assert len(episode) == 3
    assert episode.total_reward == 1.0
    assert episode.terminated
    assert not episode.truncated

    assert [
        t.state for t in episode.transitions
    ] == [3, 4, 5]

    assert [
        t.next_state for t in episode.transitions
    ] == [4, 5, 6]

    assert [
        t.reward for t in episode.transitions
    ] == [0.0, 0.0, 1.0]

    assert [
        t.done for t in episode.transitions
    ] == [False, False, True]