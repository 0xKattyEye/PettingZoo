from __future__ import annotations

import numpy as np
import pytest
from gymnasium.spaces import Box, Sequence

from pettingzoo import make
from pettingzoo.butterfly.knights_archers_zombies.knights_archers_zombies import (
    env,
    parallel_env,
)


@pytest.mark.parametrize(
    "obs_method",
    ["vector", "vector-masked", "vector-sequence", "image"],
)
@pytest.mark.parametrize("factory", [env, parallel_env], ids=["aec", "parallel"])
def test_kaz_observation_spaces_are_isolated_per_agent(obs_method, factory):
    environment = factory(
        num_archers=2,
        num_knights=2,
        obs_method=obs_method,
        max_cycles=20,
    )
    try:
        spaces = {
            agent: environment.observation_space(agent)
            for agent in environment.possible_agents
        }
        agents = list(environment.possible_agents)

        for i, agent_a in enumerate(agents):
            for agent_b in agents[i + 1 :]:
                assert spaces[agent_a] == spaces[agent_b]
                assert spaces[agent_a] is not spaces[agent_b]
                if obs_method == "vector-sequence":
                    assert isinstance(spaces[agent_a], Sequence)
                    assert isinstance(spaces[agent_b], Sequence)
                    assert isinstance(spaces[agent_a].feature_space, Box)
                    assert isinstance(spaces[agent_b].feature_space, Box)
                    assert (
                        spaces[agent_a].feature_space
                        is not spaces[agent_b].feature_space
                    )
                else:
                    assert isinstance(spaces[agent_a], Box)

        # Seeding one agent's observation space must not disturb another agent's RNG.
        spaces["archer_0"].seed(101)
        expected_next = spaces["archer_0"].sample()
        spaces["archer_0"].seed(101)
        spaces["archer_1"].seed(202)
        actual_next = spaces["archer_0"].sample()

        np.testing.assert_array_equal(actual_next, expected_next)
    finally:
        environment.close()


@pytest.mark.parametrize(
    "obs_method",
    ["vector", "vector-masked", "vector-sequence", "image"],
)
def test_kaz_make_observation_spaces_isolated_and_stable(obs_method):
    environment = make(
        "aec", "butterfly/knights_archers_zombies-v12", obs_method=obs_method
    )
    try:
        environment.reset(seed=0)
        s0_before = environment.observation_space("archer_0")
        s1_before = environment.observation_space("knight_0")
        assert s0_before is not s1_before
        assert environment.observation_space("archer_0") is s0_before
        assert environment.observation_space("knight_0") is s1_before
    finally:
        environment.close()
