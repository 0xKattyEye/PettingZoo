import numpy as np
import pygame
import pytest

from pettingzoo import make
from pettingzoo.classic.rps.rps import env, parallel_env, raw_env
from pettingzoo.test import api_test, parallel_api_test


@pytest.mark.parametrize("moves", [(3, 0), (4, 0), (0, 3), (0, 4)])
def test_spock_and_lizard_history_columns(moves):
    env = make(
        "aec",
        "classic/rps-v2",
        num_actions=5,
        render_mode="rgb_array",
        screen_height=504,
    )
    try:
        env.reset()
        empty = env.render()
        for move in moves:
            env.step(move)
        frame = env.render()

        # The current moves occupy the top quarter. Each player should also
        # have a move in their own half of the history below it.
        start = frame.shape[0] // 4
        left, right = np.hsplit(frame[start:] != empty[start:], 2)
        assert left.any()
        assert right.any()
    finally:
        env.close()


def test_rps_max_cycles_none_runs_indefinitely_aec():
    environment = env(max_cycles=None)
    try:
        environment.reset(seed=0)
        for step_idx in range(40):
            assert environment.agents == ["player_0", "player_1"]
            assert environment.truncations == {"player_0": False, "player_1": False}
            action = step_idx % 3 if environment.agent_selection == "player_0" else 0
            environment.step(action)
        assert not any(environment.truncations.values())
        assert not any(environment.terminations.values())
    finally:
        environment.close()


def test_rps_max_cycles_none_runs_indefinitely_parallel():
    environment = parallel_env(max_cycles=None)
    try:
        environment.reset(seed=0)
        for step_idx in range(25):
            _, _, terminations, truncations, _ = environment.step(
                {"player_0": step_idx % 3, "player_1": (step_idx + 1) % 3}
            )
            assert terminations == {"player_0": False, "player_1": False}
            assert truncations == {"player_0": False, "player_1": False}
    finally:
        environment.close()

    aec_env = env(max_cycles=None)
    try:
        api_test(aec_env, num_cycles=10)
    finally:
        aec_env.close()

    par_env = parallel_env(max_cycles=None)
    try:
        parallel_api_test(par_env, num_cycles=10)
    finally:
        par_env.close()


@pytest.mark.parametrize("render_mode", [None, "rgb_array"])
def test_rps_screen_height_none(render_mode):
    environment = env(render_mode=render_mode, screen_height=None)
    try:
        environment.reset(seed=0)
        environment.step(0)
        environment.step(1)
        if render_mode is None:
            with pytest.warns(UserWarning, match="render method"):
                frame = environment.render()
        else:
            frame = environment.render()
        if render_mode == "rgb_array":
            assert isinstance(frame, np.ndarray)
            assert frame.shape == (800, int(800 * 5 / 14), 3)
        else:
            assert frame is None
    finally:
        environment.close()


def test_rps_num_actions_none_defaults_to_three():
    environment = raw_env(num_actions=None)
    try:
        assert environment.action_space("player_0").n == 3
        assert environment.observation_space("player_0").n == 4
        environment.reset(seed=0)
        environment.step(0)
        environment.step(2)
        assert environment.rewards == {"player_0": 1, "player_1": -1}
    finally:
        environment.close()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_actions": True}, "integer"),
        ({"max_cycles": True}, "integer or None"),
        ({"max_cycles": 1.5}, "integer or None"),
    ],
)
def test_rps_invalid_init_args(kwargs, match):
    with pytest.raises(AssertionError, match=match):
        raw_env(**kwargs)


def test_rps_no_surface_allocated_when_not_rendering():
    pygame.quit()
    environment = env(render_mode=None)
    try:
        environment.reset(seed=0)
        assert environment.unwrapped.screen is None
        assert not pygame.display.get_init()
        assert not pygame.font.get_init()
    finally:
        environment.close()
