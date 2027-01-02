from __future__ import annotations

import warnings

import numpy as np
import pytest

from pettingzoo import make
from pettingzoo.test import api_test, seed_test


@pytest.mark.parametrize("num_players", [2, 3, 6])
def test_texas_holdem_no_limit_init_emits_no_precision_warnings(num_players):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        environment = make(
            "aec", "classic/texas_holdem_no_limit-v7", num_players=num_players
        )
    try:
        precision_warnings = [
            w for w in caught if "precision lowered" in str(w.message).lower()
        ]
        assert precision_warnings == []

        obs_space = environment.observation_space("player_0")["observation"]
        assert obs_space.dtype == np.float32
        assert obs_space.shape == (54,)
        np.testing.assert_array_equal(
            obs_space.low[:52], np.zeros(52, dtype=np.float32)
        )
        np.testing.assert_array_equal(obs_space.low[52:], np.zeros(2, dtype=np.float32))
        np.testing.assert_array_equal(
            obs_space.high[:52], np.ones(52, dtype=np.float32)
        )
        np.testing.assert_array_equal(
            obs_space.high[52:], np.array([100.0, 100.0], dtype=np.float32)
        )

        environment.reset(seed=7)
        obs = environment.last()[0]["observation"]
        assert obs.dtype == np.float32
        assert obs_space.contains(obs)
    finally:
        environment.close()


@pytest.mark.parametrize(
    "env_id",
    [
        "classic/texas_holdem_no_limit-v7",
        "classic/texas_holdem-v5",
        "classic/leduc_holdem-v5",
    ],
)
def test_rlcard_reset_accepts_numpy_integer_seed(env_id):
    env_int = make("aec", env_id)
    env_np = make("aec", env_id)
    try:
        env_int.reset(seed=42)
        env_np.reset(seed=np.int64(42))

        obs_int = env_int.last()[0]
        obs_np = env_np.last()[0]
        np.testing.assert_array_equal(obs_int["observation"], obs_np["observation"])
        np.testing.assert_array_equal(obs_int["action_mask"], obs_np["action_mask"])
    finally:
        env_int.close()
        env_np.close()


@pytest.mark.parametrize("bad_seed", [-1, np.int64(-5), True, False, 1.5, "42"])
def test_rlcard_reset_rejects_invalid_seed_with_value_error(bad_seed):
    environment = make("aec", "classic/texas_holdem_no_limit-v7")
    try:
        with pytest.raises(ValueError, match="non-negative integer"):
            environment.reset(seed=bad_seed)
    finally:
        environment.close()


def test_texas_holdem_no_limit_api_and_seed():
    env_api = make("aec", "classic/texas_holdem_no_limit-v7")
    try:
        api_test(env_api, num_cycles=10)
    finally:
        env_api.close()
    seed_test(
        lambda: make("aec", "classic/texas_holdem_no_limit-v7"),
        num_cycles=5,
    )
