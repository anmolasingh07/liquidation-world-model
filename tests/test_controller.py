import numpy as np
import pytest

from controller import Controller
from market import MarketParams


def test_n_params_about_80():
    assert 70 <= Controller.n_params <= 90


def test_from_params_round_trip_and_shape_check():
    theta = np.random.default_rng(0).normal(size=Controller.n_params)
    np.testing.assert_array_equal(Controller.from_params(theta).theta, theta)
    with pytest.raises(ValueError):
        Controller.from_params(theta[:-1])


def test_act_is_fraction_of_remaining_and_ignores_last_return():
    rng = np.random.default_rng(1)
    c = Controller.from_params(rng.normal(size=Controller.n_params), X=MarketParams().X)
    for _ in range(100):
        t, x = rng.uniform(0, 1, size=2)
        a = c.act(np.array([t, x, 0.0]))
        assert 0.0 <= a <= x * MarketParams().X
        assert a == c.act(np.array([t, x, rng.normal()]))


def test_zero_params_sells_half_of_remaining():
    c = Controller.from_params(np.zeros(Controller.n_params), X=1000.0)
    assert c.act(np.array([0.5, 0.4, 0.0])) == pytest.approx(200.0)
