import numpy as np
import pytest

from phys_engine.ode import solve_rk4


def decaying_forced(t, y):
    return np.array([-2 * t * y[0]])


def test_rk4_is_fourth_order():
    errors = []
    for n in (20, 40):
        t, y = solve_rk4(decaying_forced, np.array([1.0]), (0.0, 1.0), n)
        assert t.shape == (n + 1,) and y.shape == (n + 1, 1)
        errors.append(abs(y[-1, 0] - np.exp(-1.0)))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(4, abs=0.2)
