"""The parts that already work: containers, runner, observers."""

import numpy as np
import pytest

from phys_engine.core.grids import PeriodicGrid
from phys_engine.core.state import PhaseSpaceState, TrajectoryBuffer
from phys_engine.runner import EnergyMonitor, TrajectoryRecorder, run


class Drift:
    """Toy stepper: free motion with unit mass."""

    def step(self, state, system, dt):
        state.q += state.p * dt


def test_run_records_initial_state_and_every_nth_step():
    state = PhaseSpaceState(np.zeros((1, 1)), np.ones((1, 1)))
    buffer = TrajectoryBuffer.allocate(state, n_frames=6)
    monitor = EnergyMonitor(lambda s, _: 0.5 * float(np.sum(s.p**2)), every=5)
    run(state, None, Drift(), dt=0.1, n_steps=10, observers=[TrajectoryRecorder(buffer, every=2), monitor])

    np.testing.assert_allclose(buffer.times, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    np.testing.assert_allclose(buffer.frames("q")[:, 0, 0], buffer.times)
    assert monitor.energies == [0.5, 0.5, 0.5]


def test_full_buffer_raises():
    state = PhaseSpaceState(np.zeros((1, 1)), np.zeros((1, 1)))
    buffer = TrajectoryBuffer.allocate(state, n_frames=1)
    buffer.append(state)
    with pytest.raises(IndexError):
        buffer.append(state)


def test_states_reject_bad_input():
    with pytest.raises(ValueError):
        PhaseSpaceState(np.zeros((2, 1)), np.zeros((3, 1)))
    with pytest.raises(TypeError):
        PhaseSpaceState(np.zeros((2, 1), int), np.zeros((2, 1), int))
    with pytest.raises(ValueError):
        PeriodicGrid(np.zeros(3, complex), (np.array([0.0, 1.0, 3.0]),))


def test_grid_cell_volume_2d():
    x, y = np.linspace(0, 1, 10, endpoint=False), np.linspace(0, 1, 5, endpoint=False)
    grid = PeriodicGrid(np.zeros((10, 5), complex), (x, y))
    assert grid.cell_volume == pytest.approx(0.1 * 0.2)
