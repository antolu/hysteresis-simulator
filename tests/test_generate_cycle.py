from __future__ import annotations

import numpy as np
import pytest

from hysteresis_simulator.generate import (
    discrete_waveform,
    generate_degaussing_vector_cycle,
    generate_stepwise_magnetization_cycle,
    interpolate_waveform,
)


def test_generate_degaussing_cycle() -> None:
    generate_degaussing_vector_cycle(1, 0.01, 2 / 3, 1, 1)


def test_generate_stepwise_magnetization_cycle() -> None:
    generate_stepwise_magnetization_cycle(100, 5, 100, 1)


@pytest.mark.parametrize(
    "cycle",
    [
        np.array([[1, 0], [1, 100], [1, 0], [1, -100], [1, 0]]),
        np.array([[1, 100], [1, -98], [1, 98], [1, -98], [1, 98], [1, -98], [1, 98]]),
        np.array([[1, 100], [1, -200], [1, 200]]),
        np.array(
            [
                [1, 100],
                [1, -100],
                [1, 20],
                [1, -20],
                [1, 20],
                [1, -20],
                [1, 20],
                [1, -20],
                [1, 20],
                [1, -20],
            ]
        ),
        np.array([[1, 100], [1, -100], [1, 20], [1, -20]]),
        np.array(
            [
                [1, 100],
                [1, -200],
                [1, 200],
                [1, -50],
                [1, 50],
                [1, -80],
                [1, 80],
                [1, -100],
                [1, 100],
                [1, -120],
                [1, 120],
            ]
        ),
    ],
)
def test_discrete_waveform(cycle: np.ndarray) -> None:
    x, u = discrete_waveform(cycle[:, 0], cycle[:, 1])
    t, H = interpolate_waveform(x, u, 100, roundoff=0.05)
