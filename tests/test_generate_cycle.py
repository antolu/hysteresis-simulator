from __future__ import annotations

import pytest
import numpy as np

from hysteresis_simulator.generate import (
    generate_degaussing_vector_cycle,
    generate_stepwise_magnetization_cycle,
    generate_vector_cycle,
    generate_sampled_cycle,
)


def test_generate_degaussing_cycle() -> None:
    generate_degaussing_vector_cycle(1, 0.01, 2 / 3, 1, 1)


def test_generate_stepwise_magnetization_cycle() -> None:
    generate_stepwise_magnetization_cycle(100, 5, 100, 1)


@pytest.mark.parametrize(
    "cycle",
    [
        np.array([[1, 0], [1, 100], [1, 0], [1, -100], [1, 0]]),
        np.array(
            [[1, 100], [1, -98], [1, 98], [1, -98], [1, 98], [1, -98], [1, 98]]
        ),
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
def test_generate_vector_cycle(cycle: np.ndarray) -> None:
    x, u = generate_vector_cycle(cycle)
    H, t = generate_sampled_cycle(x, u, 0.01, 0.05)
