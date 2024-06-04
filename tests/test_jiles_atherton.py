from __future__ import annotations

import numpy as np
import pytest

from hysteresis_simulator import (
    EddyCurrentParameters,
    JilesAthertonParameters,
    eddy_current_decay,
    jiles_atherton,
    permeability,
)
from hysteresis_simulator.generate import (
    discrete_waveform,
    interpolate_waveform,
)


@pytest.fixture()
def jiles_atherton_parameters() -> JilesAthertonParameters:
    a = 1195.86  # A/m
    alpha = 0.0013740
    c = 0.1772
    k = 2150.43  # A/m
    Ms = 1728184  # A/m
    return JilesAthertonParameters(
        Ms=Ms,
        c=c,
        k=k,
        alpha=alpha,
        a=a,
    )


def test_jiles_atherton(  # noqa: PLR0913
    fs: float,
    roundoff: float,
    lm: float,
    B0: float,
    jiles_atherton_parameters: JilesAthertonParameters,
    eddy_current_parameters: EddyCurrentParameters,
) -> None:
    cycle = np.array(
        [
            [0.5, 10000],
            [0.2, 0],
            [1, -20000],
            [0.2, 0],
            [1, 20000],
            [0.2, 0],
            [1, -20000],
        ]
    )

    x, u = discrete_waveform(cycle[:, 0], cycle[:, 1])
    t, I = interpolate_waveform(x, u, fs, roundoff=roundoff)  # noqa: E741

    H = I / lm

    B = jiles_atherton(H, jiles_atherton_parameters)
    B += eddy_current_decay(H, t, eddy_current_parameters)

    mu_r = permeability(H, B)

    assert not np.isnan(B).any()
    assert not np.isnan(mu_r).all()  # some values are nan if H is zero
