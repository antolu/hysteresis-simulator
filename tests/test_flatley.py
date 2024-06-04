from __future__ import annotations

import numpy as np
import pytest

from hysteresis_simulator import (
    EddyCurrentParameters,
    FlatleyParameters,
    flatley,
    permeability,
)
from hysteresis_simulator.generate import (
    discrete_waveform,
    interpolate_waveform,
)

# Flatley + eddy currents model for a fully hysteretic magnet


@pytest.fixture()
def flatley_parameters() -> FlatleyParameters:
    Bs = 0.9872
    Hc = 250 / np.pi * 0.135
    k = 5.92 / (250 / np.pi)
    p = 4.75
    q0 = 0.085
    return FlatleyParameters(Bs, Hc, k, p, q0)


def test_flatley(  # noqa: PLR0913
    fs: float,
    roundoff: float,
    lm: float,
    B0: float,
    flatley_parameters: FlatleyParameters,
    eddy_current_parameters: EddyCurrentParameters,
) -> None:
    # --- 1st magnetization curve + major cycle ---
    cycle = np.array([[1, 0], [1, 100], [1, 0], [1, -200], [1, 0], [1, 200], [1, 0]])

    x, u = discrete_waveform(cycle[:, 0], cycle[:, 1])
    t, I = interpolate_waveform(x, u, fs, roundoff=roundoff)  # noqa: E741

    H = I / lm

    B = flatley(H, flatley_parameters)
    # B += eddy_current_decay(H, t, eddy_current_parameters)

    mu_r = permeability(H, B)

    assert not np.isnan(B).any()
    assert not np.isnan(mu_r).all()  # some values are nan if H is zero
