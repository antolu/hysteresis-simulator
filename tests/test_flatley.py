from __future__ import annotations

import numpy as np

from hysteresis_simulator import EddyCurrentParameters, FlatleyParameters, flatley
from hysteresis_simulator.generate import (
    discrete_waveform,
    interpolate_waveform,
)

# Flatley + eddy currents model for a fully hysteretic magnet

lm = 1

B0 = 0
Bs = 0.9872
Hc = 250 / np.pi * 0.135
k = 5.92 / (250 / np.pi)
p = 4.75
q0 = 0.085
dt = 0.01
roundoff = 0.05

tau = 0.1
tauEM = 0.05  # noqa: N816
c = 0.1


flatley_parameters = FlatleyParameters(lm, B0, Bs, Hc, k, p, q0)
eddy_current_parameters = EddyCurrentParameters(tau, tauEM, c)


def test_flatley_dynamic() -> None:
    # --- 1st magnetization curve + major cycle ---
    cycle = np.array([[1, 0], [1, 100], [1, 0], [1, -200], [1, 0], [1, 200], [1, 0]])

    x, u = discrete_waveform(cycle[:, 0], cycle[:, 1])
    t, I = interpolate_waveform(x, u, 1.0 / dt, roundoff=roundoff)  # noqa: E741

    B, mur = flatley(I, flatley_parameters, t, eddy_current_parameters)


def test_flatley_simple() -> None:
    # --- 1st magnetization curve + major cycle ---
    cycle = np.array([[1, 0], [1, 100], [1, 0], [1, -200], [1, 0], [1, 200], [1, 0]])

    x, u = discrete_waveform(cycle[:, 0], cycle[:, 1])
    I, t = interpolate_waveform(x, u, 1.0 / dt, roundoff=roundoff)  # noqa: E741
    H = I / lm

    B, mur = flatley(H, flatley_parameters)
