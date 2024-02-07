from __future__ import annotations

import numpy as np
from hysteresis_simulator.generate import (
    generate_vector_cycle,
    generate_sampled_cycle,
)
from hysteresis_simulator.flatley import flatley_dynamic, flatley_simple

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
tauEM = 0.05
c = 0.1


def test_flatley_dynamic() -> None:
    # --- 1st magnetization curve + major cycle ---
    cycle = np.array(
        [[1, 0], [1, 100], [1, 0], [1, -200], [1, 0], [1, 200], [1, 0]]
    )

    x, u = generate_vector_cycle(cycle)
    I, t = generate_sampled_cycle(x, u, dt, roundoff)

    B, mur = flatley_dynamic(I, lm, B0, Bs, Hc, k, p, q0, t, tau, tauEM, c)


def test_flatley_simple() -> None:
    # --- 1st magnetization curve + major cycle ---
    cycle = np.array(
        [[1, 0], [1, 100], [1, 0], [1, -200], [1, 0], [1, 200], [1, 0]]
    )

    x, u = generate_vector_cycle(cycle)
    I, t = generate_sampled_cycle(x, u, dt, roundoff)
    H = I / lm

    B, mur = flatley_simple(H, B0, Bs, Hc, k, p, q0)
