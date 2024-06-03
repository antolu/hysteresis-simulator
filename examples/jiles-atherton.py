from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from hysteresis_simulator.generate import (
    discrete_waveform,
    interpolate_waveform,
)
from hysteresis_simulator.jiles_atherton import simulate


def main() -> None:
    # For iron core
    a = 1195.86  # A/m
    alpha = 0.0013740
    c = 0.1772
    k = 2150.43  # A/m
    Ms = 1728184  # A/m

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

    dt = 0.01
    roundoff = 0.05
    lm = 1

    x, u = discrete_waveform(cycle[:, 0], cycle[:, 1])
    I, t = interpolate_waveform(x, u, fs=1.0 / dt, roundoff=roundoff)  # noqa: E741
    H = I / lm

    B = simulate(H=H, a=a, alpha=alpha, c=c, k=k, Ms=Ms)

    plt.figure()
    plt.plot(H, B)
    plt.ylabel("B [T]")
    plt.xlabel("H [A/m]")
    plt.figure()
    plt.plot(H)
    plt.xlabel("t [a.u.]")
    plt.ylabel("H [A/m]")

    plt.show()


if __name__ == "__main__":
    main()
