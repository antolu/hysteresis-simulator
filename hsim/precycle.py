from __future__ import annotations

import numpy as np
import numpy.typing as npt

from . import generate


def generate_precycle(
    Imax: float,
    plateau: float,
    slope: float,
    ncycles: int,
    Istart: float = 0.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Generate a pre-cycle for the hysteresis simulation.

    Composes multiple trapezoidal waves with the same amplitude.

    Parameters
    ----------
    Imax : float
        The maximum current amplitude.
    plateau : float
        The length of the plateau (s).
    slope : float
        The slope of the ramps (A/s).
    ncycles : int
        The number of cycles to generate.
    Istart : float, optional
        The starting current (base current).

    Returns
    -------
    t : np.ndarray
        The time points of the waveform.
    H : np.ndarray
        The current values of the waveform.
    """
    cycle = []

    ramp_time = Imax / slope

    # cycle.append([0., 0.])
    cycle.append([plateau, Istart])

    for _ in range(ncycles):
        cycle.append([ramp_time, Imax])
        cycle.append([plateau, 0.0])
        cycle.append([ramp_time, -Imax])
        cycle.append([plateau, 0.0])

    cycle_np = np.array(cycle)

    return generate.discrete_waveform(cycle_np[:, 0], cycle_np[:, 1])
