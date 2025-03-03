from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = [
    "chain_cycles",
    "connect_cycles_with_ramp",
]


def chain_cycles(
    *cycles: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    cycle_gap: float = 1e-3,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Chains multiple cycles together with a gap between them.

    Parameters
    ----------
    cycles : tuple[np.ndarray, np.ndarray]
        The time and current values of the cycles.
    cycle_gap : float, optional
        The gap between the cycles, in seconds.

    Returns
    -------
    t : npt.NDArray[np.float64]
        The time points of the waveform.
    H : npt.NDArray[np.float64]
        The current values of the waveform.
    """
    t = np.array([])
    H = np.array([])

    for cycle_t, cycle_H in cycles:
        if t.size == 0:
            t = cycle_t
            H = cycle_H
            continue

        t = np.concatenate((t, cycle_t + t[-1] + cycle_gap))
        H = np.concatenate((H, cycle_H))

    return t, H


def connect_cycles_with_ramp(
    *cycles: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    max_slope: float = 200,
    gap_length: float = 1.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Connect multiple cycles with a ramp and gap between them. The gap exists
    to not go directly from a ramp to the next cycle.

    Parameters
    ----------
    cycles : tuple[np.ndarray, np.ndarray]
        The time and current values of the cycles.
    max_slope : float, optional
        The maximum slope of the ramp (A/s).
    gap_length : float, optional
        The length of the gap between the cycles (s).

    Returns
    -------
    t : npt.NDArray[np.float64]
        The time points of the waveform.
    H : npt.NDArray[np.float64]
        The current values of the waveform.
    """
    t = np.array([])
    H = np.array([])

    for cycle_t, cycle_H in cycles:
        if t.size == 0:
            t = cycle_t
            H = cycle_H
            continue

        t_diff = np.diff(cycle_t)
        dt = t_diff[0]
        if not np.isclose(t_diff, t_diff[0]).all():
            msg = "Time steps in the cycle are not uniform"
            raise ValueError(msg)

        if np.isclose(H[-1], cycle_H[0], rtol=1e-3):
            t, H = chain_cycles((t, H), (cycle_t, cycle_H), cycle_gap=dt)

            continue

        # connect the cycles with a ramp and gap
        H_diff = cycle_H[0] - H[-1]

        # calculate the ramp time
        ramp_time = np.abs(H_diff) / max_slope

        # interpolate the ramp to the same dt as the cycles
        t_ramp = np.arange(0, ramp_time, dt)
        H_ramp = np.linspace(H[-1], cycle_H[0], len(t_ramp))

        t_gap = np.arange(0, gap_length, dt)
        H_gap = np.zeros_like(t_gap) + cycle_H[0]

        t, H = chain_cycles(
            (t, H), (t_ramp, H_ramp), (t_gap, H_gap), (cycle_t, cycle_H), cycle_gap=dt
        )

    return t, H
