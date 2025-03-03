from __future__ import annotations

import logging
import typing

import numpy as np
import numpy.typing as npt

log = logging.getLogger(__name__)


FLOAT_ARRAY = npt.NDArray[np.float64]

T_arr = typing.TypeVar("T_arr", bound=np.ndarray)
U_arr = typing.TypeVar("U_arr", bound=np.ndarray)


__all__ = [
    "discrete_waveform",
    "generate_degaussing_vector_cycle",
    "generate_stepwise_magnetization_cycle",
    "generate_stepwise_ramp",
    "interpolate_waveform",
]


def discrete_waveform(
    t_steps: T_arr,
    i_steps: U_arr,
) -> tuple[T_arr, U_arr]:
    r"""
    Generate a discrete waveform from a set of steps.

    e.g. for a current waveform:
    t_steps = [1, 1, 2, 1, 1, 1]
    i_steps = [0, 100, 0, -200, 0, 100]

    You would get a waveform that looks like this:

    I
     │
     │
     │
  100│          ──────
     │         /       \
     │        /         \
     │       /           \
     │      /             \                t
  0 ─┼─────────────────────\──────────────
     │     1    1     1    1\   1   1   1
     │                       \         /
     │                        \       /
     │                         \     /
 -100│                          ────
     │
     │
     │


    Parameters
    ----------
    t_steps : np.ndarray
        Single time steps, a.k.a. $\Delta t$, in seconds. Not cumulative.
    i_steps : np.ndarray
        Current steps, a.k.a. $\Delta I$, in Amperes. Not cumulative.

    Returns
    -------
    npt.NDArray[np.float64]
        The waveform as a function of time, in Amperes. The waveform generated only
        contains the steps given, it does not interpolate between them. For that, use
        :func:`interpolate_waveform`.
    """
    if len(t_steps) != len(i_steps):
        msg = "t_steps and i_steps must have the same length."
        raise ValueError(msg)

    if np.any(t_steps <= 0):
        msg = "t_steps must be positive."
        raise ValueError(msg)

    time = np.concatenate(([0], np.cumsum(t_steps)))
    current = np.concatenate(([0], np.cumsum(i_steps)))

    if current[-1] != current[0]:
        msg = f"discrete waveform endpoint {current[-1]} != 0, this waveform is not a cycle."
        log.warning(msg)

    time = typing.cast(T_arr, time)
    current = typing.cast(U_arr, current)

    return time, current


def interpolate_waveform(  # noqa: PLR0914
    time: np.ndarray,
    current: np.ndarray,
    fs: float = 1e3,
    *,
    roundoff: float = 0.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Interpolate a waveform from a set of time and current steps, with optional cubic smoothing.
    The time and current steps are interpolated to a new time vector with a given sampling rate,
    and the cubic smoothing is applied at the segment intersections.

    Parameters
    ----------
    time : np.ndarray
        column array of waveform time values
    current : np.ndarray
        column array of waveform values
    fs : float
        sampling rate of the output waveform, by default 1 kHz
    roundoff : float, optional
        smoothing time (before and after the times t(:)), by default 0.0
    """
    if time.shape != current.shape:
        msg = f"time and current must have the same shape: {time.shape} != {current.shape}"
        raise ValueError(msg)

    dt = 1 / fs
    time_interp: npt.NDArray[np.float64] = np.arange(time[0], time[-1], dt)

    nsegments = len(time)
    npoints = len(time_interp)

    if npoints < nsegments:
        msg = f"Too few points to generate a waveform: {npoints} < {nsegments}"
        raise ValueError(msg)

    current_interp = np.interp(time_interp, time, current)

    # -------------- apply tangent cubic roundoff at segment intersections -------------
    if roundoff > 0:
        r = roundoff
        di = np.round(r / dt)

        for j in range(1, nsegments - 1):
            if np.min(np.diff(time[j - 1 : j + 2])) < r:
                continue

            xA = np.interp(time[j] - r, time[j - 1 : j + 1], current[j - 1 : j + 1])
            sA = (current[j] - current[j - 1]) / (time[j] - time[j - 1])
            xB = np.interp(time[j] + r, time[j : j + 2], current[j : j + 2])
            sB = (current[j + 1] - current[j]) / (time[j + 1] - time[j])

            if np.abs(sA - sB) / (np.ptp(current) / np.ptp(time)) < 1e-06:
                continue

            a = 1 / (4 * r**3) * (r * (sA + sB) + xA - xB)
            b = (
                1
                / (4 * r**3)
                * (
                    r * sB * (r - 3 * time[j])
                    - r * sA * (r + 3 * time[j])
                    + 3 * time[j] * (xB - xA)
                )
            )
            c = (
                -1
                / (4 * r**3)
                * (
                    r * sA * ((r - 3 * time[j]) * (r + time[j]))
                    + (r - time[j])
                    * (r * sB * (r + 3 * time[j]) + 3 * (r + time[j]) * (xA - xB))
                )
            )
            d = (
                1
                / (4 * r**3)
                * (
                    r
                    * (r**2 - time[j] ** 2)
                    * (sB * (-r + time[j]) + sA * (r + time[j]))
                    + (2 * r - time[j]) * (r + time[j]) ** 2 * xA
                    + (r - time[j]) ** 2 * (2 * r + time[j]) * xB
                )
            )

            i0 = np.round((time[j] - time[0]) / dt)
            i = np.arange(i0 - di, i0 + di + 1).astype(int)
            current_interp[i] = (
                a * time_interp[i] ** 3
                + b * time_interp[i] ** 2
                + c * time_interp[i]
                + d
            )

    return time_interp, current_interp


def generate_stepwise_magnetization_cycle(
    xmax: float,
    nsteps: int,
    slope: float,
    plateau: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Generate a stepwise magnetization cycle, i.e. a cycle that goes from 0 to a maximum value in steps,
    where each step is a linear ramp with a given slope, followed by a plateau of a given length, and then
    repeated until the maximum value is reached.

    Parameters
    ----------
    xmax: float
        Maximum value of the magnetization cycle.
    nsteps: int
        Number of steps to reach the maximum value.
    slope: float
        Slope of the linear ramp.
    plateau: float
        Length of the plateau of the magnetization cycle.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Time and current values of the magnetization cycle, not interpolated. To interpolate, use :func:`interpolate_waveform`.
    """
    n = 1 + 5 * nsteps
    deltat = np.zeros((n, 1))
    deltax = np.zeros((n, 1))

    xstep = xmax / nsteps
    deltat[0] = plateau
    deltax[0] = 0
    k = 1

    for j in range(1, nsteps + 1):
        deltax[k] = j * xstep
        deltat[k] = deltax[k] / slope
        k += 1
        deltax[k] = 0
        deltat[k] = plateau
        k += 1
        deltax[k] = -2 * j * xstep
        deltat[k] = -deltax[k] / slope
        k += 1
        deltax[k] = 0
        deltat[k] = plateau
        k += 1
        deltax[k] = j * xstep
        deltat[k] = deltax[k] / slope
        k += 1

    return discrete_waveform(deltat, deltax)


def generate_degaussing_vector_cycle(
    xmax: float, xtol: float, factor: float, slope: float, plateau: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Generate a degaussing vector cycle, i.e. a cycle that goes from a maximum value (usually saturation),
    to the negative of that value, and then repeated iteratively with decreasing amplitude, until the
    amplitude is less than a given tolerance.

    Parameters
    ----------
    xmax: float
        Maximum value of the cycle. Usually saturation current.
    xtol: float
        Tolerance value. The cycle will be generated until the amplitude is less than this value.
    factor: float
        Factor by which the amplitude is decreased at each iteration.
    slope: float
        Slope of the degaussing cycle.
    plateau: float
        Length of the plateau of the degaussing cycle.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Time and current values of the degaussing cycle, not interpolated. To interpolate, use :func:`interpolate_waveform`.
    """
    deltat = [plateau]
    deltax = [0.0]
    x = xmax

    while x >= xtol:
        deltax.append(x)
        deltat.append(x / slope)
        deltax.append(0)
        deltat.append(plateau)
        deltax.append(-2 * x)
        deltat.append(2 * x / slope)
        deltax.append(0)
        deltat.append(plateau)
        deltax.append(x)
        deltat.append(x / slope)
        x *= factor

        deltax.append(0)
        deltat.append(plateau)

    return discrete_waveform(np.array(deltat), np.array(deltax))


def generate_stepwise_ramp(  # noqa: PLR0913, PLR0917
    start: float,
    end: float,
    plateau: float,
    slope: float,  # A/s
    step: float | None = None,
    nsteps: int | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Generate a stepwise increasing waveform. Each wave is a
    trapezoidal waveform with a ramp up, plateau and ramp down.

    Parameters
    ----------
    start : float
        The starting current.
    end : float
        The ending current.
    plateau : float
        Length of the plateau (s).
    slope : float
        The slope of the ramps (A/s).
    step : float, optional
        The step size of the current (A).
    nsteps : int, optional
        The number of steps in the waveform. Must be specified if step is None.

    Returns
    -------
    t : np.ndarray
        The time points of the waveform.
    H : np.ndarray
        The current values of the waveform
    """
    cycle = []

    if nsteps is not None:
        if step is not None:
            msg = "Cannot specify both step and nsteps"
            raise ValueError(msg)
        step = (end - start) / nsteps
    elif step is None:
        msg = "Either step or nsteps must be specified."
        raise ValueError(msg)

    for step_ in np.arange(start + step, end, step):
        time = step_ / slope
        cycle.append([plateau, 0.0])
        cycle.append([time, step_])
        cycle.append([plateau, 0.0])
        cycle.append([time, -step_])

    cycle.append([plateau, 0.0])
    cycle_np = np.array(cycle)

    return discrete_waveform(cycle_np[:, 0], cycle_np[:, 1])
