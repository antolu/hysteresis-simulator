from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt
import scipy.interpolate

log = logging.getLogger(__name__)


__all__ = [
    "generate_vector_cycle",
    "generate_sampled_cycle",
    "generate_stepwise_magnetization_cycle",
    "generate_degaussing_vector_cycle",
]


def generate_vector_cycle(
    delta_t_x: np.ndarray,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    define a waveform by points (t,x) from an array of vectors (deltat,deltax),  (c) 2023 marco.buzio@cern.ch

    NB any offset in x, t can be easily added by the caller
    NB to represent a magnetic field cycle, x(end) must be also 0 !

    Parameters
    delta_t_x : np.ndarray
        array with delta_t>0 in the 1st column, delta_x in the 2nd
    diagnostics : bool
        true to plot input and output data

    Returns
    -------
    x : np.ndarray
        column array of x values = accumulated delta_t_x(:,1), starting from 0
    t : np.ndarray
        column array of t values = accumulated delta_t_x(:,2), starting from 0

    """
    if delta_t_x.shape[1] != 2:
        raise ValueError(
            "generateVectorCycle: input array delta_t_x must have two columns"
        )

    deltat = delta_t_x[:, 0]
    if np.any(deltat <= 0):
        raise ValueError("generateVectorCycle: deltat values must be positive")

    deltax = delta_t_x[:, 1]
    t = np.concatenate(([0], np.cumsum(deltat)))
    x = np.concatenate(([0], np.cumsum(deltax)))

    if x[-1] != 0:
        log.warning("generateVectorCycle: x end point ~=0 -> not a cycle")

    return x, t


def generate_sampled_cycle(
    x: np.ndarray,
    t: np.ndarray,
    dt: float | None = None,
    roundoff: float = 0.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    generate a waveform y(u) sampled at interval dt from a sequence (x,t) of linear segments,  (c) 2023 marco.buzio@cern.ch
    optional cubic smoothing of each transition between segments

    Parameters
    ----------
    x : np.ndarray
        column array of waveform values
    t : np.ndarray
        column array of waveform time values
    dt : float, optional
        sampling time of the output waveform, if None will be calculated as (t_end - t_0 / 100)
    roundoff : float, optional
        smoothing time (before and after the times t(:)), by default 0.0
    diagnostics : bool, optional
        True to plot input and output data, by default False
    """
    if dt is None:
        dt = (t[-1] - t[0]) / 100
    assert dt is not None

    nsegments = len(t)
    if len(x) != nsegments:
        raise ValueError("generateCycle: x, t must have the same length")

    u = np.arange(t[0], t[-1] + dt, dt)

    npoints = len(u)
    if npoints < nsegments:
        raise ValueError("generateCycle: too few points to generate!")

    # y = linterp(t,x,u,'flat',diagnostics)
    y = np.interp(u, t, x)

    # -------------- apply tangent cubic roundoff at segment intersections -------------
    if roundoff > 0:
        y = scipy.interpolate.CubicSpline(t, x, bc_type="clamped")(u)
        # r = roundoff
        # di = np.round(r / dt)
        #
        # for j in range(1, nsegments - 1):
        #     if min(t[j + 1] - t[j], t[j] - t[j - 1]) <= r:
        #         continue
        #
        #     xA = np.interp(t[j] - r, t[j - 1 : j + 1], x[j - 1 : j + 1])
        #     sA = (x[j] - x[j - 1]) / (t[j] - t[j - 1])
        #     xB = np.interp(t[j] + r, t[j : j + 2], x[j : j + 2])
        #     sB = (x[j + 1] - x[j]) / (t[j + 1] - t[j])
        #
        #     if np.abs(sA - sB) / (np.ptp(x) / np.ptp(y)) < 1e-06:
        #         continue
        #
        #     a = 1 / (4 * r**3) * (r * (sA + sB) + xA - xB)
        #     b = (
        #         1
        #         / (4 * r**3)
        #         * (
        #             r * sB * (r - 3 * t[j])
        #             - r * sA * (r + 3 * t[j])
        #             + 3 * t[j] * (xB - xA)
        #         )
        #     )
        #     c = (
        #         -1
        #         / (4 * r**3)
        #         * (
        #             r * sA * ((r - 3 * t[j]) * (r + t[j]))
        #             + (r - t[j])
        #             * (r * sB * (r + 3 * t[j]) + 3 * (r + t[j]) * (xA - xB))
        #         )
        #     )
        #     d = (
        #         1
        #         / (4 * r**3)
        #         * (
        #             r
        #             * (r**2 - t[j] ** 2)
        #             * (sB * (-r + t[j]) + sA * (r + t[j]))
        #             + (2 * r - t[j]) * (r + t[j]) ** 2 * xA
        #             + (r - t[j]) ** 2 * (2 * r + t[j]) * xB
        #         )
        #     )
        #
        #     i0 = np.round(t[j] - t[0] / dt)
        #     i = np.arange(i0 - di, i0 + di + 1).astype(int)
        #     y[i] = a * u[i] ** 3 + b * u[i] ** 2 + c * u[i] + d

    return y, u


def generate_stepwise_magnetization_cycle(
    xmax: float,
    nsteps: int,
    slope: float,
    plateau: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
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
        k = k + 1
        deltax[k] = 0
        deltat[k] = plateau
        k = k + 1
        deltax[k] = -2 * j * xstep
        deltat[k] = -deltax[k] / slope
        k = k + 1
        deltax[k] = 0
        deltat[k] = plateau
        k = k + 1
        deltax[k] = j * xstep
        deltat[k] = deltax[k] / slope
        k = k + 1

    x, t = generate_vector_cycle(np.stack([deltat, deltax], axis=1))
    return x, t


def generate_degaussing_vector_cycle(
    xmax: float, xtol: float, factor: float, slope: float, plateau: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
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
        x = factor * x

        deltax.append(0)
        deltat.append(plateau)

    return generate_vector_cycle(np.stack([deltat, deltax], axis=1))

    #  generateDegaussingVectorCycle(1,0.01,2/3,1,1,true)
