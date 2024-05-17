# ===================================================================================================
# function [B, mur] = flatley(H,B0,Bs,Hc,k,p,q0,diagnostics)
#
# integrate Flatley's ODE for hysteresis over a given H(t) waveform, (c) 2023 marco.buzio@cern.ch
# credit: T W Flatley "A Magnetic Hysteresis Model", NASA N95-27801
# NB: not good for minor asymmetric loops (no ODE can be !)
# ===================================================================================================
# arguments:    H   = double[N,1]       magnetic field vector H(
#               lm  = double            length of magnetic circuit (to derive H)
#               B0  = double            initial magnetic induction
#               Bs  = double            saturation induction
#               Hc  = double            coercive field
#               k   = double            material parameter (see Flatley's paper)
#               p   = double            material parameter (see Flatley's paper)
#               q0  = double            material parameter (see Flatley's paper)
#     diagnostics   = bool              true -> full result plot set   (default = false)
# ===================================================================================================
from __future__ import annotations

import numpy as np
import numpy.typing as npt
from numba import njit

from ._config import EddyCurrentParameters, FlatleyParameters

__all__ = ["flatley"]


CLIP_TOL = 1e-3  # clipping tolerance


def flatley(
    I: npt.NDArray[np.float64],  # noqa: E741
    params: FlatleyParameters,
    t: npt.NDArray[np.float64] | None = None,
    eddy_params: EddyCurrentParameters | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Integrate Flatley's ODE for hysteresis over a given H(t) waveform, (c) 2023 marco.buzio@cern.ch
    augmented with linear eddy current circuit model $I_e$: $\\frac{dI_e}{dt}+I_e/tau+tau_{EM}\\frac{dH}{dt}=0, \\quad B_e=cI_e$

    This function can be used with or without time dependent effects, depending on the input parameters.

    Based on work by T W Flatley "A Magnetic Hysteresis Model", NASA N95-27801
    https://ntrs.nasa.gov/citations/19950021380

    NB: not good for minor asymmetric loops (no ODE can be !)

    Parameters
    ----------
    I : np.ndarray
        excitation current vector, shape (N,) or (N, 1)
    params : FlatleyParameters
        parameters for the Flatley model
    t : np.ndarray, optional
        vector of time values (used for eddy currents dynamics),
        same shape as I.
    eddy_params : EddyCurrentParameters, optional
        parameters for the eddy current decay. must be provided if :param:`t` is provided.
    """
    if I.ndim > 2:
        msg = "I must be a 1D or 2D array"
        raise ValueError(msg)
    if I.ndim == 2 and I.shape[1] != 1:
        msg = "I must be a 1D or 2D array with shape (N, 1)"
        raise ValueError(msg)

    if t is not None and I.shape != t.shape:
        msg = "I and t must have the same shape"
        raise ValueError(msg)

    if t is not None and eddy_params is None:
        msg = "eddy_params must be provided if t is provided"
        raise ValueError(msg)

    H = I / params.lm

    B = np.zeros_like(I)
    B[0] = params.B0

    Bs = params.Bs
    Hc = params.Hc
    k = params.k
    p = params.p
    q0 = params.q0

    if t is None or eddy_params is None:
        return _flatley_simple(H, B, Bs, Hc, k, p, q0)

    tau = eddy_params.tau
    tauEM = eddy_params.tauEM
    c = eddy_params.c

    return _flatley_dynamic(t, H, B, Bs, Hc, k, p, q0, tau, tauEM, c)


@njit(cache=True)
def _flatley_simple(  # noqa: PLR0913
    H: npt.NDArray[np.float64],
    B: npt.NDArray[np.float64],
    Bs: float,
    Hc: float,
    k: float,
    p: float,
    q0: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    dH = H[1:] - H[:-1]

    for i in range(len(H) - 1):
        theta = np.pi / 2 * B[i] / Bs
        HL = np.tan(theta) / k - Hc
        B1 = 2 / np.pi * k * Bs * np.cos(theta) ** 2

        f = max(0.0, min((H[i] - HL) / (2.0 * Hc), 2.0))

        if dH[i] < 0:
            f -= 1

        dB_dH = B1 * (q0 + (1 - q0) * f**p)
        B[i + 1] = B[i] + dB_dH * dH[i]

    # avoid divide-by-zero by setting a tolerance to clip out small H values
    H_clip = H
    H_clip[np.abs(H) < CLIP_TOL * np.amax(np.abs(H))] = np.nan
    mu0 = 4 * np.pi * 1e-7
    mur = 1 / mu0 * B / H_clip

    return B, mur


@njit(cache=True)
def _flatley_dynamic(  # noqa: PLR0913
    t: npt.NDArray[np.float64],
    H: npt.NDArray[np.float64],
    B: npt.NDArray[np.float64],
    Bs: float,
    Hc: float,
    k: float,
    p: float,
    q0: float,
    tau: float,
    tauEM: float,
    c: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    Ie = np.zeros_like(B)
    Be = np.zeros_like(B)

    dt = t[1:] - t[:-1]
    dH = H[1:] - H[:-1]
    dH_dt = dH / dt

    # brutal ODE integration with trapezoidal rule
    for i in range(len(t) - 1):
        theta = np.pi / 2 * B[i] / Bs
        HL = np.tan(theta) / k - Hc
        B1 = 2 / np.pi * k * Bs * np.cos(theta) ** 2

        # implement clipping with vanilla
        f = max(0.0, min((H[i] - HL) / (2.0 * Hc), 2.0))

        if dH[i] < 0:
            f = 1 - f

        dB_dH = B1 * (q0 + (1 - q0) * f**p)
        B[i + 1] = B[i] + dB_dH * (dH[i])

        # --- eddy current correction ---
        dIe_dt = -tauEM * dH_dt[i] - Ie[i] / tau
        Ie[i + 1] = Ie[i] + dIe_dt * dt[i]
        Be[i + 1] = c * Ie[i + 1]

    B += Be

    # avoid divide-by-zero by setting a tolerance to clip out small H values
    H[np.abs(H) < CLIP_TOL + np.max(np.abs(H))] = np.nan
    mu0 = 4 * np.pi * 1e-7

    mur = 1 / mu0 * B / H

    B = B.astype(np.float64)
    mur = mur.astype(np.float64)

    return B, mur
