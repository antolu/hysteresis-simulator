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


EPS = np.finfo(float).eps


@njit(cache=True)
def flatley_simple(
    H: np.ndarray,
    B0: float,
    Bs: float,
    Hc: float,
    k: float,
    p: float,
    q0: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    integrate Flatley's ODE for hysteresis over a given H(t) waveform, (c) 2023 marco.buzio@cern.ch
    credit: T W Flatley "A Magnetic Hysteresis Model", NASA N95-27801
    NB: not good for minor asymmetric loops (no ODE can be !)

    Parameters
    ----------
    H : np.ndarray
        magnetic field vector H of length N
    B0 : float
        initial magnetic induction
    Bs : float
        saturation induction
    Hc : float
        coercive field
    k : float
        material parameter (see Flatley's paper)
    p : float
        material parameter (see Flatley's paper)
    q0 : float
        material parameter (see Flatley's paper)
    """
    N = len(H)
    B = np.zeros((N, 1))
    B[1] = B0
    for i in range(N - 1):
        theta = np.pi / 2 * B[i] / Bs
        HL = np.tan(theta) / k - Hc
        B1 = 2 / np.pi * k * Bs * np.cos(theta) ** 2
        dH = H[i + 1] - H[i]
        f = np.clip((H[i] - HL) / (2 * Hc), 0, 2)
        if dH < 0:
            f = 1 - f
        dB_dH = B1 * (q0 + (1 - q0) * f**p)
        B[i + 1] = B[i] + dB_dH * (H[i + 1] - H[i])

    # avoid divide-by-zero by setting a tolerance to clip out small H values
    clip_tol = 0.01
    H_clip = H
    H_clip[np.abs(H) < clip_tol * np.amax(np.abs(H))] = np.nan
    mu0 = 4 * np.pi * 1e-07
    mur = 1 / mu0 * B / H_clip

    return B, mur


@njit(cache=True)
def flatley_dynamic(
    I: np.ndarray,
    lm: float,
    B0: float,
    Bs: float,
    Hc: float,
    k: float,
    p: float,
    q0: float,
    t: np.ndarray,
    tau: float,
    tauEM: float,
    c: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    integrate Flatley's ODE for hysteresis over a given H(t) waveform, (c) 2023 marco.buzio@cern.ch
    augmented with linear eddy current circuit model Ie: dIe/dt+Ie/tau+tauEM*dH/dt=0, Be=cIe
    credit: T W Flatley "A Magnetic Hysteresis Model", NASA N95-27801
    NB: not good for minor asymmetric loops (no ODE can be !)

    Parameters
    ----------
    I : np.ndarray
        excitation current vector
    lm : float
        length of magnetic circuit (to derive H)
    B0 : float
        initial magnetic induction
    Bs : float
        saturation induction
    Hc : float
        coercive field
    k : float
        material parameter (see Flatley's paper)
    p : float
        material parameter (see Flatley's paper)
    q0 : float
        material parameter (see Flatley's paper)
    t : np.ndarray
        vector of time values (used for eddy currents dynamics)
    tau : float
        eddy current time constant
    tauEM : float
        aux time constant
    c : float
        transfer function Be/Ie
    """
    N = len(I)

    H = I / lm

    B = np.zeros((N, 1))
    B[0] = B0

    Ie = np.zeros((N, 1))
    Be = np.zeros((N, 1))

    dt = t[1:] - t[:-1]
    dH_dt = (H[1:] - H[:-1]) / dt

    # brutal ODE integration with trapezoidal rule
    for i in range(N - 1):
        theta = np.pi / 2 * B[i] / Bs
        HL = np.tan(theta) / k - Hc
        B1 = 2 / np.pi * k * Bs * np.cos(theta) ** 2
        f = np.clip((H[i] - HL) / (2 * Hc), 0, 2)

        if dH_dt[i] < 0:
            f = 1 - f

        dB_dH = B1 * (q0 + (1 - q0) * f**p)
        B[i + 1] = B[i] + dB_dH * (H[i + 1] - H[i])

        # --- eddy current correction ---
        dIe_dt = -tauEM * dH_dt[i] - Ie[i] / tau
        Ie[i + 1] = Ie[i] + dIe_dt * dt[i]
        Be[i + 1] = c * Ie[i + 1]

    B = B + Be

    # avoid divide-by-zero by setting a tolerance to clip out small H values
    H_clip = H.copy()
    H_clip[np.abs(H) < EPS * np.max(np.abs(H))] = np.nan
    mu0 = 4 * np.pi * 1e-07

    mur = 1 / mu0 * B / H_clip

    return B, mur
