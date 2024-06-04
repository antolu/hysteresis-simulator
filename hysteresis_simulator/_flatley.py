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

from ._config import FlatleyParameters

__all__ = ["flatley"]


def flatley(
    H: npt.NDArray[np.float64],
    params: FlatleyParameters,
    B0: float = 0.0,
) -> npt.NDArray[np.float64]:
    """
    Integrate Flatley's ODE for hysteresis over a given H(t) waveform
    augmented with linear eddy current circuit model :math:`I_e`: :math:`\\frac{dI_e}{dt}+I_e/tau+tau_{EM}\\frac{dH}{dt}=0, \\quad B_e=cI_e`

    This function can be used with or without time dependent effects, depending on the input parameters.

    Based on work by T W Flatley "A Magnetic Hysteresis Model", NASA N95-27801
    https://ntrs.nasa.gov/citations/19950021380

    NB: not good for minor asymmetric loops (no ODE can be !)

    Parameters
    ----------
    H : np.ndarray
        magnetic field vector H [A/m] (N, 1) or (N,).
        This can also be the excitation current, if one assumes the geometry of the system to be 1.
    params : FlatleyParameters
        parameters for the Flatley model
    B0 : float
        initial magnetic induction [T]
    """
    if H.ndim > 2:
        msg = "I must be a 1D or 2D array"
        raise ValueError(msg)
    if H.ndim == 2 and H.shape[1] != 1:
        msg = "I must be a 1D or 2D array with shape (N, 1)"
        raise ValueError(msg)

    B = np.zeros_like(H)
    B[0] = B0

    Bs = params.Bs
    Hc = params.Hc
    k = params.k
    p = params.p
    q0 = params.q0

    return _flatley_simple(H, B, Bs=Bs, Hc=Hc, k=k, p=p, q0=q0)


@njit
def _flatley_simple(  # noqa: PLR0913
    H: npt.NDArray[np.float64],
    B: npt.NDArray[np.float64],
    *,
    Bs: float,
    Hc: float,
    k: float,
    p: float,
    q0: float,
) -> npt.NDArray[np.float64]:
    dH = np.diff(H)

    for i in range(len(H) - 1):
        theta = np.pi / 2 * B[i] / Bs
        HL = np.tan(theta) / k - Hc
        B1 = 2 / np.pi * k * Bs * np.cos(theta) ** 2

        f = max(0.0, min((H[i] - HL) / (2.0 * Hc), 2.0))

        if dH[i] < 0:
            f -= 1

        fp = np.power(f, p, dtype=complex)
        fp = np.sign(fp.real) * np.abs(fp)
        dB_dH = B1 * (q0 + (1 - q0) * fp)
        if np.isnan(dB_dH):
            msg = "dB_dH is NaN"
            raise ValueError(msg)
        B[i + 1] = B[i] + dB_dH * dH[i]

    return B
