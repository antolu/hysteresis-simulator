"""
Implements eddy current decay for the simulations.
"""
from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ._config import EddyCurrentParameters


def eddy_current_decay(
    H: npt.NDArray[np.float64],
    t: npt.NDArray[np.float64],
    eddy_params: EddyCurrentParameters,
    Ie0: float = 0.0,
) -> npt.NDArray[np.float64]:
    """
    Implements eddy current decay for the simulations.

    Parameters
    ----------
    H : npt.NDArray[np.float64]
        The magnetic field intensity. This can also be the excitation current, if one
        assumes the geometry of the system to be 1.
    t : npt.NDArray[np.float64]
        The time array. Steps do not need to be constant.
    eddy_params : EddyParameters
        The parameters for the eddy current decay.
    Ie0 : float
        The initial eddy current value.

    Returns
    -------
    npt.NDArray[np.float64]
        Eddy current decay in magnetic field density.
    """
    if H.ndim > 2:
        msg = "H must be a 1D or 2D array"
        raise ValueError(msg)
    if H.ndim == 2 and H.shape[1] != 1:
        msg = "H must be a 1D or 2D array with shape (N, 1)"
        raise ValueError(msg)

    if t is not None and H.shape != t.shape:
        msg = "H and t must have the same shape"
        raise ValueError(msg)

    dH = np.diff(H)
    dt = np.diff(t)
    dH_dt = dH / dt

    Ie = np.zeros_like(H, dtype=np.float64)
    Ie[0] = Ie0

    for i in range(1, len(H)):
        dI_dt = -eddy_params.tau * Ie[i - 1] + eddy_params.c * dH_dt[i - 1]
        Ie[i] = Ie[i - 1] + dI_dt * dt[i - 1]

    Be = eddy_params.c * Ie

    return Be  # noqa: RET504
