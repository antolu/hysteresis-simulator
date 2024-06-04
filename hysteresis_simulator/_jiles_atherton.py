from __future__ import annotations

import numpy as np
import numpy.typing as npt
from numba import njit

from ._config import JilesAthertonParameters

__all__ = ["jiles_atherton"]

# Example values...
# a = 470 # A/m
# alpha = 9.38e-4
# c = 0.0889
# k = 483 # A/m
# Ms = 1.48e6 # A/m


# ToDo:
# Add eddy currents

MU0 = 4 * np.pi * 1e-7  # H/m


def jiles_atherton(
    H: npt.NDArray[np.float64],
    params: JilesAthertonParameters,
    B0: float = 0.0,
) -> np.ndarray:
    """
    Calculates magnetisation M and B for given H and material parameters a,alpha,c,k,Ms. Currently assumes that all cycles start at H=0.
    To be changed n case.

    Parameters
    ----------
    H : npt.NDArray[np.float64]
        The magnetic field intensity.
    params : JilesAthertonParameters
        Simulation parameters.
    B0 : float
        Initial magnetic induction [T].

    Returns
    -------
    B, the magnetic field density.
    """
    a = params.a
    alpha = params.alpha
    c = params.c
    k = params.k
    Ms = params.Ms

    return _jiles_atherton(H, B0, a=a, alpha=alpha, c=c, k=k, Ms=Ms)


@njit
def _jiles_atherton(  # noqa: PLR0913
    H: npt.NDArray[np.float64],
    B0: float,
    *,
    a: float,
    alpha: float,
    c: float,
    k: float,
    Ms: float,
) -> np.ndarray:
    """
    For parameter documentation refer to :func:`jiles_atherton` and :class:`JilesAthertonParameters`.
    """
    M_an = np.zeros_like(H)
    dM_irr_dH = np.zeros_like(H)
    M_irr = np.zeros_like(H)
    M = np.zeros_like(H)
    B = np.zeros_like(H)

    delta = np.zeros_like(H)
    delta[1:] = np.sign(H[1:] - H[:-1])

    B[0] = B0
    M[0] = B0 / MU0 - H[0]

    for i in range(len(H) - 1):
        M_an[i + 1] = Ms * (
            1 / np.tanh((H[i + 1] + alpha * M[i]) / a) - a / (H[i + 1] + alpha * M[i])
        )
        dM_irr_dH[i + 1] = (M_an[i + 1] - M[i]) / (
            k * delta[i + 1] - alpha * (M_an[i + 1] - M[i])
        )
        M_irr[i + 1] = M_irr[i] + dM_irr_dH[i + 1] * (H[i + 1] - H[i])
        M[i + 1] = c * M_an[i + 1] + (1 - c) * M_irr[i + 1]
        B[i + 1] = MU0 * (H[i] + M[i])

    return B
