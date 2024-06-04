from __future__ import annotations

import numpy as np
import numpy.typing as npt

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

    Returns
    -------
    B, the magnetic field density.
    """
    a = params.a
    alpha = params.alpha
    c = params.c
    k = params.k
    Ms = params.Ms

    return _jiles_atherton(H, a, alpha, c, k, Ms)


def _jiles_atherton(  # noqa: PLR0913
    H: npt.NDArray[np.float64],
    a: float,
    alpha: float,
    c: float,
    k: float,
    Ms: float,
) -> np.ndarray:
    """
    For parameter documentation refer to :func:`jiles_atherton` and :class:`JilesAthertonParameters`.
    """

    M_an = [0.0]
    dMirrdH = [0.0]
    Mirr = [0.0]
    M = [0.0]
    B = [0.0]

    delta = [0]
    for i in range(len(H) - 1):
        delta.append(np.sign(H[i + 1] - H[i]) * 1.0)  # noqa: PERF401

    for i in range(len(H) - 1):
        M_an.append(
            Ms
            * (
                1 / np.tanh((H[i + 1] + alpha * M[i]) / a)
                - a / (H[i + 1] + alpha * M[i])
            )
        )
        dMirrdH.append(
            (M_an[i + 1] - M[i]) / (k * delta[i + 1] - alpha * (M_an[i + 1] - M[i]))
        )
        Mirr.append(Mirr[i] + dMirrdH[i + 1] * (H[i + 1] - H[i]))
        M.append(c * M_an[i + 1] + (1 - c) * Mirr[i + 1])
        B.append(MU0 * (H[i] + M[i]))

    return np.array(B)
