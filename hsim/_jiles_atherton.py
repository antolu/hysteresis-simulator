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

    Examples
    --------
    >>> import numpy as np
    >>> from hsim import JilesAthertonParameters, jiles_atherton
    >>> from hsim.generate import discrete_waveform, interpolate_waveform
    >>>
    >>> t, I = discrete_waveform(
    >>>     np.array([1, 1, 1, 1, 1, 1, 1, 1]),
    >>>     np.array([0, 100, 0, -200, 0, 200, 0, -100]),
    >>> )
    >>>
    >>> params = JilesAthertonParameters(
    >>>     a=1195.86, # A/m
    >>>     alpha=0.0013740,
    >>>     c=0.1772,
    >>>     k=2150.43, # A/m
    >>>     Ms=1728184, # A/m
    >>> )
    >>>
    >>> H = I  # assume unit geometry
    >>> B = jiles_atherton(H, params, B0=0.)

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
def L(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:  # noqa: N802
    return 1 / np.tanh(x) - 1 / x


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
    H = H.copy().astype(np.float64)
    M_irr = np.zeros_like(H)
    M = np.zeros_like(H)

    M[0] = B0 / MU0 - H[0]

    delta = np.zeros_like(H)
    dH = np.diff(H)
    delta[1:] = np.sign(dH)

    for i in range(len(H) - 1):
        He = H[i + 1] + alpha * M[i]

        if np.allclose(He, 0.0):
            M[i + 1] = 0.0
            M_irr[i + 1] = 0.0
            continue

        M_an = Ms * L(He / a)
        dM_irr_dH = (M_an - M[i]) / (k * delta[i + 1] - alpha * (M_an - M[i]))
        M_irr[i + 1] = M_irr[i] + dM_irr_dH * dH[i]

        M[i + 1] = c * M_an + (1 - c) * M_irr[i + 1]

    B = MU0 * (H + M)

    return B  # noqa: RET504
