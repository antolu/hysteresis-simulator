"""
Calculates the permeability of a material based on the B-H curve.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = ["MU0", "permeability"]


MU0 = 4 * np.pi * 1e-7  # H/m

CLIP_TOL = 1e-3  # clipping tolerance


def permeability(
    H: npt.NDArray[np.float64],
    B: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Calculates the permeability of a material based on the B-H curve.

    Parameters
    ----------
    B : npt.NDArray[np.float64]
        The magnetic field density.
    H : npt.NDArray[np.float64]
        The magnetic field intensity.

    Returns
    -------
    npt.NDArray[np.float64]
        The permeability of the material.
    """
    H = H.copy()

    # Clip values that are too small to avoid division by zero
    H[np.abs(H) < CLIP_TOL * np.max(np.abs(H))] = np.nan

    mu_r = (1 / MU0 * B / H).astype(np.float64)

    return mu_r  # noqa: RET504
