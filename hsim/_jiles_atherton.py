from __future__ import annotations

import os
import pathlib

import numpy as np
import numpy.typing as npt
import oct2py

from ._config import JilesAthertonParameters

__all__ = ["jiles_atherton"]

# Example values...
# a = 470 # A/m
# alpha = 9.38e-4
# c = 0.0889
# k = 483 # A/m
# Ms = 1.48e6 # A/m


MU0 = 4 * np.pi * 1e-7  # H/m

_HERE = pathlib.Path(__file__).parent
_OCTAVE_JA_PATH = os.fspath(_HERE / "_jiles_atherton_m/1_isotropic/")

_OCTAVE_INIT = False


def _maybe_init_octave() -> None:
    global _OCTAVE_INIT  # noqa: PLW0603
    if not _OCTAVE_INIT:
        import shutil

        if shutil.which("octave") is None:
            msg = "Octave not found in PATH. Please install Octave with your package manager."
            raise RuntimeError(msg)
        oct2py.octave.addpath(_OCTAVE_JA_PATH)
        _OCTAVE_INIT = True


def jiles_atherton(
    H: npt.NDArray[np.float64],
    params: JilesAthertonParameters,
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

    _maybe_init_octave()

    return oct2py.octave.JAn_loops(a, k, c, Ms, alpha, H[..., None], 4).flatten()
