from __future__ import annotations

import dataclasses


@dataclasses.dataclass
class SimulationBaseConfig:
    ...


@dataclasses.dataclass
class FlatleyParameters(SimulationBaseConfig):
    """
    Dataclass for Flatley model parameters.
    """

    lm: float
    """ length of magnet [m] """

    B0: float
    """ initial magnetic field [T] """

    Bs: float
    """ saturation magnetic field [T] """

    Hc: float
    """ coercive field [A/m] """

    k: float
    """ material parameter [m/A], slope of central linear part """

    p: float
    """ material parameter [a.u.] """

    q0: float
    """ material parameter [a.u.] """


@dataclasses.dataclass
class EddyCurrentParameters:
    """
    Dataclass for eddy current model parameters.
    """

    tau: float
    """ decay time constant [s] """

    tauEM: float  # noqa: N815
    """ aux decay time constant [s] """

    c: float
    """ transfer function Be/Ie [T/A] """
