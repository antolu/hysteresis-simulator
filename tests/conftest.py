from __future__ import annotations

import pytest

from hysteresis_simulator import EddyCurrentParameters


@pytest.fixture()
def eddy_current_parameters() -> EddyCurrentParameters:
    return EddyCurrentParameters(tau=0.1, tauEM=0.05, c=0.1)


@pytest.fixture()
def lm() -> float:
    return 1.0


@pytest.fixture()
def B0() -> float:  # noqa: N802
    return 0.0


@pytest.fixture()
def fs() -> float:
    return 100.0


@pytest.fixture()
def roundoff() -> float:
    return 0.05
