"""
Module for sampling cycles for the hysteresis simulations
"""

from __future__ import annotations

import dataclasses
import typing

import numpy as np
import numpy.typing as npt

from . import connect, generate

__all__ = [
    "CycleSettingsSampler",
    "FlattopSettingsSampler",
    "InjectionSettingsSampler",
    "RampSettingsSampler",
    "beta",
    "choice",
    "default_settings",
    "sample_cycle",
    "sample_cycles",
    "set_rng",
    "set_rng_seed",
    "uniform",
]


RNG = np.random.default_rng()


ReturnFloat = typing.Callable[[], float]


def set_rng_seed(seed: int) -> None:
    """
    Set the seed of the random number generator.

    Parameters
    ----------
    seed : int
        The seed value.
    """
    global RNG  # noqa: PLW0603
    RNG = np.random.default_rng(seed)


def set_rng(seed: np.random.Generator) -> None:
    """
    Set the random number generator.

    Parameters
    ----------
    seed : np.random.Generator
        The random number generator.
    """
    global RNG  # noqa: PLW0603
    RNG = seed


def sample_cycles(
    settings_sampler: CycleSettingsSampler,
    total_seconds: float,
    sample_random_gap: ReturnFloat | None = None,
    p_random_gap: float = 0.9,
) -> tuple[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]], list[slice]]:
    """
    Sample a sequence of cycles with random gaps between them.
    A random gap can only be added if the :code:`sample_random_gap` argument is provided,
    and :code:`p_random_gap` is greater than 0.

    Arguments
    ---------
    settings_sampler : CycleSettingsSampler
        Settings container for sampling each indivual cycle.
    total_seconds : float
        The minimum total length of the sequence in seconds. The actual length can be longer if the last cycle is not
        finished.
    sample_random_gap : ReturnFloat | None
        A callable with no arguments that returns the length of the random gap in seconds.
    p_random_gap : float
        The probability of adding a random gap between cycles.

    Returns
    -------
    cycle : tuple[np.ndarray, np.ndarray]
        The time and current values of the cycles.
    slices : list[slice]
        The indices of the cycles in the full sequence.
    """
    cycle = []

    t = 0.0
    end_current = 0.0
    indices: list[slice] = []
    while t < total_seconds:
        next_cycle_t, next_cycle_i = sample_cycle(settings_sampler, I0=end_current)
        cycle_length = next_cycle_t[-1]

        indices.append(slice(int(t * 1000), int(t * 1000 + cycle_length)))
        t += cycle_length / 1e3

        end_current = next_cycle_i[-1]

        next_cycle_i = next_cycle_i[1:]
        next_cycle_t = next_cycle_t[1:]

        cycle.append((next_cycle_t, next_cycle_i))

        if sample_random_gap is not None and RNG.random() < p_random_gap:
            random_gap = sample_random_gap()

            indices.append(slice(int(t * 1000), int(t * 1000 + random_gap)))
            t += random_gap / 1e3
            gap = generate.discrete_waveform(np.array([random_gap]), np.array([0.0]))
            gap[1][:] = end_current

            cycle.append(gap)

            # print(cycle[-1])

    # convert ms to s
    cycle = [(t / 1e3, i) for t, i in cycle]

    return connect.chain_cycles(*cycle), indices


def sample_cycle(  # noqa: PLR0914
    settings_sampler: CycleSettingsSampler, I0: float = 0.0
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Sample a single cycle with random parameters.

    Arguments
    ---------
    settings_sampler : CycleSettingsSampler
        Settings container for sampling the cycle.
    I0 : float
        The initial current value. The final current value is determined by the cycle settings.

    Returns
    -------
    t : np.ndarray
        The time points of the waveform.
    H : np.ndarray
        The current values of the waveform.
    """
    cycle_length = settings_sampler.sample_cycle_length()

    injection_length = cycle_length * settings_sampler.sample_injection_length()
    ramp_up_length = cycle_length * settings_sampler.sample_ramp_up_length()
    plateau_length = cycle_length * settings_sampler.sample_plateau_length()
    ramp_down_length = cycle_length * settings_sampler.sample_ramp_down_length()

    dI = 0.0

    flattop = settings_sampler.sample_flattop()
    end_current = settings_sampler.sample_end_current()

    injection = sample_injection_plateau(
        injection_length, settings_sampler.injection_settings, I0
    )
    dI += injection[:, 1].sum()

    delta_I_up = flattop - dI - I0
    ramp_up = sample_ramp_up(
        ramp_up_length, delta_I_up, settings_sampler.ramp_up_settings
    )
    if ramp_up.size == 0:
        msg = f"Ramp up is empty: delta_I_up: {delta_I_up}, dI: {dI}, I0: {I0}"
        raise ValueError(msg)
    dI += ramp_up[:, 1].sum()

    plateau = sample_flattop(plateau_length, settings_sampler.flattop_settings)
    dI += plateau[:, 1].sum()

    ramp_down = sample_ramp_down(
        ramp_down_length, -(dI - end_current + I0), settings_sampler.ramp_down_settings
    )
    dI += np.cumsum(ramp_down[:, 1])[-1]

    cycle: npt.NDArray[np.float64] = np.concatenate(
        ([[1, I0]], injection, ramp_up, plateau, ramp_down)  # type: ignore[arg-type]
    )

    t, I = generate.discrete_waveform(cycle[:, 0], cycle[:, 1])  # noqa: E741

    if I.max() > settings_sampler.Imax:
        I = I / I.max() * settings_sampler.Imax  # noqa: E741

    return t, I


def sample_beta(
    interval: tuple[float, float],
    alpha: float,
    beta: float,
) -> float:
    return RNG.beta(alpha, beta) * (interval[1] - interval[0]) + interval[0]


def sample_uniform(
    interval: tuple[float, float],
) -> float:
    return RNG.uniform(*interval)


def beta(
    interval: tuple[float, float],
    alpha: float,
    beta: float,
) -> ReturnFloat:
    def fn() -> float:
        return RNG.beta(alpha, beta) * (interval[1] - interval[0]) + interval[0]

    return fn


def uniform(
    interval: tuple[float, float],
) -> ReturnFloat:
    def fn() -> float:
        return RNG.uniform(*interval)

    return fn


def choice(
    values: list[float],
) -> ReturnFloat:
    def fn() -> float:
        return RNG.choice(values)

    return fn


@dataclasses.dataclass
class InjectionSettingsSampler:
    p_injection_plateau: float = 0.1
    """ The probability of having an injection plateau (instead of sampling a flat current). """
    sample_plateau_current: ReturnFloat = dataclasses.field(
        default_factory=lambda: uniform((200, 400))
    )  # A
    """ The current value of the injection plateau. """

    sample_plateau_ramp: ReturnFloat = dataclasses.field(
        default_factory=lambda: uniform((500, 1000))
    )  # A/s
    """ Sample the ramp rate to reach the injection plateau (A/s). """

    sample_plateau_change: ReturnFloat = dataclasses.field(
        default_factory=lambda: uniform((-20, 20))
    )  # A/s
    """ Sample the possible current change during the injection plateau (A/s). """

    p_flat_plateau: float = 1.0
    """ The probability of having a completely flat injection plateau. """

    sample_plateau_section_length: ReturnFloat = dataclasses.field(
        default_factory=lambda: beta((1e-5, 1.0), alpha=1.4, beta=4.0)
    )
    """ Sample the length of the sections in the injection plateau if not flat. """


@dataclasses.dataclass
class RampSettingsSampler:
    sample_ramp: ReturnFloat = dataclasses.field(
        default_factory=lambda: uniform((1000, 3000))
    )  # A/s
    """ Sample the ramp rate (A/s). """

    sample_section_length: ReturnFloat = dataclasses.field(
        default_factory=lambda: beta((1e-5, 1.0), alpha=1.3, beta=6.0)
    )
    """ Sample the length of the sections in the ramp. """

    slope_max: float = 4000
    """ The maximum slope of the ramp (A/s). """

    force_ramp_up_length: bool = False
    """ If True, the ramp up will be stretched to reach the end current. """

    force_ramp_end_current: bool = False
    """ If True, the ramp will be scaled to reach the end current. """


@dataclasses.dataclass
class FlattopSettingsSampler:
    p_true_flat: float = 1.0
    """ The probability of having a completely flat flattop. """

    p_ramp_up_only: float = 1.0
    """ The probably of only allowing ramp ups (no down at) the flat top. """

    sample_plateau_change: ReturnFloat = dataclasses.field(
        default_factory=lambda: beta((-20, 20), alpha=2.0, beta=2.0)
    )  # A/s
    """ Sample the possible current change during the flattop (A/s). """


@dataclasses.dataclass
class CycleSettingsSampler:
    """
    Settings container for sampling a cycle.
    """

    Imax: float = 5800.0
    """ The maximum current amplitude (A). """

    sample_flattop: ReturnFloat = dataclasses.field(
        default_factory=lambda: beta((1000, 5800), alpha=1.6, beta=0.95)
    )
    """ Sample the current value of the flattop (A). """

    sample_end_current: ReturnFloat = dataclasses.field(
        default_factory=lambda: uniform((0, 200))
    )
    """ Sample the final current value of the cycle (A). """

    sample_cycle_length: ReturnFloat = dataclasses.field(
        default_factory=lambda: uniform((3600, 24000))
    )
    """ Sample the length of the cycle (s). """

    sample_injection_length: ReturnFloat = dataclasses.field(
        default_factory=lambda: uniform((0.15, 0.4))
    )
    """ Sample the length of the injection plateau (s). """

    sample_ramp_up_length: ReturnFloat = dataclasses.field(
        default_factory=lambda: uniform((0.2, 0.4))
    )
    """ Sample the length of the ramp up (s). """

    sample_plateau_length: ReturnFloat = dataclasses.field(
        default_factory=lambda: uniform((0.05, 0.3))
    )
    """ Sample the length of the flattop (s). """

    sample_ramp_down_length: ReturnFloat = dataclasses.field(
        default_factory=lambda: uniform((0.05, 0.2))
    )
    """ Sample the length of the ramp down (s). """

    injection_settings: InjectionSettingsSampler = dataclasses.field(
        default_factory=InjectionSettingsSampler
    )
    """ The settings for sampling the injection plateau. """

    ramp_up_settings: RampSettingsSampler = dataclasses.field(
        default_factory=lambda: RampSettingsSampler(
            sample_ramp=beta((1000, 3000), alpha=2.0, beta=3.0),
        )
    )
    """ The settings for sampling the ramp up. """
    ramp_down_settings: RampSettingsSampler = dataclasses.field(
        default_factory=lambda: RampSettingsSampler(
            sample_ramp=beta((2000, 4000), alpha=2.0, beta=5.0),
            force_ramp_end_current=True,
        )
    )
    """ The settings for sampling the ramp down. """

    flattop_settings: FlattopSettingsSampler = dataclasses.field(
        default_factory=FlattopSettingsSampler
    )
    """ The settings for sampling the flattop. """


default_settings = CycleSettingsSampler(
    sample_cycle_length=beta((3600, 24000), alpha=1.4, beta=4.0),
    sample_injection_length=beta((0.15, 0.4), alpha=1.4, beta=4.0),
    sample_plateau_length=beta((0.05, 0.3), alpha=4.0, beta=1.8),
    sample_flattop=beta((500, 5800), alpha=1.6, beta=0.95),
    injection_settings=InjectionSettingsSampler(
        sample_plateau_change=beta((-10, 20), alpha=2.0, beta=2.0),
        p_injection_plateau=0.9,
        p_flat_plateau=0.1,
    ),
    ramp_up_settings=RampSettingsSampler(
        sample_ramp=beta((1000, 3000), alpha=2.0, beta=3.0),
        sample_section_length=beta((1e-5, 0.5), alpha=1.3, beta=6.0),
    ),
    ramp_down_settings=RampSettingsSampler(
        sample_ramp=beta((2000, 4000), alpha=2.0, beta=5.0),
        sample_section_length=beta((1e-5, 1.0), alpha=5.0, beta=2.4),
        force_ramp_end_current=True,
    ),
    flattop_settings=FlattopSettingsSampler(p_true_flat=0.1),
)


def sample_injection_plateau(
    plateau_length: float,
    injection_settings: InjectionSettingsSampler,
    I0: float = 0.0,
) -> npt.NDArray[np.float64]:
    """
    Samples an injection plateau with random current changes.

    Parameters
    ----------
    plateau_length : float
        The length of the plateau in seconds.
    injection_settings : InjectionSettingsSampler
        The settings for sampling the injection plateau.

    Returns
    -------
    cycle : np.ndarray
        A 2D array with the time and current changes for each section of the cycle.
        The total current change is the sum of the current changes in each section.
    """
    cycle = []

    # small chance that the injection does not have a ramp
    if RNG.random() > injection_settings.p_injection_plateau:
        cycle.append([plateau_length, 0.0])
        return np.array(cycle)

    # sample the injection plateau current and ramp up to reach it
    plateau = injection_settings.sample_plateau_current() - I0
    plateau_ramp = injection_settings.sample_plateau_ramp()
    plateau_ramp_time = plateau / plateau_ramp * 1e3  # s to ms

    cycle.append([plateau_ramp_time, plateau])

    # small chance that the injection plateau is completely flat
    if RNG.random() < injection_settings.p_flat_plateau:
        cycle.append([plateau_length - plateau_ramp_time, 0.0])

        return np.array(cycle)

    t_total = plateau_ramp_time
    total_dI = plateau

    # fill the rest of the plateau with random current changes
    while t_total < plateau_length:
        section_length = (
            plateau_length * injection_settings.sample_plateau_section_length()
        )
        t_total += section_length

        if RNG.random() < injection_settings.p_flat_plateau:
            cycle.append([section_length, 0.0])
            continue

        slope = injection_settings.sample_plateau_change()
        dI = slope * section_length / 1e3

        if total_dI + dI < 0:  # do not go below the initial current
            dI = plateau - total_dI

        cycle.append([section_length, dI])

    cycle_np = np.array(cycle)

    cycle_np[:, 0] = np.round(cycle_np[:, 0], 3)

    return cycle_np


def sample_flattop(
    flattop_length: float,
    settings: FlattopSettingsSampler,
) -> npt.NDArray[np.float64]:
    """
    Samples a flattop with random current changes.

    Parameters
    ----------
    flattop_length : float
        The length of the flattop in seconds.
    settings : FlattopSettingsSampler
        The settings for sampling the flattop.

    Returns
    -------
    cycle : np.ndarray
        A 2D array with the time and current changes for each section of the cycle.
        The total current change is the sum of the current changes in each section.
    """
    cycle = []

    if RNG.random() < settings.p_true_flat:
        cycle.append([flattop_length, 0.0])
        return np.array(cycle)

    t_total = 0.0
    while t_total < flattop_length:
        section_length = sample_beta((5e-3, flattop_length), alpha=1.3, beta=10.0)
        t_total += section_length

        slope = settings.sample_plateau_change()
        if RNG.random() < settings.p_ramp_up_only:
            slope = np.abs(slope)

        dI = slope * section_length / 1e3

        cycle.append([section_length, dI])

    cycle_np = np.array(cycle)

    cycle_np[:, 0] = np.round(cycle_np[:, 0], 3)

    return cycle_np


def sample_ramp_up(
    ramp_up_length: float,
    ramp_end: float,
    settings: RampSettingsSampler,
    I0: float = 0.0,
) -> npt.NDArray[np.float64]:
    """
    Samples a ramp up with random current changes.

    Parameters
    ----------
    ramp_up_length : float
        The length of the ramp up in seconds. The actual length can be longer
        if the ramp up does not reach the end current.
    ramp_end : float
        The final current value of the ramp up.
    settings : RampSettingsSampler
        The settings for sampling the ramp up.
    I0 : float
        The initial current value.
    """
    cycle = []

    t_total = 0.0
    total_dI = I0

    while t_total < ramp_up_length and total_dI < ramp_end:
        section_length = ramp_up_length * settings.sample_section_length()

        slope = settings.sample_ramp()
        dI = slope * section_length / 1e3

        cycle.append([section_length, dI])

        t_total += section_length
        total_dI += dI

    # if the ramp up did not reach the end current, add a section to reach it
    if total_dI < ramp_end and t_total > ramp_up_length:
        slope = sample_uniform((settings.slope_max / 2, settings.slope_max))
        section_length = (ramp_end - total_dI) / slope * 1e3

        cycle.append([section_length, ramp_end - total_dI])
        total_dI += ramp_end - total_dI

    # if the ramp up was too short, stretch all sections to reach the end current
    if t_total < 0.9 * ramp_up_length or settings.force_ramp_up_length:
        for step in cycle:
            step[0] = ramp_up_length * step[0] / t_total

    # if total dI is more than 10% over the end current, trim the ramp up
    if total_dI > 1.02 * ramp_end or settings.force_ramp_end_current:
        for step in cycle:
            step[1] = ramp_end * step[1] / total_dI

    cycle_np = np.array(cycle)

    cycle_np[:, 0] = np.round(cycle_np[:, 0], 3)

    return cycle_np


def sample_ramp_down(
    ramp_length: float,
    ramp_end: float,
    settings: RampSettingsSampler,
    I0: float = 0.0,
) -> npt.NDArray[np.float64]:
    """
    Samples a ramp down with random current changes. THe ramp down is a mirror image of the ramp up.

    Parameters
    ----------
    ramp_length : float
        The length of the ramp down in seconds.
    ramp_end : float
        The final current value of the ramp down.
    settings : RampSettingsSampler
        The settings for sampling the ramp down.
    I0 : float
        The initial current value.
    """
    # the ramp down is a mirror image of the ramp up
    ramp_up = sample_ramp_up(
        ramp_length,
        -ramp_end,
        settings=settings,
        I0=I0,
    )

    # reverse the sign of the current changes to get a ramp down
    ramp_up[:, 1] = -ramp_up[:, 1]

    # add a small random gap after
    gap_length = sample_beta((0.1, 0.4), alpha=1.4, beta=4.0)
    return np.concatenate((ramp_up, [[gap_length, 0.0]]))  # type: ignore[arg-type]
