Package usage
=============

The :code:`hysteresis-simulator` package is used to simulate hysteresis behavior of
a magnet using the Flatley model: https://ntrs.nasa.gov/citations/19950021380.

The package is centered around the :func:`hsim.flatley` function, which when given parameters
:class:`hsim.FlatleyParameters`, and optionally :class:`hysteresis_simulator.EddyCurrentParameters`, will brute force
integrate the Flatley ODE for a given input current $I$, and optionally time steps $t$ and return
an equivalently long array of magnetic field $B$.


-------
Example
-------

.. code-block::

    import numpy as np
    import matplotlib.pyplot as plt

    from hysteresis_simulator import FlatleyParameters, EddyCurrentParameters, flatley, generate, permeability

    # Define the parameters for the Flatley model

    cycle_dt = np.array([1, 1, 1, 1, 1, 1, 1, 1])
    cycle_I = np.array([0, 100, 0, -200, 0, 200, 0, -100])

    time, current = generate.discrete_waveform(cycle_dt, cycle_I)

    # interpolate and round the edges
    t, I = generate.interpolate_waveform(time, current, fs=1000, roundoff=0.05)

    params = FlatleyParameters(
        Bs=1.0,   # T, saturation magnetic field
        Hc=1.0,   # A/m, coercive field
        k=1.0,    # m/A, slop of central linear part
        p=1.0,    # dimensionless, material parameter
        q0=1.0,   # dimensionless, material parameter
    )

    eddy_params = EddyCurrentParameters(
       tau=1.0,   # s, time constant
       tauEM=1.0, # s, aux time constant
       c=1.0,     # T/A, transfer function Be/Ie
    )

    lm = 1.0,   # m, length of the magnet
    H = I / lm,  # A/m, magnetic field

    B0=0.0,   # T, initial magnetic field

    B = flatley(I, params, B0=B0)
    B += eddy_current(I, t, eddy_params)
    mu_r = permeability(H, B)

    fig, (ax1, ax2) = plt.subplots(2, 1)

    ax1.plot(I, B)  # plot the hysteresis curve

    ln = ax2.plot(t, I, label="current")  # plot the input current
    ax3 = ax2.twinx()
    ln += ax3.plot(t, B, label="field")  # plot the output magnetic field

    ax2.legend(ln)

    plt.show()
