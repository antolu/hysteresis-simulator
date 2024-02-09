from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from hysteresis_simulator.generate import (
    generate_vector_cycle,
    generate_sampled_cycle,
)
from hysteresis_simulator.flatley import flatley_dynamic

# Flatley + eddy currents model for a fully hysteretic magnet


lm = 1

B0 = 0
Bs = 0.9872
Hc = 250 / np.pi * 0.135
k = 5.92 / (250 / np.pi)
p = 4.75
q0 = 0.085
dt = 0.01
roundoff = 0.05

tau = 0.1
tauEM = 0.05
c = 0.1
# --- 1st magnetization curve + major cycle ---
cycle = np.array(
    [[1, 0], [1, 100], [1, 0], [1, -200], [1, 0], [1, 200], [1, 0]]
)
t_norm = 2.8
# --- simple cycle with a plateau ---
# cycle = [1,0; 1,100; 1,0; 1,-100; 1,0];
# t_norm = 3;

# --- example of supercycle --- (WARNING: unphysical drift due to minor asymmetric loops)
# LHC       = [1,0; 1,10; 1,0; 1,-10; 1,0];
# FIXTARG   = [1,0; 1,1; 1,0; 1,4; 2,0; 1,-5; 1,0];
# ZERO      = [1,0; 1,1; 1,0; 1,-1; 1,0;];
# cycle     = [LHC; ZERO; ZERO; ZERO; FIXTARG; ZERO];
# t_norm = 2.8;

# --- go ! ---
x, u = generate_vector_cycle(cycle)
I, t = generate_sampled_cycle(x, u, dt, roundoff)
H = I / lm

plt.plot(u, x, "c-")
plt.plot(t, H, ".b")

B, mur = flatley_dynamic(I, lm, B0, Bs, Hc, k, p, q0, t, tau, tauEM, c)

plt.figure()
plt.plot(I, B, "b-")
plt.title("B(I)")
plt.xlabel("I (A)")
plt.ylabel("B (T)")
plt.grid()

plt.figure()
plt.plot(H, mur)
plt.title("effective permeability")
plt.xlabel("H (A/m)")
plt.ylabel("(-)")
plt.grid()

plt.figure()
plt.plot(t, I, "r-", label="Excitation current I")
plt.ylabel("(A)")
plt.twinx()
plt.ylabel("(A)")
# plt.plot(t, Ie, "m-", label="Eddy current Ie")
plt.xlabel("t (s)")
plt.grid()

# normalization
if t_norm <= 0:
    norm_coeff = np.amax(I) / np.amax(B)
else:
    k = np.argmin(np.abs(t - t_norm)).astype(int)
    norm_coeff = I[k] / B[k]  # type: ignore
Bnorm = B * norm_coeff

plt.figure()
plt.plot(t, I, "b-", label="excitation current")
plt.plot(t, Bnorm, "g-", label="normalized field")
plt.xlabel("t (s)")
plt.ylabel("(A)")
plt.grid()
plt.legend()
plt.show()
