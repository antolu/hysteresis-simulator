# Basic (rate-independent) Flatley B(H) model
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from hysteresis_simulator import FlatleyParameters, flatley, permeability
from hysteresis_simulator.generate import discrete_waveform, interpolate_waveform

B0 = 0
Bs = 0.9872
Hc = 250 / np.pi * 0.135
k = 5.92 / (250 / np.pi)
p = 4.75
q0 = 0.085
dt = 0.01
roundoff = 0.05

# --- simple unipolar cycle with a plateau ---
cycle = np.array([[1, 0], [1, 100], [1, 0], [1, -100], [1, 0]])
# ---- stability of unipolar cycles ----------
# cycle = [1,100; 1,-98; 1,98; 1,-98; 1,98; 1,-98; 1,98];

# --- 1st magnetization curve + major cycle ---
# cycle = [1,100; 1,-200; 1,200];  # argument in generateVectorCycle()

# --- 1st magnetization curve + FORC + minor loops ---
cycle = np.array(
    [
        [1, 100],
        [1, -100],
        [1, 20],
        [1, -20],
        [1, 20],
        [1, -20],
        [1, 20],
        [1, -20],
        [1, 20],
        [1, -20],
    ]
)
# --- minor loop test ---
# cycle = [1,100; 1,-100; 1,20; 1,-20]

# ----- downwards reversal curve sequence -------------------
# cycle = [1,100; 1,-200; 1,200; 1,-50; 1,50; 1,-80; 1,80; 1,-100; 1,100; 1,-120; 1,120 ];

# --- stepwise magnetization curve ---
# [x, u] = generateStepwiseMagnetizationVectorCycle(100,5,100,1,true);

# --- stepwise AC demagnetization ---
# [x,u]  = generateDegaussingVectorCycle(100,1,2/3,100,1,true);

# --- go ! ---- (comment out generateVectorCycle/generateSampledCycle as needed)
x, u = discrete_waveform(cycle[:, 0], cycle[:, 1])

t, H = interpolate_waveform(x, u, 1.0 / dt, roundoff=roundoff)

plt.figure()
plt.plot(x, u, "c-")
plt.plot(t, H, ".b")

flatley_params = FlatleyParameters(Bs=Bs, Hc=Hc, k=k, p=p, q0=q0)

B = flatley(H, flatley_params, B0)
mur = permeability(H, B)
plt.figure()
plt.plot(H, B)
plt.title("B(H)")
plt.xlabel("H (A/m)")
plt.ylabel("B (T)")
plt.grid()

plt.figure()
plt.plot(H, mur)
plt.title("permeability")
plt.xlabel("H (A/m)")
plt.ylabel("mu rel.")
plt.grid()

Bnorm = B * np.amax(H) / np.amax(B)
plt.figure()
plt.plot(H, "b")
plt.plot(Bnorm, "m")
plt.title("normalized field")
plt.xlabel("t (-)")
plt.ylabel("H (A/m)")
plt.grid()

plt.show()

# for the dynamic version
# plt.figure()
# plt.plot(I, B, "b-")
# plt.title("B(I)")
# plt.xlabel("I (A)")
# plt.ylabel("B (T)")
# plt.grid()
#
# plt.figure()
# plt.plot(H, mur)
# plt.title("effective permeability")
# plt.xlabel("H (A/m)")
# plt.ylabel("(-)")
# plt.grid()
#
# plt.figure()
# plt.plot(t, I, "r-")
# plt.ylabel("(A)")
# plt.twinx()
# plt.ylabel("(A)")
# plt.plot(t, Ie, "m-")
# plt.legend(np.array(["Excitation current I", "Eddy current Ie"]))
# plt.xlabel("t (s)")
# plt.grid()
#
# # normalization
# if t_norm <= 0:
#     norm_coeff = np.amax(I) / np.amax(B)
# else:
#     k = np.argmin(np.abs(t - t_norm)).astype(int)
#     norm_coeff = I[k] / B[k]
# Bnorm = B * norm_coeff
#
# plt.figure()
# plt.plot(t, I, "b-")
# plt.plot(t, Bnorm, "g-")
# plt.legend("excitation current", "normalized field")
# plt.xlabel("t (s)")
# plt.ylabel("(A)")
# plt.grid()
