import numpy as np
from matplotlib import pyplot as plt

from hysteresis_simulator.generate import (
    generate_vector_cycle,
    generate_sampled_cycle,
)

#Example values...
# a = 470 # A/m
# alpha = 9.38e-4
# c = 0.0889
# k = 483 # A/m
# Ms = 1.48e6 # A/m


#ToDo:
#Add eddy currents

def simulate(H:np.ndarray,a:float,alpha:float,c:float,k:float,Ms:float)->np.ndarray:
    '''
    Calculates magnetisation M and B for given H and material parameters a,alpha,c,k,Ms. Currently assumes that all cycles start at H=0.
    To be changed n case.
    Parameters
    ----------
    H
    a
    alpha
    c
    k
    Ms

    Returns
    -------
    B, the magnetic field density.
    '''
    Man = [0]
    dMirrdH = [0]
    Mirr = [0]
    M = [0]
    B = [0]

    mu0 = 4 * np.pi * 1e-7  # H/m

    delta = [0]
    for i in range(len(H) - 1):
            delta.append(np.sign((H[i+1]-H[i]))*1.)

    for i in range(len(H)-1):
        Man.append(Ms * (1 / np.tanh((H[i + 1] + alpha * M[i]) / a) - a / (H[i + 1] + alpha * M[i])))
        dMirrdH.append((Man[i+1] - M[i]) / (k * delta[i+1] - alpha * (Man[i + 1] - M[i])))
        Mirr.append(Mirr[i] + dMirrdH[i + 1] * (H[i+1] - H[i]))
        M.append(c * Man[i + 1] + (1 - c) * Mirr[i + 1])
        B.append(mu0*(H[i]+M[i]))
    return np.array(B)




if __name__ == "__main__":

    # For iron core
    a = 1195.86  # A/m
    alpha = 0.0013740
    c = 0.1772
    k = 2150.43  # A/m
    Ms = 1728184  # A/m

    cycle = np.array(
        [[0.5, 10000],[0.2,0], [1, -20000], [0.2,0],[1,20000],[0.2,0],[1,-20000]])

    dt = 0.01
    roundoff = 0.05
    lm = 1

    x, u = generate_vector_cycle(cycle)
    I, t = generate_sampled_cycle(x, u, dt, roundoff)
    H = I / lm


    B = simulate(H=H, a=a, alpha=alpha, c=c, k=k, Ms=Ms)

    plt.figure()
    plt.plot(H, B)
    plt.ylabel("B [T]")
    plt.xlabel("H [A/m]")
    plt.figure()
    plt.plot(H)
    plt.xlabel("t [a.u.]")
    plt.ylabel("H [A/m]")

    plt.show()