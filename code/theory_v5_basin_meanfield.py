import numpy as np
from scipy.optimize import brentq
MU, RHO, N = (7/6-0.7)/1.3, 0.3, 40
def pi_u(p):
    s = 1 - RHO*(1-p)
    S = N if abs(1-s) < 1e-12 else (1-s**N)/(1-s)
    return MU*S/(MU*S + (1-MU)*N)
print("pi_u(0)=%.4f pi_u(1)=%.4f" % (pi_u(0), pi_u(1)))
for p in [0.3,0.5,0.6,0.7,0.75,0.8,0.9]:
    print("p0=%.2f -> boundary c=%.3f" % (p, pi_u(p)))
for c in [0.06,0.1,0.15,0.2,0.3]:
    pd = brentq(lambda p: pi_u(p)-c, 0, 1)
    print("c=%.2f unstable p_dagger=%.3f  basin(A)=%.3f" % (c, pd, 1-pd))
