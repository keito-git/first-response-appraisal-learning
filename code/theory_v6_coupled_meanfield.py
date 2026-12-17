import numpy as np
MU,RHO,N=(7/6-0.7)/1.3,0.3,40
def S(s): return N if abs(1-s)<1e-12 else (1-s**N)/(1-s)
def pi_u(p,lam):
    sv=(1-lam)*(1-RHO*(1-p)); ss=1-lam
    return MU*S(sv)/(MU*S(sv)+(1-MU)*S(ss))
def U(p,lam):  # avg informed fraction among vulnerable over episode
    sv=(1-lam)*(1-RHO*(1-p)); return 1-S(sv)/N
def Uend(p,lam):
    sv=(1-lam)*(1-RHO*(1-p)); return 1-sv**N
for lam in [0,0.02,0.05,0.1,0.3]:
    print("lam=%.2f pi_u(p=1)=%.3f pi_u(p=0)=%.3f U(p=1)=%.3f Uend(p=1)=%.3f U(p=0)=%.3f"%(lam,pi_u(1,lam),pi_u(0,lam),U(1,lam),Uend(1,lam),U(0,lam)))
