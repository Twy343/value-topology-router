"""Portable excerpts from scripts/first_batch/score.py. Original functions retain their registered bodies."""
import math


def lower_probability(k,n,tail):
    """Invert P_p(X >= k) = tail. Symmetry gives the upper endpoint."""
    if k == 0:
        return 0.0
    coefficients = [(i,math.comb(n,i)) for i in range(k,n+1)]
    lo,hi = 0.0,1.0
    for _ in range(56):
        p = (lo+hi)/2
        mass = math.fsum(b*p**i*(1-p)**(n-i) for i,b in coefficients)
        if mass < tail:
            lo = p
        else:
            hi = p
    return (lo+hi)/2


def event_count(k,n):
    if n == 0:
        return dict(count=k,denominator=0,rate=None,interval95=None,upper95=None)
    return dict(count=k,denominator=n,rate=k/n,
                interval95=[lower_probability(k,n,.025),1-lower_probability(n-k,n,.025)],
                upper95=1-lower_probability(n-k,n,.05))
