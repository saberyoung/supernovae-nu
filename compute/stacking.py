"""One common event sample, one mixture signal fraction; no product of source likelihoods."""
import numpy as np
from scipy.optimize import brentq


def log_lambda(r, N, ns):
    r = np.asarray(r, float)
    if len(r) > N or not (0 <= ns < N) or not np.all(np.isfinite(r)) or np.any(r < 0):
        raise ValueError('invalid mixture ratios / event count / signal fraction')
    return float(np.log1p(ns/N*(r-1)).sum() + (N-len(r))*np.log1p(-ns/N))


def fit_stack(r, N):
    r = np.asarray(r, float)
    if len(r) > N or np.any(r < 0) or not np.all(np.isfinite(r)) or N < 1:
        raise ValueError('invalid mixture ratios')
    r = r[r > 0]  # other events have R=0, including omitted events
    x = (r-1)/N
    def deriv(ns):
        return np.sum(x/(1+ns*x)) - (N-len(r))/(N-ns)
    upper = min(1000., N*(1-1e-9))  # same ns cap as original source likelihood
    ns = 0. if deriv(0) <= 0 else (upper if deriv(upper) >= 0 else brentq(deriv, 0., upper))
    return {'ns': float(ns), 'ts': max(0., 2*log_lambda(r,N,ns)), 'cap_hit': bool(ns==upper)}


if __name__ == '__main__':
    # Same events may be in more than one source's spatial selection.
    from scipy.optimize import minimize_scalar
    a=np.array([0.,2000.,0.,400.,0.]); b=np.array([0.,3000.,0.,0.,1200.]); r=.3*a+.7*b
    v=fit_stack(r, 1000)
    fit=minimize_scalar(lambda n:-log_lambda(r,1000,n),bounds=(0,999),method='bounded')
    assert abs(v['ns']-fit.x)<1e-4
    assert abs(v['ts']+2*fit.fun)<1e-8
    assert fit_stack(np.zeros(5),1000)['ts']==0
    assert abs(log_lambda(r,1000,1)-log_lambda(r[r>0],1000,1))<1e-12
    print('Synthetic event-mixture likelihood tests: PASS')
