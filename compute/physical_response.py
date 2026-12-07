"""Finite-band fluence, effective area and conditional energy/time sampling."""
from pathlib import Path
import hashlib, json, re
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import kstest
HERE=Path(__file__).resolve().parent
ERG_PER_GEV=1.602176634e-3
MPC_CM=3.0856775814913673e24
BANDS={'1-100_TeV':(1e3,1e5),'0.1_TeV-100_PeV':(1e2,1e8)}
TIMES={'peak_10d':(0.,10.),'peak_30d':(0.,30.),'peak_100d':(0.,100.),'early_minus30d_5d':(-30.,5.),'late_plus60d_30d':(60.,30.),'late_plus100d_30d':(100.,30.)}

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def dump(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def numbers(path,n):
    # Public IceTracks release tables have a header and fixed numeric columns.
    rows=[]; headers=[]
    for line in path.read_text().splitlines():
        s=line.strip()
        if not s:continue
        fields=re.split(r'[,\s]+',s)
        try:v=[float(x) for x in fields]
        except ValueError:
            if rows and not s.startswith('#'):raise ValueError(f'Non-numeric row in {path}: {s[:100]}')
            headers.append(s);continue
        if len(v)!=n:raise ValueError(f'{path}: expected {n} columns, got {len(v)}')
        rows.append(v)
    a=np.asarray(rows,float)
    if a.ndim!=2 or a.shape[1]!=n or not np.isfinite(a).all():raise ValueError(f'Invalid numeric table {path}')
    return a,headers

def merge_intervals(a):
    a=np.asarray(a,float)
    if a.ndim!=2 or a.shape[1]!=2 or np.any(a[:,1]<=a[:,0]):raise ValueError('Invalid uptime intervals')
    merged=[]
    for l,h in sorted(a.tolist()):
        if merged and l<=merged[-1][1]:merged[-1][1]=max(h,merged[-1][1])
        else:merged.append([l,h])
    return np.asarray(merged)

def integral(l,h,p):
    """Integral E^p dE on positive bounds, zero on empty overlaps."""
    l=np.asarray(l,float);h=np.asarray(h,float);lo=np.maximum(l,1e-300);hi=np.maximum(h,lo)
    if abs(p+1)<1e-12:val=np.log(hi/lo)
    else:val=(hi**(p+1)-lo**(p+1))/(p+1)
    return np.where(h>l,val,0.)

def setup_aeff(a):
    if np.any(a[:,1]<=a[:,0]) or np.any(a[:,3]<=a[:,2]) or np.any(a[:,4]<0):raise ValueError('Bad Aeff bounds/values')
    db=np.unique(a[:,2:4],axis=0); eb=np.unique(a[:,:2],axis=0)
    if db.shape!=(50,2) or eb.shape!=(34,2) or len(a)!=50*34:raise ValueError(f'Expected frozen 50 x 34 response grid, got {db.shape}, {eb.shape}, {len(a)}')
    if not np.allclose(db[:-1,1],db[1:,0]) or not np.allclose(eb[:-1,1],eb[1:,0]):raise ValueError('Non-contiguous Aeff bins')
    if not np.allclose([db[0,0],db[-1,1]],[-90,90]) or not np.isclose(eb[0,0],2):raise ValueError('Aeff axis units/order not recognized')
    mat=np.full((len(db),len(eb)),np.nan)
    for e0,e1,d0,d1,eff in a:
        j=np.flatnonzero((db[:,0]==d0)&(db[:,1]==d1));k=np.flatnonzero((eb[:,0]==e0)&(eb[:,1]==e1))
        if len(j)!=1 or len(k)!=1 or np.isfinite(mat[j[0],k[0]]):raise ValueError('Duplicate/missing Aeff cell')
        mat[j[0],k[0]]=eff
    if not np.isfinite(mat).all():raise ValueError('Missing Aeff cell')
    return db,10**eb,mat

def live_weights(intervals,t0,sigma):
    lo=ndtr((intervals[:,0]-t0)/sigma);hi=ndtr((intervals[:,1]-t0)/sigma)
    return lo,hi,np.maximum(hi-lo,0)

def physical_bins(z,d,dec,band,gamma,db,eb,mat):
    if not np.isfinite([z,d,dec]).all() or z<0 or d<=0 or not -90<=dec<=90:raise ValueError('Invalid source coordinates/redshift/distance')
    j=min(np.searchsorted(db[:,1],dec,side='right'),len(db)-1)
    if dec<db[j,0]:raise ValueError('Declination outside response')
    emin,emax=band; l=np.maximum(eb[:,0],emin/(1+z));h=np.minimum(eb[:,1],emax/(1+z))
    norm=1e48/ERG_PER_GEV/integral(emin,emax,1-gamma)
    pref=norm*(1+z)**(3-gamma)/(4*np.pi*(d*MPC_CM)**2)
    m=pref*mat[j]*integral(l,h,-gamma)
    return l,h,m

def sample_energy(rng,l,h,m,gamma,n):
    k=rng.choice(len(m),size=n,p=m/m.sum());u=rng.random(n);a=l[k];b=h[k]
    if abs(1-gamma)<1e-12:e=a*(b/a)**u
    else:e=(a**(1-gamma)+u*(b**(1-gamma)-a**(1-gamma)))**(1/(1-gamma))
    return e,k

def energy_cdf(e,l,h,m,gamma):
    denom=integral(l,h,-gamma);p=m/m.sum();out=np.zeros(len(e))
    for a,b,den,w in zip(l,h,denom,p):
        if w>0:out+=w*integral(a,np.minimum(e,b),-gamma)/den
    return np.clip(out,0,1)

def sample_time(rng,intervals,t0,sigma,n):
    lo,hi,w=live_weights(intervals,t0,sigma);k=rng.choice(len(w),size=n,p=w/w.sum());u=lo[k]+rng.random(n)*(hi[k]-lo[k]);t=t0+sigma*ndtri(np.clip(u,np.nextafter(0.,1.),np.nextafter(1.,0.)))
    # Conditional CDF is uniform given that the source is in livetime.
    pit=(np.r_[0.,np.cumsum(w)[:-1]][k]+ndtr((t-t0)/sigma)-lo[k])/w.sum()
    if np.any(t<intervals[k,0]-1e-8) or np.any(t>intervals[k,1]+1e-8):raise ValueError('Sampled outside uptime')
    return t,pit

def self_test():
    assert np.isclose(integral(1.,100.,-1),np.log(100))
    assert np.isclose(integral(1.,100.,-2),.99)
    assert integral(3.,2.,-2)==0
    a=merge_intervals([[1,2],[1.5,3],[5,6]]);assert np.array_equal(a,[[1,3],[5,6]])
    rng=np.random.default_rng(613);l=np.array([1.,3.,8.]);h=np.array([3.,8.,15.]);m=np.array([1.,4.,2.]);e,k=sample_energy(rng,l,h,m,2.,20000)
    assert np.all((e>=l[k])&(e<=h[k]));assert kstest(energy_cdf(e,l,h,m,2.),'uniform').statistic<.02
    t,p=sample_time(rng,a,3.,2.,20000);assert kstest(p,'uniform').statistic<.02
    # analytic constant Aeff case, energy-weighted observed fluence transforms as (1+z)
    z=.2;d=100.;db=np.array([[-90,90]]);eb=np.array([[1.,1e8]]);mat=np.array([[2.]])
    l,h,m=physical_bins(z,d,0.,(1e3,1e5),2.,db,eb,mat)
    expected=2*1e48/ERG_PER_GEV/np.log(100)*(1+z)/(4*np.pi*(d*MPC_CM)**2)*(1/l[0]-1/h[0]);assert np.isclose(m[0],expected,rtol=1e-12,atol=0)
    print('Synthetic integral, redshift, conditional sampling and uptime tests: PASS')


if __name__ == "__main__": self_test()
