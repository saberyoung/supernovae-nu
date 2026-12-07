"""Joint public detector-response sampling and spherical geometry."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kstest
HERE=Path(__file__).resolve().parent

def inspect_smearing(a):
    """Zero-probability padded reco bins are allowed; no positive mass is discarded."""
    a=np.asarray(a,float)
    if a.ndim!=2 or a.shape[1]!=11 or not np.isfinite(a).all():
        raise ValueError('Expected finite 11-column smearing table')
    widths=a[:,1:10:2]-a[:,0:9:2]
    mass=a[:,10]
    bad_true=(widths[:,:2]<=0).any(axis=1)|(a[:,2]<-90)|(a[:,3]>90)
    bad_reco=(widths[:,2:]<=0).any(axis=1)|(a[:,6]<0)|(a[:,7]>180)|(a[:,8]<0)|(a[:,9]>180)
    fatal=bad_true|(mass<0)|((mass>0)&bad_reco)
    padded=(mass==0)&bad_reco&~bad_true
    report=dict(rows=int(len(a)),positive_rows=int((mass>0).sum()),zero_mass_rows=int((mass==0).sum()),
        zero_mass_padding_rows=int(padded.sum()),negative_mass_rows=int((mass<0).sum()),
        invalid_true_bin_rows=int(bad_true.sum()),positive_mass_invalid_reco_rows=int(((mass>0)&bad_reco).sum()),
        nonpositive_width_counts={k:int((widths[:,i]<=0).sum()) for i,k in enumerate(('true_energy','true_declination','reco_energy','psf','ang_err'))},
        fatal_rows=int(fatal.sum()),fatal_examples=[dict(row_index=int(i),values=a[i].tolist()) for i in np.flatnonzero(fatal)[:20]],
        padding_examples=[dict(row_index=int(i),values=a[i].tolist()) for i in np.flatnonzero(padded)[:10]])
    return report

class Smearing:
    def __init__(self, a):
        a=np.asarray(a,float)
        self.diagnostics=inspect_smearing(a)
        if self.diagnostics['fatal_rows']:
            raise ValueError('Invalid true bin, negative mass, or invalid positive-mass reconstruction bin: '+json.dumps(self.diagnostics))
        # Preserve original row indices and every true-energy/declination cell,
        # including all-zero cells, so support checks can detect missing response.
        self.a=a; self.cells={}
        keys,inv=np.unique(a[:,:4],axis=0,return_inverse=True)
        positive=np.flatnonzero(a[:,10]>0)
        order=np.argsort(inv[positive],kind='stable'); positive=positive[order]
        counts=np.bincount(inv[positive],minlength=len(keys)); bounds=np.r_[0,np.cumsum(counts)]
        for i,key in enumerate(keys):
            rows=positive[bounds[i]:bounds[i+1]]; mass=a[rows,10]; total=float(mass.sum())
            self.cells[tuple(key)]=(rows,mass/total if total>0 else mass,total)
        self.keys=keys
    def key(self, e,dec):
        x=np.log10(e); k=self.keys
        m=(k[:,0]<=x)&(x<k[:,1])&(k[:,2]<=dec)&((dec<k[:,3])|((dec==90)&(k[:,3]==90)))
        if m.sum()!=1:return None
        return tuple(k[m][0])
    def support(self,l,h,m,dec,gamma,integral):
        # Split every Aeff interval at smearing true-energy edges, preserving its exact mass.
        edges=np.unique(10**self.keys[:,:2]); pieces=[]
        for a,b,w in zip(l,h,m):
            if w<=0:continue
            cuts=np.r_[a,edges[(edges>a)&(edges<b)],b]
            for x,y in zip(cuts[:-1],cuts[1:]):
                mass=float(w*integral(x,y,-gamma)/integral(a,b,-gamma));key=self.key(np.sqrt(x*y),dec)
                s=0. if key is None else self.cells[key][2]
                pieces.append((key,mass,s))
        total=sum(x[1] for x in pieces); assert np.isclose(total,m.sum(),rtol=1e-10,atol=0)
        return pieces
    def sample(self,rng,e,dec):
        keys=[self.key(v,dec) for v in e]; selected=np.empty(len(e),int)
        for key in set(keys):
            if key is None:raise ValueError('No smearing cell at sampled true energy/declination')
            idx=np.array([i for i,k in enumerate(keys) if k==key]);rows,p,s=self.cells[key]
            if not len(rows) or abs(s-1)>0.01:raise ValueError(f'Unsupported or non-normalized cell {key}: {s}')
            selected[idx]=rng.choice(rows,len(idx),p=p)
        x=self.a[selected];u=rng.random((len(e),3)); vals=x[:,4:10:2]+u*(x[:,5:10:2]-x[:,4:10:2])
        return vals,selected,u

def rotate(ra,dec,sep,phi):
    v=np.array([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
    north=np.array([-np.sin(dec)*np.cos(ra),-np.sin(dec)*np.sin(ra),np.cos(dec)])
    east=np.array([-np.sin(ra),np.cos(ra),0.])
    p=np.cos(sep)[:,None]*v+np.sin(sep)[:,None]*(np.cos(phi)[:,None]*north+np.sin(phi)[:,None]*east)
    return np.mod(np.arctan2(p[:,1],p[:,0]),2*np.pi),np.arcsin(np.clip(p[:,2],-1,1))

def self_test():
    a=np.array([[2,3,-90,90,2,3,0,1,.2,.4,.25],[2,3,-90,90,3,4,1,2,.4,.8,.75]])
    # Padded rows have zero mass and may have zero widths or sentinel reco edges.
    pad=np.array([[2,3,-90,90,-1,-1,-1,-1,-1,-1,0.], [3,4,-90,90,-1,-1,-1,-1,-1,-1,0.]])
    padded=Smearing(np.vstack([a,pad]))
    assert padded.diagnostics['zero_mass_padding_rows']==2
    assert np.array_equal(padded.cells[(2.,3.,-90.,90.)][0],[0,1])
    assert padded.cells[(3.,4.,-90.,90.)][2]==0.
    for bad in (np.r_[pad[0,:10],.1],np.r_[a[0,:10],-.1],np.array([2,2,-90,90,2,3,0,1,.2,.4,0.])):
        try:Smearing(np.vstack([a,bad]))
        except ValueError:pass
        else:raise AssertionError('Malformed probability or true bin was accepted')
    vpad,jpad,_=padded.sample(np.random.default_rng(6),np.full(30000,500.),10)
    assert np.all(jpad<2) and np.isfinite(vpad).all()
    s=Smearing(a);r=np.random.default_rng(6);e=np.full(30000,500.);v,j,u=s.sample(r,e,10)
    assert abs(np.mean(j==0)-.25)<.015 and np.all((u>=0)&(u<1))
    assert np.all(v[:,0]>=a[j,4]) and np.all(v[:,0]<=a[j,5])
    sep=np.deg2rad(v[:,1]);ra,dec=rotate(6.28,1.56,sep,r.uniform(0,2*np.pi,len(e)))
    actual=np.arccos(np.clip(np.sin(dec)*np.sin(1.56)+np.cos(dec)*np.cos(1.56)*np.cos(ra-6.28),-1,1));assert np.max(abs(actual-sep))<1e-8
    print('Synthetic joint smearing / spherical geometry: PASS',flush=True)


if __name__ == "__main__": self_test()
