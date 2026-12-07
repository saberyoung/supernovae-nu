#!/usr/bin/env python3
"""Detector-level physical injections and common-event stacking for IceTracks-DR2."""
import argparse
import json
import sys
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from physical_response import (BANDS, TIMES, numbers, setup_aeff, merge_intervals,
                               physical_bins, integral, live_weights, sample_energy,
                               sample_time, sha, dump)
from smearing import Smearing, rotate
from stacking import fit_stack, log_lambda

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('equal', 'mu_proxy', 'distance_removed_proxy')
PUBLICATION = json.loads((ROOT/'config/physical_models.json').read_text())
SCHEDULE = PUBLICATION['schedule']


def weights(mu, distance):
    w = np.vstack([np.ones(len(mu)), mu, mu * distance**2])
    if not np.isfinite(w).all() or np.any(w < 0) or np.any(w.sum(axis=1) <= 0):
        raise ValueError('Invalid stacking weights')
    return w / w.sum(axis=1, keepdims=True)


class Response:
    def __init__(self, ice, cat):
        from astropy.cosmology import FlatLambdaCDM
        self.cat = cat.copy()
        self.distance = FlatLambdaCDM(H0=70, Om0=.3).luminosity_distance(cat.redshift_num).value
        self.aeff = setup_aeff(numbers(ice/'irfs/IC86_effectiveArea.csv', 5)[0])
        self.uptime = merge_intervals(np.vstack([numbers(p, 2)[0] for p in sorted((ice/'uptime').glob('IC86_*_exp.csv'))]))
        self.smearing = None

    def model(self, gamma, band, lag, width):
        specs = [physical_bins(r.redshift_num, d, r.dec_deg, band, gamma, *self.aeff)
                 for r, d in zip(self.cat.itertuples(), self.distance)]
        mu = np.array([m.sum()*live_weights(self.uptime, t+lag, width)[2].sum()
                       for (_, _, m), t in zip(specs, self.cat.peak_mjd)])
        return specs, mu

    def table(self):
        d = self.cat[['ZTFID', 'IAUID', 'type', 'redshift_num', 'dec_deg', 'peak_mjd', 'PC1', 'PC2']].copy() if {'IAUID','type','PC1','PC2'} <= set(self.cat.columns) else self.cat.copy()
        d['D_L_Mpc'] = self.distance
        for name, (lag, width) in TIMES.items():
            d['live_'+name] = [live_weights(self.uptime, t+lag, width)[2].sum() for t in self.cat.peak_mjd]
            for band_name, band in BANDS.items():
                for gamma in (2., 2.5):
                    _, mu = self.model(gamma, band, lag, width)
                    d[f'mu_{band_name}_g{gamma:.1f}_{name}'] = mu
        return d

    def prepare_smearing(self, ice, specs, gamma):
        self.smearing = Smearing(numbers(ice/'irfs/IC86_smearing.csv', 11)[0])
        for (l,h,m), dec in zip(specs, self.cat.dec_deg):
            if not all(k is not None and abs(s-1)<=.01 for k, mass, s in self.smearing.support(l,h,m,dec,gamma,integral)):
                raise ValueError('Signal energy range has unsupported smearing cells')

    def generate(self, rates, specs, gamma, lag, width, rng, increment, azi_transform):
        counts = rng.poisson(rates)
        events = []
        for j in np.flatnonzero(counts):
            n = int(counts[j]); r = self.cat.iloc[j]; l,h,m = specs[j]
            e,_ = sample_energy(rng,l,h,m,gamma,n)
            v,sel,_ = self.smearing.sample(rng,e,r.dec_deg)
            t,_ = sample_time(rng,self.uptime,r.peak_mjd+lag,width,n)
            ra,dec = rotate(np.deg2rad(r.ra_deg),np.deg2rad(r.dec_deg),np.deg2rad(v[:,1]),rng.uniform(0,2*np.pi,n))
            azi = azi_transform(ra,t)
            for i in range(n):
                events.append(dict(ZTFID=str(r.ZTFID),source_index=int(j),increment=increment,
                    E_true_GeV=float(e[i]),psf_deg=float(v[i,1]),smearing_row=int(sel[i]),
                    time=float(t[i]),log_energy=float(v[i,0]),ang_err=float(np.deg2rad(v[i,2])),
                    ra=float(ra[i]),dec=float(dec[i]),azi=float(azi[i]),zen=float(np.pi/2+dec[i]),sin_dec=float(np.sin(dec[i]))))
        assert len(events)==counts.sum()
        return events

    def retime(self, events, lag, width, rng, azi_transform):
        result = [dict(m) for m in events]
        for j in sorted({m['source_index'] for m in result}):
            ii = [i for i,m in enumerate(result) if m['source_index']==j]
            t,_ = sample_time(rng,self.uptime,self.cat.peak_mjd.iloc[j]+lag,width,len(ii))
            azi = azi_transform(np.array([result[i]['ra'] for i in ii]),t)
            for i,tt,az in zip(ii,t,azi): result[i].update(time=float(tt),azi=float(az))
        return result


class Likelihood:
    def __init__(self, ice, cat, w, gamma=2., width=30.):
        from skyllh.core.config import Config
        from icetracks import create_ic86_dataset
        from joint_background import build_once, EnergyResponseCache
        self.cat,self.w,self.gamma,self.width = cat,w,gamma,width
        cfg=Config(); self.ana=build_once(cfg,create_ic86_dataset(cfg,ice),cat.iloc[0])
        self.ec=EnergyResponseCache(self.ana,cfg); self.ec.register_current(np.deg2rad(cat.dec_deg.iloc[0]))

    def background(self, seed):
        from joint_background import switch_source_exact
        from skyllh.core.random import RandomStateService
        switch_source_exact(self.ana,self.cat.iloc[0],self.ec)
        n,counts,events=self.ana.generate_pseudo_data(rss=RandomStateService(seed=seed),mean_n_sig=0.)
        assert int(n)==0 and len(events)==1 and int(counts[0])==len(events[0])
        return events[0]

    def evaluate(self, base, meta, seed, full_bank):
        from skyllh.core.random import RandomStateService
        from skyllh.core.storage import DataFieldRecordArray
        from skyllh.analyses.i3.publicdata_ps.time_dependent_ps import change_signal_time_pdf_of_llhratio_function
        from joint_background import switch_source_exact
        from source_likelihood import score_initialized_trial
        ana=self.ana; ev=base.copy(); N0=len(ev)
        if meta:
            ev.append(DataFieldRecordArray({k:np.array([m[k] for m in meta],dtype=base[k].dtype) for k in base.field_name_list}))
        N=len(ev); assert N==N0+len(meta) and all(np.array_equal(ev[k][:N0],base[k],equal_nan=True) if base[k].dtype.kind in "fc" else np.array_equal(ev[k][:N0],base[k]) for k in base.field_name_list)
        ev.append_field('revision_event_id',np.arange(N,dtype=np.int64))
        acc=np.zeros((3,N)); q=[]; errmax=0.
        for j,r in enumerate(self.cat.itertuples()):
            switch_source_exact(ana,self.cat.iloc[j],self.ec)
            if full_bank:
                ana.initialize_trial([ev],[N]); optseed=31000000+j if seed is None else seed+1000003*(j+1)
                best,_=score_initialized_trial(ana,r.peak_mjd,RandomStateService(seed=optseed),sigmas=(10.,30.,100.)); q.append(best['ts'])
            change_signal_time_pdf_of_llhratio_function(ana=ana,gauss={'mu':float(r.peak_mjd),'sigma':self.width})
            ana.initialize_trial([ev],[N]); one=ana.llhratio.llhratio_list[0]; tdm=ana.tdm_list[0]; pmm=ana.pmm
            assert tdm.n_events==N
            ii=np.asarray(tdm.events['revision_event_id'],dtype=np.int64)
            if len(ii):
                pars=np.zeros(2);pars[pmm.get_gflp_idx('gamma')]=self.gamma;pars[pmm.get_gflp_idx('ns')]=1.
                sp=pmm.create_src_params_recarray(gflp_values=pars); ratio=np.asarray(one.pdfratio.get_ratio(tdm=tdm,src_params_recarray=sp),float)
                direct=float(one.evaluate(fitparam_values=pars)[0]);err=abs(direct-log_lambda(ratio,N,1.));assert err<1e-7+1e-8*abs(direct)
                assert len(np.unique(ii))==len(ii) and np.all(ii>=0) and np.all(ii<N) and ratio.shape==ii.shape
                acc[:,ii]+=self.w[:,j,None]*ratio[None,:];errmax=max(errmax,err)
        fits={k:fit_stack(acc[i],N) for i,k in enumerate(METHODS)}
        if any(f['cap_hit'] for f in fits.values()): raise RuntimeError('Signal fit reached the parameter cap')
        return dict(q=q,fits=fits,N=N,n_injected=len(meta),max_ratio_error=errmax,injected=meta)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--icetracks-dir',required=True);p.add_argument('--catalog',type=Path,default=ROOT/'data/search_sample.csv')
    p.add_argument('--experiment',choices=['response','observed',*SCHEDULE],required=True)
    p.add_argument('--output',type=Path);p.add_argument('--n-trials',type=int);p.add_argument('--seed-start',type=int)
    p.add_argument('--energy-erg',type=float,default=3e49);p.add_argument('--gamma',type=float,default=2.)
    p.add_argument('--band-gev',type=float,nargs=2,default=(1e3,1e5));p.add_argument('--lag',type=float,default=0.);p.add_argument('--width',type=float,default=30.)
    p.add_argument('--stack-only',action='store_true');a=p.parse_args()
    from icetracks import validate_layout
    from skyllh.i3.utils.coords import ra_to_azi_transform
    ice,missing=validate_layout(a.icetracks_dir)
    if missing: raise FileNotFoundError(missing)
    if version('skyllh')!='26.1.0': raise RuntimeError('Use SkyLLH v26.1.0')
    cat=pd.read_csv(a.catalog);out=a.output or ROOT/'work/physical'/a.experiment;out.mkdir(parents=True,exist_ok=True)
    hashes=json.loads((ROOT/'config/detector_hashes.json').read_text())
    for k,v in hashes.items():
        if sha(ice/k)!=v:raise ValueError('Detector table differs from publication input: '+k)
    if a.experiment!='custom' and (a.gamma!=2 or tuple(a.band_gev)!=(1e3,1e5) or a.lag!=0 or a.width!=30 or a.energy_erg!=3e49):p.error('Use --experiment custom to change the emission model')
    if not (a.width>0 and 1<=a.gamma<=4 and 0<a.band_gev[0]<a.band_gev[1] and a.energy_erg>=0):p.error('Invalid physical model')
    response=Response(ice,cat)
    if a.experiment=='response':response.table().to_csv(out/'source_response.csv',index=False);return
    specs,mu=response.model(a.gamma,tuple(a.band_gev),a.lag,a.width)
    # Retain the published numerical integration values for the exact catalogue/model.
    if a.experiment!='custom' and sha(a.catalog)==PUBLICATION['catalog_sha256']:
        ref=pd.read_csv(ROOT/'results/physical/source_response.csv');cached=ref['mu_1-100_TeV_g2.0_peak_30d'].to_numpy()
        assert np.array_equal(ref.ZTFID,cat.ZTFID) and np.allclose(mu,cached,rtol=1e-8,atol=1e-12)
        mu=cached
        assert np.allclose(response.distance,ref.D_L_Mpc,rtol=1e-8)
        response.distance=ref.D_L_Mpc.to_numpy()
        for name in ("redshift_num","dec_deg","peak_mjd"):
            response.cat[name]=ref[name].to_numpy()
        specs,_=response.model(a.gamma,tuple(a.band_gev),a.lag,a.width)
    w=weights(mu,response.distance);engine=Likelihood(ice,cat,w,a.gamma,a.width)
    full_bank=not a.stack_only and a.experiment not in ('null','null-pilot','energy')
    config={'experiment':a.experiment,'catalog_sha256':sha(a.catalog),'detector_hashes':hashes,'gamma':a.gamma,'band_gev':list(a.band_gev),'lag':a.lag,'width':a.width,'energy_erg':a.energy_erg,'full_bank':full_bank,'seed_start':a.seed_start,'software':{k:version(k) for k in ('numpy','pandas','scipy','skyllh','astropy')},'code':{p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}}
    mp=out/'manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=config:raise RuntimeError('Output configuration differs; choose another output directory')
    if not mp.exists() and any(out.glob('trial_*.json')):raise RuntimeError('Existing trials without manifest')
    dump(mp,config)
    if a.experiment not in ('observed','null','null-pilot'):response.prepare_smearing(ice,specs,a.gamma)
    def save(base,seed,arm,meta,expected,energy=None):
        if meta:
            times=np.array([m["time"] for m in meta]); assert np.all(engine.ana.sig_generator_list[0]._livetime.is_on(mjd=times))
        path=out/f'trial_{seed}_{arm}.json'
        if path.exists():
            d=json.loads(path.read_text());assert d['seed']==seed and d['arm']==arm and d['injected']==meta
        else:
            d=engine.evaluate(base,meta,seed,full_bank);d.update(seed=seed,arm=arm,expected_n=float(expected),energy_erg=energy);dump(path,d)
        print(seed,arm,d['n_injected'],{k:v['ts'] for k,v in d['fits'].items()},flush=True)
    if a.experiment=='observed':save(engine.ana.data_list[0].exp,None,'observed',[],0.);return
    s0,n=SCHEDULE[a.experiment];s0=s0 if a.seed_start is None else a.seed_start;n=n if a.n_trials is None else a.n_trials
    if n<1:p.error('n-trials must be positive')
    def gen(seed,tag,inc,rates):
        return response.generate(rates,specs,a.gamma,a.lag,a.width,np.random.default_rng(np.random.SeedSequence([tag,seed,inc])),inc,ra_to_azi_transform)
    for seed in range(s0,s0+n):
        base=engine.background(seed)
        if a.experiment in ('null','null-pilot'):save(base,seed,'background',[],0.);continue
        if a.experiment=='energy':
            meta=[];prev=0
            for i,e in enumerate(PUBLICATION["energy_grid_1e48_erg"]):
                meta+=gen(seed,826041,i,(e-prev)*mu);prev=e
                save(base,seed,f'{e}e48',meta,e*mu.sum(),e*1e48)
            continue
        if a.experiment=='custom':
            rates=mu*a.energy_erg/1e48;save(base,seed,'custom',gen(seed,826041,0,rates),rates.sum(),a.energy_erg);continue
        low=gen(seed,626001,0,10*mu);high=low+gen(seed,626001,1,20*mu)
        if a.experiment=='matched':
            for scale,meta in ((0,[]),(10,low),(30,high)):save(base,seed,f'{scale}e48',meta,scale*mu.sum(),scale*1e48)
        elif a.experiment=='population':
            if len(cat)<60:raise ValueError('Population tests require at least 60 sources')
            order=np.argsort(cat.PC1.to_numpy(),kind='stable')
            random=np.random.default_rng(np.random.SeedSequence([626101,seed,0])).choice(len(cat),60,replace=False)
            for i,(arm,active) in enumerate(zip(('pc1_low','pc1_high','random60'),(order[:60],order[-60:],random)),1):
                active=np.sort(active);rates=np.zeros_like(mu);scale=30*mu.sum()/mu[active].sum();rates[active]=scale*mu[active]
                save(base,seed,arm,gen(seed,626101,i,rates),rates.sum(),scale*1e48)
        elif a.experiment=='timing':
            for i,(arm,lag,width) in enumerate((('early_minus30d_5d',-30,5),('late_plus60d_30d',60,30))):
                meta=response.retime(high,lag,width,np.random.default_rng(np.random.SeedSequence([627001,seed,i])),ra_to_azi_transform)
                save(base,seed,arm,meta,30*mu.sum(),3e49)

if __name__=='__main__':main()
