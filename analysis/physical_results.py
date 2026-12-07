#!/usr/bin/env python3
"""Summarize physical simulations from compact products or detector-level runs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta, fisher_exact, spearmanr
from population_tests import (empirical_z_matrix, knn_stats, gradient_basis, gradient_stat,
                              subtype_scores, MAX_SUBTYPE_CLASSES)

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'results/physical'
STACK=('equal','mu_proxy','distance_removed_proxy')
POP=('T_local','T_grad','T_subtype')


def read(path):return pd.read_csv(path,float_precision='round_trip')
def rank(t,ref,lower=False):return (1+np.count_nonzero(ref<=t if lower else ref>=t))/(len(ref)+1)
def ci(k,n):return (float(beta.ppf(.025,k,n-k+1)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.)
def threshold(ref,alpha=.05):
    k=int(np.floor(alpha*(len(ref)+1)))-1
    return float(np.sort(ref)[-(k+1)]) if k>=0 else np.inf


def population_statistics(z,cat):
    z=np.asarray(z);Q,*_=gradient_basis(cat)
    local=knn_stats(z,cat[['PC1','PC2']].to_numpy(),10)[0]
    grad=gradient_stat(z,Q)[0]
    classes=[c for c in MAX_SUBTYPE_CLASSES if (cat.type==c).any()]
    subtype=np.max(np.stack(list(subtype_scores(z,cat.type,classes).values())),axis=0)
    return {k:np.atleast_1d(v) for k,v in dict(T_local=local,T_grad=grad,T_subtype=subtype).items()}


def energy_summary(trials,ref,observed):
    rows=[]
    for e,g in trials.groupby('scale',sort=True):
        t=g.mu_proxy_ts.to_numpy();n=len(t);k=int(np.count_nonzero(t<=observed));h=int(sum(rank(v,ref)<=.05 for v in t));lo,hi=ci(k,n);dl,dh=ci(h,n)
        rows.append(dict(scale=e,energy_erg=e*1e48,n=n,zero_ts=int((t==0).sum()),lower_tail_fraction=k/n,lower_tail_ci95_low=lo,lower_tail_ci95_high=hi,p_mc_lower=(k+1)/(n+1),exclusion_at_90=(k+1)/(n+1)<=.1,median_threshold_power=float((t>np.median(ref)).mean()),discovery_5pct_hits=h,discovery_5pct_power=h/n,discovery_ci95_low=dl,discovery_ci95_high=dh,mean_injected=g.n_injected.mean()))
    return pd.DataFrame(rows)


def power_summary(trials,observed,refs):
    rows=[]
    for arm,g in trials.groupby('arm',sort=False):
        for k in (*POP,*STACK):
            if k+'_ts' not in g:continue
            v=g[k+'_ts'].to_numpy();n=len(v)
            # Cached p-values for the two population statistics whose null vectors are not distributed.
            p=np.array([rank(t,refs[k]) for t in v]) if k in refs else g[k+'_p'].to_numpy()
            h=int((p<=.05).sum());lo,hi=ci(h,n);nle=int((v<=observed[k]).sum()) if k in observed and k in POP else None
            rows.append(dict(arm=arm,method=k,n=n,hits=h,power=h/n,n_le_observed=nle,lower_tail_p=(1+nle)/(n+1) if nle is not None else None,ci95_low=lo,ci95_high=hi))
    return pd.DataFrame(rows)


def response_summary(response,cat,out):
    r=response.merge(cat[['ZTFID','peakabs_num']],on='ZTFID',validate='one_to_one') if 'peakabs_num' not in response else response.copy()
    r['mu']=r['mu_1-100_TeV_g2.0_peak_30d'];r['live']=r['live_peak_30d'];r['muD2']=r.mu*r.D_L_Mpc**2
    r[['ZTFID','PC1','PC2','redshift_num','mu','live','D_L_Mpc','muD2']].to_csv(out/'appendix_source_response.csv',index=False)
    pd.DataFrame({'model':sorted(c for c in r if c.startswith('mu_'))}).assign(expected_tracks_at_1e48_erg=lambda x:[r[c].sum() for c in x.model]).to_csv(out/'appendix_spectral_timing_response.csv',index=False)
    vals={'mu':r.mu,'D_L_Mpc':r.D_L_Mpc,'mu_times_D_L_squared':r.muD2,'mu_times_D_L_squared_over_live':r.muD2/r.live,'live':r.live,'declination':r.dec_deg}
    rows=[]
    for name,v in vals.items():
        for axis in ('PC1','PC2'):
            rho,p=spearmanr(r[axis],v);rows.append(dict(variable=name,axis=axis,rho=rho,p_descriptive=p))
    pd.DataFrame(rows).to_csv(out/'response_correlations.csv',index=False)
    r=r.sort_values('PC1',kind='stable');g=[r.iloc[:60],r.iloc[60:-60],r.iloc[-60:]]
    if len(r)>120 and (r.mu>0).all():
        gm=lambda x:np.exp(np.log(x).mean())
        rows=[]
        for name,d in zip(('low_PC1','middle_PC1','high_PC1'),g):
            rows.append(dict(group=name,n=len(d),response_share=d.mu.sum()/r.mu.sum(),median_D_L_Mpc=d.D_L_Mpc.median(),median_mu_D2=d.muD2.median(),median_live=d.live.median(),median_peak_abs_mag=d.peakabs_num.median(),median_dec=d.dec_deg.median(),geomean_mu=gm(d.mu),geomean_D_L_Mpc=gm(d.D_L_Mpc),geomean_mu_D2=gm(d.muD2),effective_sources=d.mu.sum()**2/np.square(d.mu).sum()))
        pd.DataFrame(rows).to_csv(out/'response_groups.csv',index=False)
        low,high=g[0],g[-1];geom=(gm(high.D_L_Mpc)/gm(low.D_L_Mpc))**2;res=gm(low.muD2)/gm(high.muD2);ratio=gm(low.mu)/gm(high.mu)
        dmin=max(low.D_L_Mpc.min(),high.D_L_Mpc.min());dmax=min(low.D_L_Mpc.max(),high.D_L_Mpc.max())
        data=dict(geometry_factor=geom,residual_response_factor=res,geometric_mean_mu_ratio=ratio,geometry_share_of_log_contrast=np.log(geom)/np.log(ratio),total_response_ratio=low.mu.sum()/high.mu.sum(),common_distance_range_Mpc=[dmin,dmax],low_in_common_range=int(low.D_L_Mpc.between(dmin,dmax).sum()),high_in_common_range=int(high.D_L_Mpc.between(dmin,dmax).sum()))
        (out/'response_decomposition.json').write_text(json.dumps(data,indent=2)+'\n')


def raw_rows(path):
    return [json.loads(p.read_text()) for p in sorted(path.glob('trial_*.json'))]


def raw_products(runs,cat,cal_path,global_path):
    nullrows=raw_rows(runs/'null');obs=raw_rows(runs/'observed');old=raw_rows(runs/'null-pilot')
    if not nullrows or not old or len(obs)!=1:raise ValueError('Need both null ensembles and one observed run')
    manifests=[json.loads((runs/name/'manifest.json').read_text()) for name in ('null','null-pilot','observed','matched','population','timing','energy')]
    for m in manifests[1:]:
        for field in ('catalog_sha256','detector_hashes','gamma','band_gev','lag','width'):
            if m[field]!=manifests[0][field]:raise ValueError('Incompatible simulation configurations: '+field)
    def null_table(rr):return pd.DataFrame([dict(seed=r['seed'],**{k:r['fits'][k]['ts'] for k in STACK}) for r in rr])
    nt=null_table(nullrows);ot=null_table(old);refs={k:nt[k].to_numpy() for k in STACK};observed={k:obs[0]['fits'][k]['ts'] for k in STACK}
    cal=glob=None
    if cal_path and global_path:
        cal=np.load(cal_path,allow_pickle=True);glob=np.load(global_path,allow_pickle=True)
        for a in (cal,glob):
            if not np.array_equal(a['ZTFID'].astype(str),cat.ZTFID.astype(str)):raise ValueError('Source order differs from calibration cache')
        zg=empirical_z_matrix(glob['q_bg'],cal['q_bg']);keep=~np.isin(glob['trial_seed'],np.arange(920200,920300));refs.update(population_statistics(zg[keep],cat))
        observed.update({k:float(v[0]) for k,v in population_statistics(empirical_z_matrix(np.atleast_2d(obs[0]['q']),cal['q_bg'])[0],cat).items()})
    def flatten(r,arm):
        d=dict(seed=r['seed'],arm=arm,n_injected=r['n_injected'],**{k+'_ts':r['fits'][k]['ts'] for k in STACK})
        if cal is not None and r['q']:
            d.update({k+'_ts':float(v[0]) for k,v in population_statistics(empirical_z_matrix(np.atleast_2d(r['q']),cal['q_bg'])[0],cat).items()})
        return d
    matched=raw_rows(runs/'matched');sub=raw_rows(runs/'population');time=raw_rows(runs/'timing');energy_rows=raw_rows(runs/'energy')
    if not all((matched,sub,time,energy_rows)):raise ValueError('Incomplete physical experiments')
    ns={r['seed'] for r in nullrows};os={r['seed'] for r in old};sig={r['seed'] for r in matched+sub+time+energy_rows}
    if ns&os or (ns|os)&sig:raise ValueError('Null and injection background seeds overlap')
    for rr in (sub,time):
        if not {r['seed'] for r in rr}<={r['seed'] for r in matched if r['arm']=='30e48'}:raise ValueError('Missing paired matched trials')
    rows=[flatten(r,'equal_energy_'+r['arm']) for r in matched]
    seeds={r['seed'] for r in sub};rows += [flatten(r,'population_diffuse') for r in matched if r['arm']=='30e48' and r['seed'] in seeds]
    rows += [flatten(r,'population_'+r['arm']) for r in sub]
    seeds={r['seed'] for r in time};rows += [flatten(r,'timing_matched') for r in matched if r['arm']=='30e48' and r['seed'] in seeds]
    rows += [flatten(r,'timing_'+r['arm']) for r in time]
    trials=pd.DataFrame(rows);energy=pd.DataFrame([dict(scale=r['energy_erg']/1e48,**flatten(r,r['arm'])) for r in energy_rows]);energy['scale']=energy.scale.round(8) if not energy.empty else []
    return refs,observed,trials,energy,ot,nt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'work/physical_summary');p.add_argument('--runs-dir',type=Path);p.add_argument('--cal',type=Path);p.add_argument('--global-null',type=Path);p.add_argument('--catalog',type=Path,default=ROOT/'data/search_sample.csv');a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True);cat=read(a.catalog)
    if bool(a.cal)!=bool(a.global_null):p.error('Provide both --cal and --global-null')
    if a.runs_dir:
        refs,obs,trials,energy,old,new=raw_products(a.runs_dir,cat,a.cal,a.global_null);response=read(a.runs_dir/'response/source_response.csv');pd.DataFrame([dict(method=k,ts=v,p=rank(v,refs[k])) for k,v in obs.items()]).to_csv(out/'observed_statistics.csv',index=False)
    else:
        refs=dict(np.load(CACHE/'independent_nulls.npz'));obs=read(CACHE/'observed_statistics.csv').set_index('method').ts.to_dict();obs.update({k:v['original_ts'] for k,v in json.loads((CACHE/'boundary_robustness.json').read_text()).items()});trials=read(CACHE/'injection_statistics.csv');energy=read(CACHE/'energy_trials.csv');old=read(CACHE/'appendix_null_200.csv');new=read(CACHE/'appendix_null_800.csv');response=pd.read_csv(CACHE/'source_response.csv')
        read(CACHE/'observed_statistics.csv').to_csv(out/'observed_statistics.csv',index=False)
        # Recompute the three population statistics from the stored source marks.
        x=np.load(CACHE/'source_scores.npz');s=population_statistics(x['mark'],cat)
        if a.cal:
            with np.load(a.cal,allow_pickle=True) as c,np.load(a.global_null,allow_pickle=True) as g:
                for f in (c,g):assert np.array_equal(f['ZTFID'].astype(str),cat.ZTFID.astype(str))
                z=empirical_z_matrix(x['q'],c['q_bg']);np.testing.assert_array_equal(z,x['mark'])
                zg=empirical_z_matrix(g['q_bg'],c['q_bg']);keep=~np.isin(g['trial_seed'],np.arange(920200,920300));refs.update(population_statistics(zg[keep],cat))
        for i,(seed,arm) in enumerate(zip(x['seed'],x['arm'])):
            row=trials[(trials.seed==seed)&(trials.arm==arm)]
            if len(row)!=1 or any(not np.isclose(row[k+'_ts'].iloc[0],s[k][i],rtol=1e-11,atol=1e-11) for k in POP):raise ValueError('Cached population statistic mismatch')
    energy_summary(energy,refs['mu_proxy'],obs['mu_proxy']).to_csv(out/'energy_grid.csv',index=False)
    power_summary(trials,obs,refs).to_csv(out/'appendix_six_statistic_recovery.csv',index=False)
    response_summary(response,cat,out)
    old.to_csv(out/'appendix_null_200.csv',index=False);new.to_csv(out/'appendix_null_800.csv',index=False)
    cross=[]
    for k in STACK:
        u=old[k].to_numpy();v=new[k].to_numpy();t0=threshold(u);t1=threshold(v);k0=int((u>t1).sum());k1=int((v>t0).sum());lo1,hi1=ci(k1,len(v));lo0,hi0=ci(k0,len(u));cross.append(dict(method=k,old_zero_fraction=(u==0).mean(),new_zero_fraction=(v==0).mean(),fisher_zero_p=fisher_exact([[int((u==0).sum()),int((u!=0).sum())],[int((v==0).sum()),int((v!=0).sum())]]).pvalue,old_threshold=t0,new_threshold=t1,new_rejection_using_old=k1/len(v),new_rejection_ci_low=lo1,new_rejection_ci_high=hi1,old_rejection_using_new=k0/len(u),old_rejection_ci_low=lo0,old_rejection_ci_high=hi0,new_max=v.max()))
    pd.DataFrame(cross).to_csv(out/'appendix_null_crosscheck.csv',index=False)
    t=trials[trials.arm.str.startswith('timing_')].copy();t['arm']=t.arm.str.removeprefix('timing_').replace({'matched':'peak_30d'});t.to_csv(out/'appendix_timing.csv',index=False)
    print('Physical results:',out)

if __name__=='__main__':main()
