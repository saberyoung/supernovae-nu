#!/usr/bin/env python3
"""Population-subset tests, score ties and numerical-boundary checks."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from population_tests import empirical_z_matrix, empirical_z, MAX_SUBTYPE_CLASSES
from physical_results import population_statistics, rank

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog',default=ROOT/'data/search_sample.csv');p.add_argument('--cal',default=ROOT/'work/cache/cal_ALL_241src_2000trials.npz');p.add_argument('--global-null',default=ROOT/'work/cache/global_ALL_241src_10000trials.npz');p.add_argument('--output',type=Path,default=ROOT/'work/physical_summary');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    cat=pd.read_csv(a.catalog);c=np.load(a.cal,allow_pickle=True);g=np.load(a.global_null,allow_pickle=True)
    for f in (c,g):assert np.array_equal(f['ZTFID'].astype(str),cat.ZTFID.astype(str))
    qc=c['q_bg'];qg=g['q_bg'];qo=c['q_obs'].reshape(-1);assert np.array_equal(qo,g['q_obs'].reshape(-1))
    assert all(np.isfinite(x).all() for x in (qc,qg,qo))
    zo=empirical_z(qo,qc)[0];zg=empirical_z_matrix(qg,qc)
    groups={'all':np.ones(len(cat),bool),'ordinary_IIb_Ib_Ic_IcBL':cat.type.isin(MAX_SUBTYPE_CLASSES[:4]),'ordinary_IIb_Ib_Ic':cat.type.isin(MAX_SUBTYPE_CLASSES[:3]),'interaction_class_Ibn_Icn':cat.type.isin(['SN Ibn','SN Icn']),'exclude_SLSN_I':cat.type!='SLSN-I','SLSN_I':cat.type=='SLSN-I'}
    def stats(zo,zg,cat):
        obs=population_statistics(zo,cat);bg=population_statistics(zg,cat)
        return {k:dict(obs=float(v[0]),p=rank(v[0],bg[k]),n_ge=int(np.count_nonzero(bg[k]>=v[0])),n_null=len(bg[k])) for k,v in obs.items()}
    subsets={name:dict(n=int(m.sum()),q_obs_zero=int((qo[m]==0).sum()),tests=stats(zo[m],zg[:,m],cat.loc[m])) for name,m in groups.items() if m.sum()>10}
    f=norm.isf(1-.5/(len(qc)+1));ties=dict(observed_n_zero=int((qo==0).sum()),observed_n=len(qo),calibration_zero_fraction=float((qc==0).mean()),global_zero_fraction=float((qg==0).mean()),observed_clipped_negative_count=int((zo==f).sum()),observed_zero_at_floor_count=int(((qo==0)&(zo==f)).sum()),global_floor_fraction=float((zg==f).mean()),global_mark_mean=float(zg.mean()),global_mark_std=float(zg.std()))
    diagnostics={k:dict(shape=list(x.shape),minimum=float(x.min()),maximum=float(x.max()),n_negative=int((x<0).sum()),n_zero=int((x==0).sum()),zero_fraction=float((x==0).mean())) for k,x in [('calibration',qc),('global',qg),('observed',qo)]}
    (a.output/'subsets.json').write_text(json.dumps(dict(subsets=subsets,ties=ties,q_diagnostics=diagnostics),indent=2)+'\n')
    original=subsets['all']['tests'];clamp=stats(empirical_z(np.maximum(qo,0),np.maximum(qc,0))[0],empirical_z_matrix(np.maximum(qg,0),np.maximum(qc,0)),cat)
    (a.output/'boundary_robustness.json').write_text(json.dumps({k:dict(original_ts=v['obs'],original_p=v['p'],clamp_ts=clamp[k]['obs'],clamp_p=clamp[k]['p']) for k,v in original.items()},indent=2)+'\n')
    print('Population-subset and score diagnostics:',a.output)
if __name__=='__main__':main()
