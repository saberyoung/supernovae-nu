#!/usr/bin/env python3
"""Compare detector-level trial outputs with the supplied numerical products."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];C=R/'results/physical'
STACK=('equal','mu_proxy','distance_removed_proxy')
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs-dir',type=Path,default=R/'work/physical');a=p.parse_args()
tr=pd.read_csv(C/'injection_statistics.csv',float_precision='round_trip');grid=pd.read_csv(C/'energy_trials.csv',float_precision='round_trip');obs=pd.read_csv(C/'observed_statistics.csv',float_precision='round_trip').set_index('method');qobs=pd.read_csv(R/'results/primary_nodes.csv',float_precision='round_trip').q_obs.to_numpy();q=np.load(C/'source_scores.npz');old=pd.read_csv(C/'appendix_null_200.csv',float_precision='round_trip');new=pd.read_csv(C/'appendix_null_800.csv',float_precision='round_trip')
count=0
for path in sorted(a.runs_dir.glob('*/trial_*.json')):
    model=path.parent.name;r=json.loads(path.read_text());seed=r['seed'];arm=r['arm'];ref=None
    if model=='observed':ref=obs.ts.to_dict();qref=qobs
    elif model in ('null','null-pilot'):
        d=(new if model=='null' else old);row=d[d.seed==seed]
        if len(row)!=1:continue
        ref={k:row[k].iloc[0] for k in STACK};qref=None
    elif model=='energy':
        row=grid[(grid.seed==seed)&np.isclose(grid.scale,r['energy_erg']/1e48)]
        if len(row)!=1:continue
        ref={k:row[k+'_ts'].iloc[0] for k in STACK};qref=None;assert r['n_injected']==row.n_injected.iloc[0],path
    elif model in ('matched','population','timing'):
        tag=('equal_energy_' if model=='matched' else model+'_')+arm;row=tr[(tr.seed==seed)&(tr.arm==tag)]
        if len(row)!=1:continue
        ref={k:row[k+'_ts'].iloc[0] for k in STACK};mask=(q['seed']==seed)&(q['arm']==tag);qref=q['q'][mask][0] if mask.sum()==1 else None;assert r['n_injected']==row.n_injected.iloc[0],path
    else:continue
    np.testing.assert_allclose([r['fits'][k]['ts'] for k in STACK],[ref[k] for k in STACK],rtol=1e-8,atol=1e-7,err_msg=str(path))
    if qref is not None and r['q']:np.testing.assert_allclose(r['q'],qref,rtol=1e-8,atol=1e-7,err_msg=str(path))
    count+=1
if not count:raise SystemExit('No comparable detector-level outputs found.')
print(f'Validated {count} detector-level cases against the published numerical products.')
