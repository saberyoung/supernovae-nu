#!/usr/bin/env python3
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import beta
from common import ROOT, save, plt
p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=ROOT/'work/physical_summary');a=p.parse_args()
d=pd.read_csv(a.results/'energy_grid.csv');x=d.energy_erg.to_numpy()/1e49
fig,ax=plt.subplots(1,2,figsize=(7.1,3.0),layout='constrained')
# For the published zero-median, zero-observed case, complement the lower-tail binomial interval.
m=d.median_threshold_power.to_numpy();lo=[];hi=[]
for v,n in zip(m,d.n):
 k=int(round(v*n));lo.append(beta.ppf(.025,k,n-k+1) if k else 0.);hi.append(beta.ppf(.975,k+1,n-k) if k<n else 1.)
ax[0].errorbar(x,m,yerr=[np.maximum(0,m-np.array(lo)),np.maximum(0,np.array(hi)-m)],fmt='o',capsize=3,label='Above null median')
v=d.discovery_5pct_power.to_numpy();ax[0].errorbar(x,v,yerr=[v-d.discovery_ci95_low,d.discovery_ci95_high-v],fmt='s',capsize=3,label=r'$p\leq0.05$')
ax[0].axhline(.9,color='0.6',ls=':');ax[0].set_ylim(0,1.07);ax[0].set_ylabel('Recovery fraction');ax[0].legend(frameon=False,fontsize=8)
if (~d.exclusion_at_90).any() and d.exclusion_at_90.any():
 a0=d.loc[~d.exclusion_at_90,'energy_erg'].max()/1e49;a1=d.loc[d.exclusion_at_90,'energy_erg'].min()/1e49
 if a0<a1:ax[1].axvspan(a0,a1,color='0.85',alpha=.6)
ax[1].errorbar(x,d.lower_tail_fraction,yerr=[np.maximum(0,d.lower_tail_fraction-d.lower_tail_ci95_low),np.maximum(0,d.lower_tail_ci95_high-d.lower_tail_fraction)],fmt='none',ecolor='0.5',capsize=3)
ax[1].scatter(x,d.p_mc_lower,s=24,label='Monte Carlo p');ax[1].axhline(.1,color='0.5',ls=':');ax[1].set_ylabel('Lower-tail probability');ax[1].set_ylim(bottom=0);ax[1].legend(frameon=False,fontsize=8)
for a,label in zip(ax,['a','b']):a.set_xlabel(r'Energy per SN ($10^{49}$ erg)');a.set_title(label,loc='left',fontweight='bold')
save(fig,'Figure_physical_energy')
