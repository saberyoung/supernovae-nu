"""Plot existing simulation products only; no Monte Carlo or IceCube fits."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import argparse
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(); p.add_argument("--results",type=Path,default=R/"work/physical_summary"); a=p.parse_args(); N=a.results; F=R/"figures/output"; F.mkdir(parents=True,exist_ok=True)
obs=pd.read_csv(N/"observed_statistics.csv").set_index("method").ts
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
keys=['equal','mu_proxy','distance_removed_proxy']; names=['Equal','Physical','Distance removed']
old=pd.read_csv(N/'appendix_null_200.csv'); new=pd.read_csv(N/'appendix_null_800.csv'); c=pd.read_csv(N/'appendix_null_crosscheck.csv').set_index('method')
fig,ax=plt.subplots(1,3,figsize=(7.1,2.45),sharey=True,layout='constrained')
for a,k,n in zip(ax,keys,names):
    for d,label,col,ls in [(old,f'Pilot ({len(old)})','#858585','--'),(new,f'Independent ({len(new)})','#245d96','-')]:
        t=np.sort(d[k].to_numpy()); x=np.unique(np.r_[0,t]); y=np.array([(t>v).mean() for v in x]); a.step(x,y,where='post',label=label,color=col,ls=ls,lw=1.3)
    a.axhline(.05,color='0.65',ls=':',lw=1); a.axvline(c.loc[k,'new_threshold'],color='#245d96',ls=':',lw=1); a.axvline(obs[k],color='#a34428',ls='-.',lw=1); a.set_title(n); a.set_xlabel('Stacked TS'); a.set_xlim(left=-.04); a.set_ylim(0,.21)
ax[0].set_ylabel(r'$P(T_{\rm stack}>t)$'); ax[0].legend(frameon=False,loc='upper right'); fig.savefig(F/'Figure_appendix_null.pdf'); plt.close(fig)
# Timing: show the 24 paired realizations, including zeros, on symlog axes.
t=pd.read_csv(N/'appendix_timing.csv'); arms=['peak_30d','early_minus30d_5d','late_plus60d_30d']; labels=['Matched','Early','Late']
fig,ax=plt.subplots(1,3,figsize=(7.1,2.65),layout='constrained')
for a,k,n in zip(ax,keys,names):
    p=t[t.arm.isin(arms)].pivot(index='seed',columns='arm',values=k+'_ts')[arms]; assert p.shape[1]==3 and not p.isna().any().any()
    for v in p.to_numpy(): a.plot(range(3),v,'o-',color='0.60',alpha=.45,lw=.6,ms=2.5)
    a.plot(range(3),p.median(),'o-',color='#245d96',lw=2,ms=4,label='Median'); a.axhline(c.loc[k,'new_threshold'],color='#a34428',ls=':',lw=1,label='5% threshold'); a.set_xticks(range(3),labels); a.set_yscale('symlog',linthresh=.1); a.set_ylim(bottom=-.005); a.set_title(n)
ax[0].set_ylabel('Stacked TS (symlog)'); ax[1].legend(loc='best',frameon=False,fontsize=7); fig.savefig(F/'Figure_appendix_timing.pdf'); plt.close(fig)
# Same 241 frozen optical coordinates, no PCA refit.
d=pd.read_csv(N/'appendix_source_response.csv'); assert len(d)==241 and (d.mu>0).all()
fig,ax=plt.subplots(1,2,figsize=(7.1,2.9),layout='constrained',sharey=True)
for a,k,lab in [(ax[0],'mu',r'Expected tracks $\mu_j$'),(ax[1],'muD2',r'$\mu_j D_{L,j}^2$ (Mpc$^2$)')]:
    v=d[k]; s=a.scatter(d.PC1,d.PC2,c=v,norm=LogNorm(v.min(),v.max()),cmap='viridis',s=19,linewidths=.18,edgecolors='0.25'); a.set_xlabel('PC1'); fig.colorbar(s,ax=a,label=lab,pad=.025,shrink=.9)
ax[0].set_ylabel('PC2'); fig.savefig(F/'Figure_appendix_response.pdf'); plt.close(fig)
