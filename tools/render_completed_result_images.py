"""Make separate, legible images of completed real-data E1/E2 results."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[1]
OUT=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs')
plt.rcParams.update({'font.size':9,'axes.linewidth':.8,'lines.linewidth':.8,
    'xtick.major.width':.8,'ytick.major.width':.8,'pdf.fonttype':42,'savefig.dpi':600})
p=pd.read_csv(R/'results/p3_predictive_by_seed.csv')
cov=pd.read_csv(R/'results/p3_coverage_inference.csv')
seeds=pd.read_csv(R/'results/p3_coverage_by_seed.csv')
models=['xgb','xgb_mono','lgbm','cat','gp','deep_ens']
names=['XGBoost','Monotone XGB','LightGBM','CatBoost','Gaussian process','Deep ensemble']
fig,ax=plt.subplots(figsize=(7.5,4.4),layout='constrained')
for j,(scheme,color,label) in enumerate([('random_rows','#0072B2','Random rows'),('mix_grouped','#E69F00','Mix groups'),('loso','#009E73','Held sources')]):
    means=[];errors=[]
    for model in models:
        v=p.loc[p.scheme.eq(scheme)&p.model.eq(model),'source_balanced_rmse'];assert len(v)==5
        means.append(v.mean());errors.append(v.std(ddof=1))
    ax.errorbar(np.arange(6)+(j-1)*.22,means,yerr=errors,fmt='o',ms=4,capsize=2,color=color,label=label)
ax.set_xticks(range(6),names,rotation=23,ha='right');ax.set_ylabel('Source-balanced RMSE (MPa)')
ax.set_ylim(6,17);ax.legend(frameon=False,ncol=3,loc='upper left');ax.spines[['top','right']].set_visible(False)
ax.set_title('Completed prediction benchmark: five fixed seeds',loc='left',pad=11)
for ext in ['png','pdf']:fig.savefig(R/f'figures/Completed_E1_prediction.{ext}',dpi=600,bbox_inches='tight')
plt.close(fig)

keys=['split_cp_random','xgb_pooled_source_cal','xgb_hcp_k0','pooled_cp_source_cal',
      'pooled_cp_normalized','cqr_source_cal','hcp_k0','gp_quantile','mondrian_source_cal','weighted_cp_approx']
labels=['Random-row CP (XGB)','Pooled source-held CP (XGB)','Source-rank CP (XGB)',
        'Pooled source-held CP','Normalised pooled CP','Source-held CQR','Source-rank CP','GP posterior',
        'Feature Mondrian','Estimated-weight CP']
c=cov.set_index('method').loc[keys]
uninformative=seeds[seeds.scheme.eq('loso')].groupby('method').infinite_lower_fraction.mean().reindex(keys)*100
fig,(ax,bx)=plt.subplots(1,2,figsize=(8.0,4.9),gridspec_kw={'width_ratios':[2.1,1]},layout='constrained',sharey=True)
y=np.arange(len(keys))
mean=c.coverage_mean.to_numpy()*100;lo=c.cluster_bootstrap_lower.to_numpy()*100;hi=c.cluster_bootstrap_upper.to_numpy()*100
ax.errorbar(mean,y,xerr=[mean-lo,hi-mean],fmt='o',ms=4,capsize=2,color='#0072B2')
ax.axvline(95,color='#D55E00',ls='--',lw=.8);ax.set_yticks(y,labels);ax.invert_yaxis()
ax.set_xlim(72,101);ax.set_xlabel('Source-balanced coverage (%)')
ax.set_title('(a) Coverage and source-cluster 95% CI',loc='left',fontsize=9)
for i,v in enumerate(mean):ax.text(min(v+.5,98.2),i-.12,f'{v:.1f}',fontsize=7,color='#183247')
bx.barh(y,uninformative,color='#E69F00',height=.52)
bx.set_xlim(0,52);bx.set_xlabel('Uninformative bounds (%)')
bx.set_title('(b) Negative-infinite lower bounds',loc='left',fontsize=9)
for i,v in enumerate(uninformative):bx.text(v+.8,i,f'{v:.1f}',va='center',fontsize=8)
for a in [ax,bx]:a.spines[['top','right']].set_visible(False);a.grid(False)
fig.supxlabel('63 held sources; five seeds. Infinite lower bounds count as covered.',fontsize=8)
for ext in ['png','pdf']:fig.savefig(R/f'figures/Completed_E2_coverage_utility.{ext}',dpi=600,bbox_inches='tight')
plt.close(fig)
OUT.mkdir(parents=True,exist_ok=True)
for src,dest in [('Completed_E1_prediction','正式结果图1_预测精度'),('Completed_E2_coverage_utility','正式结果图2_覆盖率与可用性')]:
    for ext in ['png','pdf']:shutil.copyfile(R/f'figures/{src}.{ext}',OUT/f'{dest}.{ext}')
print('Completed E1/E2 PNG and vector PDF figures exported')
