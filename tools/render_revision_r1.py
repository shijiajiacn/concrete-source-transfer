from pathlib import Path
import numpy as np,pandas as pd,json,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
R=Path(__file__).resolve().parents[1];D=R/'results/revision_r1';F=R/'figures/revision_r1';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
N={'split_cp_random':'Random CP-XGB','xgb_pooled_source_cal':'Pooled CP-XGB','xgb_hcp_k0':'OPS CP-XGB','pooled_cp_source_cal':'Pooled CP-selected','pooled_cp_normalized':'Normalized pooled CP','cqr_source_cal':'CQR','hcp_k0':'Normalized OPS CP','gp_quantile':'GP predictive quantile','mondrian_source_cal':'Mondrian CP','weighted_cp_approx':'Estimated-weight CP','xgb_equal_source_pooled':'ES+ infinity atom','xgb_CDF_pool':'CDF pooling'}
cols=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00','#56B4E9']
def save(fig,n):
 for ext in ['png','pdf']:fig.savefig(F/f'{n}.{ext}',bbox_inches='tight',dpi=350)
 plt.close(fig)
for old,new in [('Figure_1_data','R1_Fig1'),('Figure_3_matched','R1_Fig3')]:
 for ext in ['png','pdf']:shutil.copyfile(R/f'figures/illustrated/{old}.{ext}',F/f'{new}.{ext}')
fig,ax=plt.subplots(figsize=(10,4.1));ax.set_xlim(0,12);ax.set_ylim(-1,5);ax.axis('off')
labels=['Random-record validation','Mixture-grouped validation','Source-held validation']
for row,label in enumerate(labels):
 y=4-row*1.35;ax.text(0,y+.3,label,fontsize=10,weight='bold')
 for g in range(6):
  for j in range(4):
   # Schematic role allocation only; not actual dataset counts.
   role=([0,0,1,2][j] if row==0 else [0,1,0,2][j] if row==1 else [0,0,0,1,1,2][g])
   ax.add_patch(Rectangle((3.65+g*1.25+j*.23,y),.2,.43,color=cols[role]))
 ax.text(3.65,y-.3,['Sources appear in multiple roles','Whole mixture groups stay together; sources may overlap','Whole sources excluded from fitting; linked test mixtures purged'][row],fontsize=8)
for j,lab in enumerate(['Fit','Calibration','Test']):ax.add_patch(Rectangle((j*2+.1,-.8),.25,.25,color=cols[j]));ax.text(j*2+.45,-.68,lab,va='center')
ax.text(6.5,-.68,'Schematic: six source blocks, not sample proportions',fontsize=8,va='center');save(fig,'R1_Fig2')
cov=pd.read_csv(R/'results/p3_coverage_inference.csv').set_index('method');cs=pd.read_csv(R/'results/p3_coverage_by_seed.csv');cs=cs[cs.scheme=='loso'].groupby('method').infinite_lower_fraction.mean()
methods=list(N)[:10];fig,axs=plt.subplots(1,2,figsize=(10.5,4.5),gridspec_kw={'width_ratios':[3,1]},layout='constrained');ys=np.arange(len(methods))
for k,m in enumerate(methods):
 v=cov.loc[m];axs[0].errorbar(100*v.coverage_mean,k,xerr=[[100*(v.coverage_mean-v.cluster_bootstrap_lower)],[100*(v.cluster_bootstrap_upper-v.coverage_mean)]],fmt='o',color=cols[0],capsize=2);axs[1].barh(k,100*cs[m],color=cols[4])
axs[0].set_yticks(ys,[N[m] for m in methods]);axs[0].invert_yaxis();axs[0].axvline(95,ls='--',color='gray');axs[0].set_xlabel('Source-balanced coverage (%)');axs[1].set_yticks(ys,[]);axs[1].invert_yaxis();axs[1].set_xlabel('Non-finite bounds (%)');save(fig,'R1_Fig4')
fig,axs=plt.subplots(1,3,figsize=(11,3.5),layout='constrained');z=json.loads((D/'controlled_summary.json').read_text());p=json.loads((D/'analysis_summary.json').read_text());
for k,(lab,v) in enumerate([('Calibration origin',z['coverage_difference_pp']),('OPS vs pooled',p['paired_coverage_pp'])]):
 axs[0].errorbar(v['mean'],k,xerr=[[v['mean']-v['ci95'][0]],[v['ci95'][1]-v['mean']]],fmt='o',color=cols[k],capsize=3)
axs[0].set_yticks([0,1],['Excluded minus within','OPS minus pooled']);axs[0].axvline(0,color='gray',ls='--');axs[0].set_xlabel('Paired coverage difference (pp)');axs[0].set_title('(a) Paired source bootstrap',loc='left')
r=pd.read_csv(D/'ops_repeats.csv').groupby('repeat').coverage.mean()*100;axs[1].hist(r,bins=16,color=cols[0]);axs[1].axvline(95,color='gray',ls='--');axs[1].set_xlabel('Coverage across each repeated draw (%)');axs[1].set_ylabel('Repetitions');axs[1].set_title('(b) 200 OPS redraws',loc='left')
a=pd.read_csv(D/'alpha_summary.csv')
for m,col in zip(a.method.unique(),cols):
 t=a[a.method==m];axs[2].plot(100*(1-t.alpha),100*t.coverage,'o-',color=col,label={'CQR_fixed_q05':'CQR (fixed q05)','xgb_CDF_pool':'CDF pooling','xgb_OPS':'OPS-XGB','xgb_equal_source_pooled':'ES+ atom','xgb_pooled':'Pooled-XGB'}[m])
axs[2].plot([80,95],[80,95],'--',color='gray');axs[2].set_xlabel('Nominal coverage (%)');axs[2].set_ylabel('Observed coverage (%)');axs[2].legend(fontsize=6);axs[2].set_title('(c) Calibration levels',loc='left');save(fig,'R1_Fig5')
s=pd.read_csv(D/'screening_summary.csv');sel=['split_cp_random','xgb_pooled_source_cal','xgb_hcp_k0','cqr_source_cal','xgb_equal_source_pooled','xgb_CDF_pool'];fig,axs=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
for ax,c in zip(axs,[30,40,50]):
 for m,col in zip(sel,cols):
  t=s[(s.method==m)&(s.target==c)].iloc[0];ax.scatter(100*t.acceptance,100*t.conditional_failure,color=col,label=N[m],s=35)
 ax.axhline(5,color='gray',ls='--',lw=.7);ax.set_title(f'Target {c} MPa');ax.set_xlabel('Source-balanced acceptance (%)');ax.set_ylim(-1,23)
axs[0].set_ylabel('Failure conditional on acceptance (%)');axs[1].legend(fontsize=6,loc='upper right');save(fig,'R1_Fig6')
d=pd.read_csv(D/'residual_decomposition.csv').groupby('model')[['bias2','within_var']].mean();fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained');names=['xgb','xgb_mono','lgbm','cat','gp','deep_ens'];v=d.loc[names];axs[0].bar(np.arange(6),v.bias2,color=cols[0],label='Squared source mean residual');axs[0].bar(np.arange(6),v.within_var,bottom=v.bias2,color=cols[2],label='Within-source residual variance');axs[0].set_xticks(np.arange(6),['XGB','Mono-XGB','LGBM','CatBoost','GP','Ensemble'],rotation=20);axs[0].set_ylabel('Source-balanced MSE (MPa²)');axs[0].legend(fontsize=7)
c=pd.read_csv(R/'results/p3_coverage_by_source.csv');c=c[c.scheme=='loso'].groupby(['method','source']).coverage.mean()
for m,col in zip(sel[:4],cols):
 v=np.sort(c.loc[m].to_numpy());axs[1].step(100*v,np.arange(1,len(v)+1)/len(v),where='post',label=N[m],color=col)
axs[1].axvline(90,color='gray',ls='--');axs[1].set_xlabel('Within-source coverage (%)');axs[1].set_ylabel('Fraction of sources');axs[1].legend(fontsize=7);axs[0].set_title('(a) Error decomposition',loc='left');axs[1].set_title('(b) Source coverage distribution',loc='left');save(fig,'R1_Fig7')
print('Seven main figures rendered')
