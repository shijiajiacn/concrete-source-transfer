from pathlib import Path
import numpy as np,pandas as pd,json,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
R=Path(__file__).resolve().parents[1];D=R/'results/revision_r2';F=R/'figures/revision_r2';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
colors=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9']
def save(fig,name):
 for ext in ['pdf','png']:fig.savefig(F/(name+'.'+ext),bbox_inches='tight',dpi=330)
 plt.close(fig)
for old,new in [('Figure_1_data','R2_Fig1'),('Figure_3_matched','R2_Fig3')]:
 for ext in ['pdf','png']:shutil.copyfile(R/'figures/illustrated'/(old+'.'+ext),F/(new+'.'+ext))
fig,ax=plt.subplots(figsize=(10.5,4.8));ax.set_xlim(0,12);ax.set_ylim(0,6);ax.axis('off')
def box(x,y,w,h,txt,col):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.07',facecolor=col,edgecolor='white',alpha=.15));ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=9)
def arr(a,b,style='-|>'):ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=14,color='#555555'))
box(.2,4.6,11.5,1.0,'One held-out source T; linked test mixtures purged from all other roles\nSame held-out records and five seeds throughout',colors[3])
box(.3,2.5,3.3,1.3,'Fit sources\nReserve mixture groups for A\nKeep eligible represented sources',colors[0]);box(4.2,2.5,3.3,1.3,'19 excluded sources\nAvailable calibration pool B\nSame source-eligibility rule as A',colors[1]);box(8.2,2.5,3.1,1.3,'Common fitting data F\nNo A, B or T mixture groups\nFour fixed predictors',colors[2])
arr((3.6,3.1),(4.2,3.1),'<->');ax.text(3.9,3.5,'equal n',ha='center',fontsize=8);arr((8.15,2.5),(7.45,1.6))
box(.3,.4,7.2,1.4,'A: within-source residuals    versus    B: excluded-source residuals\nSame fitted predictor, calibration record count and test records\nCompare coverage, margin and 28-day screening',colors[4]);box(8.2,.4,3.1,1.4,'Separate sensitivities\nUCI removal from F/A/B\nNested 19 / 29 / 39 sources',colors[5]);arr((2,2.4),(2,1.85));arr((5.8,2.4),(5.8,1.85));save(fig,'R2_Fig2')
# Error structure: corrected source component, conditional coverage and margin, tail distribution.
fig,axs=plt.subplots(2,2,figsize=(10.5,7.0),layout='constrained')
d=pd.read_csv(D/'decomposition_summary.csv').set_index('model');names=['xgb','xgb_mono','lgbm','cat','gp','deep_ens'];pos=np.arange(6)
for j,(k,lab) in enumerate([('bias2','Uncorrected'),('bias2_iid','Record correction'),('bias2_cluster','Mixture-cluster correction')]):axs[0,0].bar(pos+(j-1)*.24,100*d.loc[names,k]/d.loc[names,'mse'],width=.24,color=colors[j],label=lab)
axs[0,0].set_xticks(pos,['XGB','Mono-XGB','LGBM','CatBoost','GP','Ensemble'],rotation=20);axs[0,0].set_ylabel('Source-mean component / MSE (%)');axs[0,0].legend(fontsize=8.5);axs[0,0].set_title('(a) Noise corrections',loc='left')
cond=pd.read_csv(D/'conditional_summary.csv');sel=['Random CP-XGB','Pooled CP-XGB','OPS CP-XGB','CQR'];labels=['≤30','30–40','40–50','50–60','>60']
for m,col in zip(sel,colors):
 z=cond[(cond.axis=='prediction')&(cond.method==m)];axs[0,1].plot(z.bin,100*z.coverage,'o-',color=col,label=m);axs[1,0].plot(z.bin,z.own_margin,'o-',color=col,label=m)
for ax in [axs[0,1],axs[1,0]]:ax.set_xticks(range(5),labels);ax.set_xlabel('Common XGBoost prediction bin (MPa)')
axs[0,1].axhline(95,color='gray',ls='--');axs[0,1].set_ylabel('Source-balanced coverage (%)');axs[0,1].set_title('(b) Coverage by strength',loc='left');axs[0,1].legend(fontsize=8.5)
axs[1,0].set_ylabel('Margin from own point predictor (MPa)');axs[1,0].set_title('(c) Margins by strength',loc='left')
c=pd.read_csv(R/'results/p3_coverage_by_source.csv').query('scheme=="loso"').groupby(['method','source']).coverage.mean()
for key,lab,col in zip(['split_cp_random','xgb_pooled_source_cal','xgb_hcp_k0','cqr_source_cal'],sel,colors):v=np.sort(c.loc[key]);axs[1,1].step(100*v,np.arange(1,len(v)+1)/len(v),where='post',color=col,label=lab)
axs[1,1].set_xlabel('Within-source coverage (%)');axs[1,1].set_ylabel('Fraction of sources');axs[1,1].axvline(90,color='gray',ls='--');axs[1,1].set_title('(d) Source coverage distribution',loc='left');save(fig,'R2_Fig4')
# Main controlled result and the mapping of alpha to margins.
c=pd.read_csv(D/'controlled_curves_by_source.csv');cs=pd.read_csv(D/'controlled_curves.csv');summ=json.loads((D/'summary.json').read_text());z=c.query('experiment=="controlled" and model=="xgb" and alpha==.05').groupby(['source','origin']).coverage.mean().unstack();z=z.sort_values('within')
fig,axs=plt.subplots(1,3,figsize=(11.4,4.0),layout='constrained');idx=np.arange(len(z));axs[0].vlines(idx,100*z.within,100*z.excluded,color='#bbbbbb',lw=.7);axs[0].scatter(idx,100*z.within,s=10,color=colors[0],label='Within source');axs[0].scatter(idx,100*z.excluded,s=10,color=colors[1],label='Excluded source');axs[0].set_xlabel('Ordered test sources');axs[0].set_ylabel('Coverage (%)');axs[0].legend(fontsize=8.5);axs[0].set_title('(a) Paired sources',loc='left')
for j,(m,lab) in enumerate([('xgb','XGBoost'),('cat','CatBoost'),('ridge_all','Ridge: all features'),('ridge_age_wb','Ridge: age + w/b')]):
 v=summ['controlled_'+m]['coverage'];axs[1].errorbar(v['mean'],j,xerr=[[v['mean']-v['lo']],[v['hi']-v['mean']]],fmt='o',color=colors[j],capsize=3)
axs[1].set_yticks(range(4),['XGBoost','CatBoost','Ridge: all','Ridge: age + w/b']);axs[1].axvline(0,color='gray',ls='--');axs[1].set_xlabel('Coverage improvement (pp)');axs[1].set_title('(b) Predictor comparisons',loc='left')
for origin,col,lab in [('within',colors[0],'Within source'),('excluded',colors[1],'Excluded source')]:
 t=cs[(cs.experiment=='controlled')&(cs.model=='xgb')&(cs.origin==origin)];t=t[np.isfinite(t.margin)];axs[2].plot(t.margin,100*t.coverage,'-',color=col,label=lab)
 for alpha,marker in [(.05,'o'),(.02,'s')]:
  zz=t[np.isclose(t.alpha,alpha)];axs[2].scatter(zz.margin,100*zz.coverage,color=col,marker=marker,s=30)
axs[2].axhline(95,color='gray',ls='--');axs[2].set_xlabel('Mean margin (MPa)');axs[2].set_ylabel('Coverage (%)');axs[2].set_title('(c) Coverage–margin curves',loc='left');axs[2].legend(fontsize=8.5);save(fig,'R2_Fig5')
# OPS conditional redraw variation and calibration-source rank resolution.
fig,axs=plt.subplots(1,3,figsize=(11.2,3.6),layout='constrained');rp=pd.read_csv(D/'ops_paired_redraws.csv').groupby('repeat').difference.mean()*100;axs[0].hist(rp,bins=16,color=colors[2]);axs[0].axvline(0,color='gray',ls='--');axs[0].set_xlabel('OPS minus pooled coverage (pp)');axs[0].set_ylabel('Repeated draws');axs[0].set_title('(a) OPS redraw differences',loc='left')
bg=pd.read_csv(D/'source_count_summary.csv')
for method,col in [('Pooled',colors[1]),('CDF pooling',colors[0]),('OPS (200-draw mean)',colors[2]),('Mean-threshold OPS',colors[3])]:
 z=bg[bg.method==method];axs[1].plot(z.S,z.margin,'o-',color=col,label=method);axs[2].plot(z.S,100*z.coverage,'o-',color=col,label=method)
axs[1].set_ylabel('Mean margin (MPa)');axs[2].set_ylabel('Coverage (%)');axs[2].axhline(95,color='gray',ls='--')
for ax in axs[1:]:ax.set_xticks([19,29,39],['19\nrank 19','29\nrank 29','39\nrank 38']);ax.set_xlabel('Calibration sources / OPS rank')
axs[1].set_title('(b) Source count and margin',loc='left');axs[2].set_title('(c) Source count and coverage',loc='left');axs[1].legend(fontsize=8);save(fig,'R2_Fig6')
r=pd.read_csv(D/'risk_curves.csv');pts=pd.read_csv(D/'screening28_summary.csv');fig,axs=plt.subplots(1,3,figsize=(11.3,4.0),layout='constrained')
for ax,c in zip(axs,[30,40,50]):
 for method,col in zip(sel,colors):
  v=r[(r.method==method)&(r.target==c)&r.acceptance.gt(0)].sort_values('acceptance');ax.plot(100*v.acceptance,100*v.conditional_failure,color=col,lw=1.3,label=method)
  p=pts[(pts.method==method)&(pts.target==c)].iloc[0];ax.scatter(100*p.acceptance,100*p.conditional_failure,color=col,s=32,zorder=3)
 p=pts[(pts.method=='Point XGB')&(pts.target==c)].iloc[0];ax.scatter(100*p.acceptance,100*p.conditional_failure,color='black',marker='*',s=70,label='Point XGB');ax.axhline(5,color='gray',ls='--');ax.set_xlabel('Acceptance (%)');ax.set_title(f'{c} MPa target');ax.set_xlim(0,100);ax.set_ylim(0,30)
axs[0].set_ylabel('Conditional failure (%)');axs[1].legend(fontsize=8);save(fig,'R2_Fig7')
# Supplement: all risk curves including deterministic counterparts.
fig,axs=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
for ax,c in zip(axs,[30,40,50]):
 for method,col in zip(r.method.unique(),colors):
  z=r[(r.method==method)&(r.target==c)&r.acceptance.gt(0)].sort_values('acceptance');ax.plot(100*z.acceptance,100*z.conditional_failure,color=col,label=method)
 ax.axhline(5,color='gray',ls='--');ax.set_title(f'{c} MPa');ax.set_xlabel('Acceptance (%)')
axs[0].set_ylabel('Conditional failure (%)');axs[1].legend(fontsize=8);save(fig,'R2_FigS7')
print('Rendered seven main figures and one new supplementary figure')
