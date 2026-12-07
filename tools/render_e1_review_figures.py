"""Export provisional tree E1 figures and an explicitly analytic rank diagram."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size':9,'axes.linewidth':.8,'lines.linewidth':.8,
    'xtick.major.width':.8,'ytick.major.width':.8,'pdf.fonttype':42,'savefig.dpi':600})
models=['cat','xgb','xgb_mono','lgbm'];labels=['CatBoost','XGBoost','Monotone XGB','LightGBM']
s=pd.read_csv(R/'results/e1_review_by_seed.csv');matched=pd.read_csv(R/'results/e1_review_matched_rows.csv')
fig,ax=plt.subplots(1,3,figsize=(13.2,4.0),layout='constrained')
colors=['#0072B2','#E69F00','#D55E00']
for j,scheme in enumerate(['random_rows','mix_grouped','loso']):
    means=[];sd=[]
    for model in models:
        v=s.loc[s.scheme.eq(scheme)&s.model.eq(model),'source_balanced_rmse']
        means.append(v.mean());sd.append(v.std(ddof=1))
    ax[0].errorbar(np.arange(4)+(j-1)*.22,means,yerr=sd,fmt='o',ms=3,capsize=2,color=colors[j],label=scheme.replace('_',' '))
ax[0].set_xticks(range(4),labels,rotation=25,ha='right');ax[0].set_ylabel('Source-balanced RMSE (MPa)')
ax[0].legend(frameon=False,fontsize=8);ax[0].set_title('(a) Fixed tree pipelines',loc='left')
t=matched[matched.model.eq('cat')&matched.diagnostic_scheme.eq('random_rows')].groupby('source')[['diagnostic_MSE','loso_MSE']].mean()**.5
ax[1].scatter(t.diagnostic_MSE,t.loso_MSE,s=13,color='#0072B2',alpha=.75)
v=max(t.max())*1.05;ax[1].plot([0,v],[0,v],'--',color='grey',lw=.8)
ax[1].set(xlim=(0,v),ylim=(0,v),xlabel='Random-row RMSE (MPa)',ylabel='Source-held RMSE (MPa)')
ax[1].set_title('(b) Same observations: CatBoost',loc='left')
rows=s[s.scheme.eq('loso')&s.model.isin(models)].groupby('model')[['pooled_rmse','source_balanced_rmse']].mean()
for i,model in enumerate(models):
    ranks=[rows.pooled_rmse.rank().loc[model],rows.source_balanced_rmse.rank().loc[model]]
    ax[2].plot([0,1],ranks,'o-',ms=4,color=['#0072B2','#D55E00','#009E73','#CC79A7'][i],label=labels[i])
ax[2].set_xticks([0,1],['Row-weighted','Source-balanced']);ax[2].set_yticks([1,2,3,4]);ax[2].invert_yaxis()
ax[2].set_ylabel('Rank by mean RMSE');ax[2].set_title('(c) Aggregation changes ranks',loc='left')
ax[2].legend(frameon=False,fontsize=7,loc='center left',bbox_to_anchor=(1.01,.5))
for a in ax:a.spines[['top','right']].set_visible(False);a.grid(False)
for suffix in ['pdf','png']:fig.savefig(R/f'figures/Review_Fig1_tree_validation.{suffix}',bbox_inches='tight',dpi=600)
plt.close(fig)
alpha=.05;r=np.linspace(.1,1,901);need=np.ceil(1/(alpha*r)-1e-10).astype(int)-1
fig,ax=plt.subplots(figsize=(6.8,4.0),layout='constrained')
ax.step(r,need,where='post',color='#0072B2',label='Rank requirement if joint budget = 0.05 r')
ax.axhline(19,color='#D55E00',ls='--',label='Current calibration count: 19')
ax.axhline(36,color='#009E73',ls=':',label='Other common-budget sources: at most 36')
ax.scatter([.5],[39],s=20,color='black');ax.annotate('r = 0.5: at least 39',(0.5,39),xytext=(.53,65),arrowprops={'arrowstyle':'-','lw':.8})
ax.set(xlabel='Assumed lower bound r on issuance probability',ylabel='Required independent calibration sources',xlim=(.1,1),ylim=(0,205))
ax.legend(frameon=False,fontsize=8);ax.spines[['top','right']].set_visible(False);ax.grid(False)
for suffix in ['pdf','png']:fig.savefig(R/f'figures/Review_Fig2_calibration_resolution.{suffix}',bbox_inches='tight',dpi=600)
plt.close(fig)
grid=[]
for rate in [1,.9,.8,.5,.25,.1]:grid.append(dict(assumed_issuance_lower_bound=rate,alpha=alpha,required_calibration_sources=int(np.ceil(1/(alpha*rate)-1e-10)-1),analytic_not_experimental=True))
pd.DataFrame(grid).to_csv(R/'results/review_analytic_source_requirements.csv',index=False)
# Generated result macros used in the working LaTeX draft.
e=json.loads((R/'results/e1_evidence_for_writing.json').read_text());a=e['matched_catboost']['random_rows'];b=e['matched_catboost']['mix_grouped']
values={'CatMatchedRandom':a['diagnostic_source_RMSE'],'CatMatchedSource':a['loso_source_RMSE'],
        'CatMatchedGrouped':b['diagnostic_source_RMSE'],'CatMatchedSourceGrouped':b['loso_source_RMSE'],
        'CatRandomIncreasePercent':100*a['relative_RMSE_increase'],'CatGroupedIncreasePercent':100*b['relative_RMSE_increase'],
        'DominantSourcePercent':100*1115/2457,'TreeRMSEMin':min(v['loso']['source_balanced_rmse']['mean'] for v in e['models'].values()),
        'TreeRMSEMax':max(v['loso']['source_balanced_rmse']['mean'] for v in e['models'].values())}
macros='% Generated from e1_evidence_for_writing.json; provisional tree E1 only\n'
for key,value in values.items():macros+=f'\\newcommand{{\\{key}}}{{{value:.2f}}}\n'
(R/'paper/auto_review_numbers.tex').write_text(macros)
lines=['% Provisional E1 tree pipelines, five seed means and sample SDs',r'\begin{tabular}{lrrr}',r'\toprule',r'Predictor & Random rows & Mix grouped & Source holdout \\',r'\midrule']
for model,label in zip(models,labels):
    cells=[]
    for scheme in ['random_rows','mix_grouped','loso']:
        v=s.loc[s.model.eq(model)&s.scheme.eq(scheme),'source_balanced_rmse'];cells.append(f'{v.mean():.2f} $\\pm$ {v.std(ddof=1):.2f}')
    lines.append(label+' & '+' & '.join(cells)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}','']
(R/'paper/table_review_tree_e1.tex').write_text('\n'.join(lines))
print('Rendered provisional empirical E1 and analytic rank diagrams')
