"""Additional manuscript figures from frozen observed/synthetic result tables.

No refitting, new hypothesis tests, filtering on performance, or altered outcomes.
"""
from pathlib import Path
import json, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

R=Path(__file__).resolve().parents[1]
D=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs/SCI_illustrated')
D.mkdir(parents=True,exist_ok=True)
FD=R/'figures/illustrated';FD.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,
 'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.7,'pdf.fonttype':42,'savefig.dpi':600,'font.family':'DejaVu Sans'})
COLORS=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00','#56B4E9']
MODELS=['xgb','xgb_mono','lgbm','cat','gp','deep_ens']
NAMES=['XGBoost','Monotone XGB','LightGBM','CatBoost','Gaussian process','Neural ensemble']
METHODS=['split_cp_random','xgb_pooled_source_cal','xgb_hcp_k0','pooled_cp_source_cal',
 'pooled_cp_normalized','cqr_source_cal','hcp_k0','gp_quantile','mondrian_source_cal','weighted_cp_approx']
LABELS=['Random-row CP (XGB)','Pooled source-held CP (XGB)','Source-rank CP (XGB)',
 'Pooled source-held CP','Normalized pooled CP','Source-held CQR','Normalized source-rank CP',
 'GP predictive quantile','Mondrian CP','Estimated-weight CP']
def save(fig,stem):
    for ext in ['pdf','png']:
        p=FD/f'{stem}.{ext}';fig.savefig(p,bbox_inches='tight',dpi=600);shutil.copyfile(p,D/p.name)
    plt.close(fig)
def ecdf(ax,values,**kwargs):
    v=np.sort(values);ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',**kwargs)

def main():
    sizes=pd.read_csv(R/'results/p2_source_sizes.csv')
    sources=sorted(sizes.loc[sizes.evaluation_eligible,'source_block'])
    assert len(sources)==63
    key=sizes.set_index('source_block').loc[sources].reset_index()
    key.insert(0,'figure_source_id',np.arange(1,64));key.to_csv(D/'figure_source_key.csv',index=False)
    x=pd.read_parquet(R/'data/processed/primary_features.parquet')
    pred=pd.read_csv(R/'results/p3_predictive_by_source.csv');pred=pred[pred.scheme.eq('loso')]
    predseed=pd.read_csv(R/'results/p3_predictive_by_seed.csv');predseed=predseed[predseed.scheme.eq('loso')]
    cov=pd.read_csv(R/'results/p3_coverage_by_source.csv');cov=cov[cov.scheme.eq('loso')]
    cmat=cov.groupby(['method','source']).coverage.mean().unstack().reindex(index=METHODS,columns=sources)
    mmat=cov.groupby(['method','source']).mean_margin.mean().unstack().reindex(index=METHODS,columns=sources)
    assert not cmat.isna().any().any()

    # Figure 1: empirical source imbalance and composition/age support.
    fig,axs=plt.subplots(1,3,figsize=(10.4,3.1),layout='constrained')
    a=sizes.sort_values('rows',ascending=False).reset_index(drop=True)
    axs[0].bar(np.arange(1,len(a)+1),a.rows,color=np.where(a.evaluation_eligible,'#0072B2','#bdbdbd'),width=1)
    axs[0].set_yscale('log');axs[0].set_xlabel('Source rank by number of records');axs[0].set_ylabel('Records per source (log scale)')
    axs[0].set_title('(a) Unequal source contributions',loc='left')
    axs[0].text(.97,.95,'136 sources; 2,735 records\nBlue: 63 evaluation-eligible sources',transform=axs[0].transAxes,ha='right',va='top',fontsize=7.6)
    v=axs[1].scatter(x.w_b,x.binder,c=x.scm_frac,cmap='viridis',vmin=0,vmax=1,s=6,alpha=.6,linewidths=0)
    axs[1].set_xlabel('Water-to-binder ratio');axs[1].set_ylabel('Binder content (kg/m³)')
    axs[1].set_title('(b) Observed mixture composition',loc='left');cb=fig.colorbar(v,ax=axs[1],shrink=.75);cb.set_label('SCM mass fraction',size=8);cb.solids.set_rasterized(False)
    axs[2].hist(x.age_d,bins=np.geomspace(1,366,19),color='#009E73',edgecolor='white',lw=.3)
    axs[2].set_xscale('log');axs[2].set_xticks([1,7,28,90,365],[1,7,28,90,365]);axs[2].set_xlabel('Age (days; log scale)');axs[2].set_ylabel('Records')
    axs[2].set_title('(c) Age distribution',loc='left');axs[2].axvline(28,color='#333333',ls='--',lw=.8)
    save(fig,'Figure_1_data')

    # Figure 3: identical-observation comparisons, no new significance tests.
    matched=pd.read_csv(R/'results/e1_review_matched_rows.csv')
    infer=pd.read_csv(R/'results/e1_review_matched_inference_trees.csv')
    fig=plt.figure(figsize=(8.6,6.3),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[1,1.05])
    panels=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1])]
    for ax,scheme,name in zip(panels,['random_rows','mix_grouped'],['Random rows','Mixture groups']):
        v=matched[(matched.model=='cat')&(matched.diagnostic_scheme==scheme)].groupby('source')[['diagnostic_MSE','loso_MSE']].mean()
        assert len(v)==63
        dx=np.sqrt(v.diagnostic_MSE);dy=np.sqrt(v.loso_MSE);lim=max(dx.max(),dy.max())*1.08
        ax.scatter(dx,dy,s=17,alpha=.75,color='#0072B2',edgecolor='white',linewidth=.35)
        ax.plot([0,lim],[0,lim],ls='--',color='#888888',lw=.8);ax.set_xlim(0,lim);ax.set_ylim(0,lim)
        ax.set_xlabel(name+' RMSE (MPa)');ax.set_ylabel('Source-held RMSE (MPa)')
        ax.set_title(('(a)' if scheme=='random_rows' else '(b)')+' CatBoost, matched observations',loc='left')
        ax.text(.04,.93,f'{int((dy>dx).sum())}/63 sources above equality',transform=ax.transAxes,fontsize=8)
    ax=fig.add_subplot(gs[1,:]);order=[(s,m) for s in ['random_rows','mix_grouped'] for m in MODELS[:4]]
    vals=infer.set_index(['diagnostic_scheme','model']).loc[order]
    ys=np.arange(8);means=vals.mean_MSE_increase.to_numpy()
    ax.errorbar(means,ys,xerr=[means-vals.bootstrap_MSE_increase_lower.to_numpy(),vals.bootstrap_MSE_increase_upper.to_numpy()-means],fmt='o',color='#009E73',capsize=2,ms=4)
    ax.set_yticks(ys,[('Rows / ' if s=='random_rows' else 'Mixtures / ')+NAMES[MODELS.index(m)] for s,m in order]);ax.invert_yaxis()
    ax.axvline(0,color='#888888',lw=.8,ls='--');ax.set_xlim(0,max(vals.bootstrap_MSE_increase_upper)*1.06)
    ax.set_xlabel('Source-held minus internal MSE (MPa²)');ax.set_title('(c) Mean difference and source-bootstrap 95% interval',loc='left')
    save(fig,'Figure_3_matched')

    # Figure 4: aggregation-sensitive rankings and the complete source pattern.
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8.6,5.9),height_ratios=[1,1.05],layout='constrained')
    means=predseed[predseed.model.isin(MODELS[:4])].groupby('model')[['pooled_rmse','source_balanced_rmse']].mean()
    xpos=np.arange(4)
    for offset,col,label,color in [(-.12,'pooled_rmse','Row weighted','#E69F00'),(.12,'source_balanced_rmse','Source balanced','#0072B2')]:
        values=means.loc[MODELS[:4],col].to_numpy()
        ax.scatter(xpos+offset,values,label=label,color=color,s=30)
        for xp,y in zip(xpos+offset,values):ax.text(xp,y+.035,f'{y:.2f}',ha='center',fontsize=7.5)
    ax.set_xticks(xpos,NAMES[:4]);ax.set_ylabel('Held-source RMSE (MPa)');ax.set_ylim(11.4,13.05)
    ax.legend(frameon=False,ncol=2,loc='upper right',fontsize=8);ax.set_title('(a) Aggregation changes the leading point estimate',loc='left')
    rmse=np.sqrt(pred[pred.model.isin(MODELS)].groupby(['model','source']).mse.mean().unstack().loc[MODELS,sources])
    rmse.to_csv(D/'figure_source_rmse.csv')
    v=bx.pcolormesh(np.arange(63),np.arange(6),rmse,cmap='magma_r',vmin=0,vmax=float(rmse.to_numpy().max()),shading='nearest');bx.invert_yaxis()
    bx.set_yticks(range(6),NAMES);bx.set_xticks(np.arange(0,63,10),np.arange(1,64,10));bx.set_xlabel('Source identifier (fixed order; mapping supplied)')
    bx.set_title('(b) Error heterogeneity across all 63 held sources',loc='left')
    cb=fig.colorbar(v,ax=bx,shrink=.9);cb.set_label('Per-source RMSE (MPa)',size=8);cb.solids.set_rasterized(False)
    save(fig,'Figure_4_heterogeneity')

    # Figure 6: all sources, all methods, source-level uncertainty not hidden by mean.
    cmat.to_csv(D/'figure_source_coverage.csv')
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8.6,7),height_ratios=[1.3,1],layout='constrained')
    v=ax.pcolormesh(np.arange(63),np.arange(10),cmat*100,cmap='viridis',vmin=0,vmax=100,shading='nearest');ax.invert_yaxis()
    ax.set_yticks(range(10),LABELS);ax.set_xticks(np.arange(0,63,10),np.arange(1,64,10))
    ax.set_xlabel('Source identifier (same order as Figure 4)');ax.set_title('(a) Coverage for each source, averaged across five seeds',loc='left')
    cb=fig.colorbar(v,ax=ax,shrink=.9);cb.set_label('Coverage (%)',size=8);cb.solids.set_rasterized(False)
    for key,label,color in [('split_cp_random','Random-row CP (XGB)',COLORS[0]),('xgb_hcp_k0','Source-rank CP (XGB)',COLORS[1]),('cqr_source_cal','Source-held CQR',COLORS[2]),('weighted_cp_approx','Estimated-weight CP',COLORS[3])]:
        ecdf(bx,cmat.loc[key].to_numpy()*100,color=color,label=label,lw=1.2)
    bx.axvline(95,color='#555555',ls='--',lw=.8);bx.set_xlim(0,101);bx.set_ylim(0,1.03)
    bx.set_xlabel('Within-source coverage (%)');bx.set_ylabel('Cumulative fraction of sources')
    bx.set_title('(b) Distribution of source-level coverage',loc='left');bx.legend(frameon=False,fontsize=7.5,loc='upper left')
    save(fig,'Figure_6_source_coverage')

    # Figure 7: finite methods as defined, and same-predictor paired differences.
    seedcov=pd.read_csv(R/'results/p3_coverage_by_seed.csv');seedcov=seedcov[seedcov.scheme=='loso']
    mean=seedcov.groupby('method')[['source_balanced_coverage','source_balanced_margin','infinite_lower_fraction']].mean()
    finite=[k for k in METHODS if np.isfinite(mean.loc[k,'source_balanced_margin'])]
    assert len(finite)==8
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.2,4.3),layout='constrained')
    abbrev={'split_cp_random':'Random XGB','xgb_pooled_source_cal':'Pooled XGB','xgb_hcp_k0':'Source-rank XGB',
       'pooled_cp_source_cal':'Pooled','pooled_cp_normalized':'Normalized pooled','cqr_source_cal':'CQR',
       'hcp_k0':'Normalized source-rank','gp_quantile':'GP'}
    label_positions={'split_cp_random':(10,83.4),'xgb_pooled_source_cal':(10.5,94.4),'xgb_hcp_k0':(21,96.3),
      'pooled_cp_source_cal':(18.2,92.4),'pooled_cp_normalized':(18.5,90.2),'cqr_source_cal':(17,97.2),
      'hcp_k0':(22,93.6),'gp_quantile':(18,87.6)}
    for k in finite:
        v=mean.loc[k];ax.scatter(v.source_balanced_margin,100*v.source_balanced_coverage,s=26,color='#0072B2')
        ax.annotate(abbrev[k],(v.source_balanced_margin,100*v.source_balanced_coverage),xytext=label_positions[k],fontsize=7,
          arrowprops={'arrowstyle':'-','color':'#999999','lw':.5})
    ax.axhline(95,color='#777777',ls='--',lw=.8);ax.set_xlim(8,29);ax.set_ylim(79,98)
    ax.set_xlabel('Mean one-sided margin (MPa)');ax.set_ylabel('Source-balanced coverage (%)')
    ax.set_title('(a) Coverage–margin trade-off for finite bounds',loc='left',fontsize=9)
    ax.text(.03,.03,'Two methods with infinite mean margins\nare reported in Figure 5.',transform=ax.transAxes,fontsize=7,color='#555555')
    dx=mmat.loc['xgb_hcp_k0']-mmat.loc['xgb_pooled_source_cal']
    dy=(cmat.loc['xgb_hcp_k0']-cmat.loc['xgb_pooled_source_cal'])*100
    paired=pd.DataFrame({'source':sources,'margin_difference_mpa':dx.to_numpy(),'coverage_difference_percentage_points':dy.to_numpy()})
    paired.to_csv(D/'figure_paired_xgb_calibration.csv',index=False)
    bx.scatter(dx,dy,s=21,color='#009E73',alpha=.75,edgecolor='white',lw=.35)
    bx.axhline(0,color='#999999',lw=.8);bx.axvline(0,color='#999999',lw=.8)
    bx.set_xlabel('Source-rank − pooled margin (MPa)');bx.set_ylabel('Source-rank − pooled coverage (pp)')
    bx.set_title('(b) Paired XGBoost calibration differences',loc='left',fontsize=9)
    bx.text(.03,.95,'63 sources; identical source-held predictors',transform=bx.transAxes,va='top',fontsize=7)
    save(fig,'Figure_7_tradeoff')

    # Supplement: complete existing synthetic outcomes, explicitly not observed concrete.
    sim=pd.read_csv(R/'results/reachable_selection_synthetic.csv')
    fig,axs=plt.subplots(2,2,figsize=(8.4,5.5),layout='constrained')
    for method,color,label in [('all_pool','#0072B2','Full pool'),('reachable','#D55E00','Reachable')]:
        a=sim[sim.method==method].sort_values('k')
        for ax,col,title in zip(axs.flat,['issuance','joint_failure','conditional_failure','mean_selected_synthetic_cost'],
            ['(a) Issuance (%)','(b) Joint failure (%)','(c) Conditional failure (%)','(d) Artificial cost given issuance']):
            ax.plot(a.k,a[col]*(1 if col.startswith('mean_') else 100),'o-',color=color,lw=1,ms=3,label=label)
            ax.set_title(title,loc='left');ax.set_xlabel('Trial budget k');ax.set_xticks([0,1,3,5,10])
    axs[0,0].legend(frameon=False,fontsize=8);fig.suptitle('Synthetic experiment: not observed concrete performance',fontsize=11)
    save(fig,'Figure_S1_synthetic')
    print(json.dumps({'observed_source_count':63,'all_methods':10,'finite_margin_methods':8,
      'paired_mean_margin_difference_mpa':float(dx.mean()),'paired_mean_coverage_difference_pp':float(dy.mean()),
      'added_main_figures':5,'added_supplement_figures':1},indent=2))

if __name__=='__main__':main()
