from pathlib import Path
import shutil
import textwrap
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
R=Path(__file__).resolve().parents[1];D=R/'results/revision_r7';F=R/'figures/revision_r7';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 # At full article width, tick/legend text is at least 8 pt.
 from matplotlib.text import Text
 scale=fig.get_figwidth()/6.77
 for item in fig.findobj(match=Text):
  if item.get_text():item.set_fontsize(max(item.get_fontsize(),8.0*scale))
 for ax in fig.axes:
  for item in [ax.xaxis.label,ax.yaxis.label]:item.set_fontsize(max(item.get_fontsize(),8.6*scale))
  for key in ['left','bottom']:
   if key in ax.spines:ax.spines[key].set_linewidth(.7)
  ax.tick_params(width=.7,length=3)
  for title in [ax.title,ax._left_title]:
   if title.get_text():title.set_fontsize(8.6*scale)
 for ext in ['pdf','png']:fig.savefig(F/(name+'.'+ext),bbox_inches='tight',pad_inches=.06,dpi=330)
 plt.close(fig)
for n in [2,3,4,6,8]:
 for ext in ['pdf','png']:shutil.copyfile(R/'figures/revision_r4'/f'R4_Fig{n}.{ext}',F/f'R7_Fig{n}.{ext}')
sizes=pd.read_csv(R/'results/p2_source_sizes.csv');x=pd.read_parquet(R/'data/processed/primary_features.parquet')
plt.rcParams['font.size']=13
fig,axs=plt.subplots(1,3,figsize=(10.2,3.8),layout='constrained',gridspec_kw={'width_ratios':[1,1.2,1]});a=sizes.sort_values('rows',ascending=False)
axs[0].bar(np.arange(1,len(a)+1),a.rows,color=np.where(a.evaluation_eligible,'#0072B2','#bdbdbd'),width=1)
axs[0].set(yscale='log',xlabel='Source rank',ylabel='Records per source',title='(a) Source composition')
axs[0].text(.97,.95,'136 sources',transform=axs[0].transAxes,ha='right',va='top',fontsize=11)
axs[0].text(.97,.85,'63 eligible',transform=axs[0].transAxes,ha='right',va='top',fontsize=11,color='#0072B2')
v=axs[1].scatter(x.w_b,x.binder,c=x.scm_frac,cmap='viridis',vmin=0,vmax=1,s=8,alpha=.65,linewidths=0)
axs[1].set(xlabel='Water-to-binder ratio',ylabel='Binder content (kg/m³)',title='(b) Mixture composition')
cb=fig.colorbar(v,ax=axs[1],orientation='horizontal',pad=.10,shrink=.85,aspect=22);cb.set_label('SCM mass fraction',fontsize=12);cb.solids.set_rasterized(False)
axs[2].hist(x.age_d,bins=np.geomspace(1,366,19),color='#009E73',edgecolor='white',lw=.3)
axs[2].set(xscale='log',xlabel='Age (days)',ylabel='Records',title='(c) Test ages');axs[2].set_xticks([1,7,28,90,365],[1,7,28,90,365]);axs[2].axvline(28,color='gray',ls='--')
save(fig,'R7_Fig1')
plt.rcParams['font.size']=11
# Matched inference is harmonized to 10,000 source resamples.
t=(R/'tools/render_extended_paper_figures.py').read_text();block=textwrap.dedent(t[t.index('    matched=pd.read_csv'):t.index('    # Figure 4:')])
block=block.replace("R/'results/e1_review_matched_inference_trees.csv'","D/'matched_inference_10000.csv'").replace('Rows / ','Random records / ').replace('Mixtures / ','Mixture groups / ').replace('Random rows','Random records').replace("save(fig,'Figure_3_matched')","save(fig,'R7_Fig3')")
block=block.replace("ax.set_title(('(a)' if scheme=='random_rows' else '(b)')+' CatBoost, matched observations',loc='left')","ax.set_title('(a) Record-level validation' if scheme=='random_rows' else '(b) Mixture-level validation',loc='left',fontsize=10)")
block=block.replace('(c) Mean difference and source-bootstrap 95% interval','(c) Paired MSE increase and 95% interval').replace('Random records / ','Records: ').replace('Mixture groups / ','Mixtures: ')
MODELS=['xgb','xgb_mono','lgbm','cat','gp','deep_ens'];NAMES=['XGBoost','Monotone XGBoost','LightGBM','CatBoost','Gaussian process','Neural ensemble'];exec(block)
# Preserve the fixed-depth numerical data and improve the axis title.
import json
colors=['#0072B2','#D55E00','#009E73','#CC79A7']
t=(R/'tools/render_revision_r4.py').read_text();block=t[t.index("z=pd.read_csv(R/'results/revision_r2/controlled_curves_by_source.csv')"):t.index('# Source-count plot')]
block=block.replace("D/'depth_summary.csv'","R/'results/revision_r4/depth_summary.csv'").replace('Excluded − represented coverage (pp)','Coverage gap (pp)').replace('R4_Fig5','R7_Fig5');exec(block)
# Deterministic age contrasts, plus directly paired CV+ effects.
a=pd.read_csv(R/'results/revision_r3/age_scale_summary.csv').query('target==40');v=pd.read_csv(R/'results/revision_r3/crossfit_paired.csv').query('metric=="coverage"')
methods=['Pooled XGB','Relative-score XGB','CQR'];labels=['Pooled','Proportional','CQR']
fig,axs=plt.subplots(1,3,figsize=(11.1,3.8),layout='constrained')
for off,age,color,hatch in [(-.17,'all ages','#0072B2',''),(.17,'28 days','#D55E00','//')]:
 z=a[a.calage==age].set_index('method').loc[methods];xx=np.arange(3)+off
 axs[0].errorbar(xx,100*z.coverage,yerr=[100*(z.coverage-z.cov_lo),100*(z.cov_hi-z.coverage)],fmt='o' if age=='all ages' else 's',color=color,capsize=3,label=age)
 axs[1].bar(xx,z.margin,width=.32,color=color,hatch=hatch)
for ax in axs[:2]:ax.set_xticks(range(3),labels,rotation=25,ha='right')
axs[0].set(ylim=(80,100),ylabel='28-day coverage (%)',title='(a) Calibration age');axs[0].axhline(95,ls='--',color='gray')
axs[1].set(ylabel='Mean margin (MPa)',title='(b) Margin cost')
for i,agg in enumerate(['pooled','OPS']):
 z=v[v.aggregation==agg].iloc[0];axs[2].errorbar(z.difference,i,xerr=[[z.difference-z.lo],[z.hi-z.difference]],fmt='o' if i==0 else 's',color='#7B3294',capsize=4)
axs[2].set_yticks([0,1],['Pooled','OPS']);axs[2].set(ylim=(-.6,1.6),xlabel='CV+ − split coverage (pp)',title='(c) Cross-fitting');axs[2].invert_yaxis();axs[2].axvline(0,ls='--',color='gray')
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,title='Calibration records: panels (a,b)');save(fig,'R7_Fig7')
# Supplementary complete benchmark with harmonized 10,000-resample intervals.
c=pd.read_csv(D/'primary_coverage_10000.csv').set_index('method');s=pd.read_csv(R/'results/p3_coverage_by_seed.csv').query('scheme=="loso"').groupby('method').infinite_lower_fraction.mean()
names={'split_cp_random':'Random CP-XGB','xgb_pooled_source_cal':'Pooled CP-XGB','xgb_hcp_k0':'OPS CP-XGB','pooled_cp_source_cal':'Pooled / selected','pooled_cp_normalized':'Normalized pooled','cqr_source_cal':'CQR','hcp_k0':'Normalized OPS','gp_quantile':'GP quantile','mondrian_source_cal':'Mondrian','weighted_cp_approx':'Estimated-weight'}
fig,axs=plt.subplots(1,2,figsize=(10,5.1),layout='constrained')
for i,(key,label) in enumerate(names.items()):
 z=c.loc[key];axs[0].errorbar(100*z.coverage,i,xerr=[[100*(z.coverage-z.lo)],[100*(z.hi-z.coverage)]],fmt='o',color='#0072B2',capsize=3);axs[1].barh(i,100*s.loc[key],color='#D55E00')
axs[0].set_yticks(range(10),list(names.values()));axs[1].set_yticks(range(10),['']*10)
for ax in axs:ax.invert_yaxis()
axs[0].axvline(95,ls='--',color='gray');axs[0].set_xlabel('Coverage (%)');axs[1].set_xlabel('Negative-infinite bounds (% of records)');save(fig,'R7_FigS_benchmark')
# Data-based graphical abstract; excludes uncertified mechanistic illustrations.
fig=plt.figure(figsize=(12,4.4),layout='constrained');gs=fig.add_gridspec(1,3,width_ratios=[1.15,1,1.2]);ax=fig.add_subplot(gs[0]);ax.axis('off')
ax.text(.02,.96,'Calibrate for the new source',fontsize=15,fontweight='bold',va='top')
for yy,txt,col in [(.61,'Represented sources\nAlso supply fitting data','#0072B2'),(.31,'Excluded sources\nAbsent from fitting','#D55E00')]:
 ax.add_patch(FancyBboxPatch((.02,yy),.94,.20,boxstyle='round,pad=.015',facecolor=col,alpha=.13,edgecolor='none'));ax.text(.49,yy+.10,txt,ha='center',va='center',fontsize=11)
ax.text(.02,.05,'Same fitted predictor, test records\nand calibration record count',fontsize=10)
ax=fig.add_subplot(gs[1]);ax.bar([0,1],[80.6,94.4],color=['#0072B2','#D55E00'],width=.6);ax.axhline(95,color='gray',ls='--');ax.set(ylim=(0,110),ylabel='Source-held coverage (%)',title='Nominal 95% lower bound');ax.set_xticks([0,1],['Represented','Excluded'])
for xx,val in enumerate([80.6,94.4]):ax.text(xx,val+2,f'{val:.1f}%',ha='center',fontsize=12)
ax.text(.5,28,'+8.17 MPa\nmean margin',ha='center',fontsize=12)
ax=fig.add_subplot(gs[2]);xx=np.array([0,1]);ax.bar(xx-.18,[42.6,7.5],width=.34,color='#0072B2',label='Represented');ax.bar(xx+.18,[22.1,3.1],width=.34,color='#D55E00',label='Excluded');ax.set_xticks(xx,['Acceptance','Accepted failure']);ax.set(ylim=(0,55),ylabel='Source-balanced rate (%)',title='40 MPa target at 28 days')
for pos,vals in [(xx-.18,[42.6,7.5]),(xx+.18,[22.1,3.1])]:
 for a,b in zip(pos,vals):ax.text(a,b+1,f'{b:.1f}',ha='center',fontsize=11)
ax.legend(frameon=False,loc='upper right',fontsize=10)
fig.text(.5,-.06,'Trial planning:  Source-held evaluation  →  Coverage + MPa margin  →  Target-specific screening  →  Local trial validation',ha='center',fontsize=11,color='#333333')
save(fig,'R7_Graphical_Abstract')
print('COMPLETED')

# Rebuild the remaining plates from the same frozen numerical constructions.
source=(R/'tools/render_revision_r4.py').read_text()
colors=['#0072B2','#D55E00','#009E73','#CC79A7']
block=source[source.index('# Protocol uses'):source.index('# Matched panel:')]
block=block.replace('R4_Fig2','R7_Fig2').replace('Reserve mixtures within eligible fit sources',r'Reserve mixtures within\nfitting sources')
exec(block)
block=source[source.index('# Reuse numerical construction'):source.index('# Core controlled comparison')]
block=block.replace('R4_Fig4','R7_Fig4')
# Changes below affect labels only; numerical source construction stays frozen.
block=block.replace("D=R/'results/revision_r2';exec(block);D=R/'results/revision_r4'", "D=R/'results/revision_r2';block=block.replace('Source-mean component / MSE (%)','Source-mean share of MSE (%)').replace('Common XGBoost prediction bin (MPa)','XGBoost prediction bin (MPa)').replace('Margin from own point predictor (MPa)','Mean margin (MPa)').replace('(d) Source coverage distribution','(d) Coverage across sources');exec(block);D=R/'results/revision_r4'")
exec(block)
block=source[source.index('# Source-count plot'):source.index('# Sensitivity figure')].replace('R4_Fig6','R7_Fig6')
D=R/'results/revision_r4';exec(block)
block=source[source.index('# Main screening'):].replace('R4_Fig8','R7_Fig8')
exec(block)
