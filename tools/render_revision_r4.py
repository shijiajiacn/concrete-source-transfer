from pathlib import Path
import numpy as np,pandas as pd,json,shutil,textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
R=Path(__file__).resolve().parents[1];D=R/'results/revision_r4';F=R/'figures/revision_r4';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
colors=['#0072B2','#D55E00','#009E73','#CC79A7'];
def save(fig,name):
 for ext in ['pdf','png']:fig.savefig(F/(name+'.'+ext),bbox_inches='tight',dpi=330)
 plt.close(fig)
for n in [1]:
 for ext in ['pdf','png']:shutil.copyfile(R/'figures/revision_r3'/f'R3_Fig{n}.{ext}',F/f'R4_Fig{n}.{ext}')
# Protocol uses one set notation throughout; no A/B aliases.
fig,ax=plt.subplots(figsize=(10,4.1));ax.set_xlim(0,12);ax.set_ylim(0,5.6);ax.axis('off')
def box(x,y,w,h,t,c):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.06',facecolor=c,edgecolor='none',alpha=.14));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=10)
def arr(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,color='#555'))
box(.2,4.5,11.6,.8,'Held-out test source; its linked mixtures excluded from all other roles',colors[3]);box(.2,2.2,3.6,1.4,'Represented calibration\n'+r'$\mathcal{C}_{\mathrm{rep}}$'+'\nReserve mixtures within eligible fit sources',colors[0]);box(4.2,2.2,3.6,1.4,'Excluded calibration\n'+r'$\mathcal{C}_{\mathrm{exc}}$'+'\nReserve 19 eligible sources',colors[1]);box(8.3,2.2,3.5,1.4,'Common fitting data\nNo calibration or test mixtures\nFixed predictor',colors[2]);ax.text(4,3.95,'Equal calibration record counts; same eligibility rule',ha='center',fontsize=10);box(.2,.25,11.6,1.05,'Compare the two residual distributions using the same predictor and test records\nCoverage and MPa margin → acceptance and failure of 28-day mixtures',colors[2]);arr((2,2.1),(2,1.4));arr((6,2.1),(6,1.4));arr((10,2.1),(10,1.4));save(fig,'R4_Fig2')
# Matched panel: short distinct titles fit inside their own axes.
t=(R/'tools/render_extended_paper_figures.py').read_text();block=textwrap.dedent(t[t.index('    matched=pd.read_csv'):t.index('    # Figure 4:')]);block=block.replace('Rows / ','Random records / ').replace('Mixtures / ','Mixture groups / ').replace("save(fig,'Figure_3_matched')","save(fig,'R4_Fig3')");block=block.replace("ax.set_title(('(a)' if scheme=='random_rows' else '(b)')+' CatBoost, matched observations',loc='left')","ax.set_title('(a) Random records vs source-held' if scheme=='random_rows' else '(b) Mixture groups vs source-held',loc='left',fontsize=10)")
block=block.replace('Random rows','Random records')
MODELS=['xgb','xgb_mono','lgbm','cat','gp','deep_ens'];NAMES=['XGBoost','Monotone XGBoost','LightGBM','CatBoost','Gaussian process','Neural ensemble'];exec(block)
# Reuse numerical construction of the four-panel diagnostic, with improved labels/legends.
s=(R/'tools/render_revision_r2.py').read_text();block=s[s.index('fig,axs=plt.subplots(2,2'):s.index('# Main controlled result')];block=block.replace('R2_Fig4','R4_Fig4').replace('Within-source coverage','Source-level coverage').replace('axs[0,0].legend(fontsize=8.5)',"axs[0,0].set_ylim(0,105);axs[0,0].legend(fontsize=8.5,loc='upper left')").replace('axs[0,1].legend(fontsize=8.5)',"axs[0,1].set_ylim(65,101);axs[0,1].legend(fontsize=8.5,loc='lower left')")
D=R/'results/revision_r2';exec(block);D=R/'results/revision_r4'
# Core controlled comparison, now including the fixed-depth sensitivity.
z=pd.read_csv(R/'results/revision_r2/controlled_curves_by_source.csv').query('experiment=="controlled" and model=="xgb" and alpha==.05').groupby(['source','origin']).coverage.mean().unstack().sort_values('within');S=json.loads((R/'results/revision_r2/summary.json').read_text());curve=pd.read_csv(R/'results/revision_r2/controlled_curves.csv');depth=pd.read_csv(D/'depth_summary.csv')
fig,axs=plt.subplots(2,2,figsize=(10.4,6.2),layout='constrained');pos=np.arange(len(z));axs[0,0].vlines(pos,100*z.within,100*z.excluded,color='#bbb',lw=.7)
for key,c,m,label in [('within',colors[0],'o','Represented'),('excluded',colors[1],'^','Excluded')]:axs[0,0].scatter(pos,100*z[key],s=13,color=c,marker=m,label=label)
axs[0,0].set(xlabel='Ordered test sources',ylabel='Coverage (%)',title='(a) Paired source coverage');axs[0,0].legend(fontsize=9,loc='lower right')
for j,k in enumerate(['xgb','cat','ridge_all','ridge_age_wb']):
 v=S['controlled_'+k]['coverage'];axs[0,1].errorbar(v['mean'],j,xerr=[[v['mean']-v['lo']],[v['hi']-v['mean']]],fmt='o',color=colors[j],capsize=3)
axs[0,1].set_yticks(range(4),['XGBoost','CatBoost','Ridge: all','Ridge: age + w/b']);axs[0,1].axvline(0,c='gray',ls='--');axs[0,1].set(xlabel='Coverage difference (pp)',title='(b) Predictor dependence')
for key,c,style,label in [('within',colors[0],'-','Represented'),('excluded',colors[1],'--','Excluded')]:
 v=curve.query('experiment=="controlled" and model=="xgb"');v=v[v.origin==key];axs[1,0].plot(v.margin,100*v.coverage,color=c,ls=style,label=label);q=v[np.isclose(v.alpha,.05)];axs[1,0].scatter(q.margin,100*q.coverage,color=c,s=28)
axs[1,0].axhline(95,c='gray',ls=':');axs[1,0].set(xlabel='Mean margin (MPa)',ylabel='Coverage (%)',title='(c) Nominal-level mapping');axs[1,0].legend(fontsize=9,loc='lower right')
axs[1,1].errorbar(depth.depth,depth.coverage_difference,yerr=[depth.coverage_difference-depth.coverage_lo,depth.coverage_hi-depth.coverage_difference],fmt='o-',color='#6B4C9A',capsize=4);axs[1,1].set_xticks([2,4,6]);axs[1,1].set(xlabel='XGBoost maximum depth',ylabel='Excluded − represented coverage (pp)',title='(d) Fixed-depth sensitivity');save(fig,'R4_Fig5')
# Source-count plot uses coupled score draws, with legend below all panels.
fig,axs=plt.subplots(1,3,figsize=(10.5,3.4),layout='constrained');rp=pd.read_csv(R/'results/revision_r2/ops_paired_redraws.csv').groupby('repeat').difference.mean()*100;axs[0].hist(rp,bins=16,color=colors[2]);axs[0].axvline(0,c='gray',ls='--');axs[0].set(xlabel='OPS − pooled coverage (pp)',ylabel='Redraws',title='(a) Primary OPS redraws');old=pd.read_csv(R/'results/revision_r2/source_count_summary.csv');new=pd.read_csv(D/'coupled_source_summary.csv')
for method,c,sty in [('Pooled',colors[1],'--'),('CDF pooling',colors[0],':'),('OPS',colors[2],'-')]:
 v=new if method=='OPS' else old[old.method==method];axs[1].plot(v.S,v.margin,marker='o',ls=sty,c=c,label=method);axs[2].plot(v.S,100*v.coverage,marker='o',ls=sty,c=c,label=method)
for ax in axs[1:]:ax.set_xticks([19,29,39],['19 / 19','29 / 29','39 / 38']);ax.set_xlabel('Sources / OPS rank')
axs[1].set(ylabel='Mean margin (MPa)',title='(b) Coupled score draws');axs[2].set(ylabel='Coverage (%)',title='(c) Associated coverage');axs[2].axhline(95,c='gray',ls='--');fig.legend(*axs[1].get_legend_handles_labels(),loc='outside lower center',ncol=3,fontsize=10);save(fig,'R4_Fig6')
# Sensitivity figure uses separate colors in the cross-fitting panel.
t=(R/'tools/render_revision_r3_sensitivity.py').read_text();t=t[t.index('a=pd.read_csv'):];t=t.replace("D/'age_scale_summary.csv'","R/'results/revision_r3/age_scale_summary.csv'").replace("D/'crossfit_summary.csv'","R/'results/revision_r3/crossfit_summary.csv'").replace("['#0072B2','#0072B2','#D55E00','#D55E00']","['#595959','#595959','#7B3294','#7B3294']").replace('R3_Fig7','R4_Fig7');exec(t);plt.close('all')
# Main screening uses only 40 and 50 MPa; complete curves remain in the supplement.
r=pd.read_csv(R/'results/revision_r2/risk_curves.csv');pts=pd.read_csv(R/'results/revision_r2/screening28_summary.csv');fig,axs=plt.subplots(1,2,figsize=(9.1,3.7),layout='constrained');sel=['Random CP-XGB','Pooled CP-XGB','OPS CP-XGB','CQR']
for ax,c in zip(axs,[40,50]):
 for method,col,style in zip(sel,colors,['-','--','-.',':']):
  v=r[(r.method==method)&(r.target==c)&r.acceptance.gt(0)].sort_values('acceptance');ax.plot(100*v.acceptance,100*v.conditional_failure,c=col,ls=style,label=method);p=pts[(pts.method==method)&(pts.target==c)].iloc[0];ax.scatter(100*p.acceptance,100*p.conditional_failure,c=col,s=30)
 p=pts[(pts.method=='Point XGB')&(pts.target==c)].iloc[0];ax.scatter(100*p.acceptance,100*p.conditional_failure,c='black',marker='*',s=70,label='Point XGB');ax.axhline(5,c='gray',ls='--');ax.set(xlabel='Acceptance (%)',title=f'{c} MPa target',xlim=(0,100),ylim=(0,30))
axs[0].set_ylabel('Conditional failure (%)');fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,fontsize=9);save(fig,'R4_Fig8');print('COMPLETED')
