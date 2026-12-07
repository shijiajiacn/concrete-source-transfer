from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];D=R/'results/revision_r3';F=R/'figures/revision_r3'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
import shutil
a=pd.read_csv(D/'age_scale_summary.csv').query('target==40');cv=pd.read_csv(D/'crossfit_summary.csv').query('target==40');methods=['Pooled XGB','OPS XGB','Relative-score XGB','CQR'];labels=['Pooled','OPS','Proportional','CQR'];fig,axs=plt.subplots(1,3,figsize=(11.4,4.0),layout='constrained')
for off,age,color,hatch in [(-.17,'all ages','#0072B2',''),(.17,'28 days','#D55E00','//')]:
 z=a[a.calage==age].set_index('method').loc[methods];xx=np.arange(4)+off
 axs[0].errorbar(xx,100*z.coverage,yerr=[100*(z.coverage-z.cov_lo),100*(z.cov_hi-z.coverage)],fmt='o' if age=='all ages' else 's',color=color,capsize=3,label=age)
 axs[1].bar(xx,z.margin,width=.32,color=color,hatch=hatch,label=age)
for ax in axs[:2]:ax.set_xticks(range(4),labels,rotation=30,ha='right')
axs[0].set_ylim(80,100);axs[0].axhline(95,ls='--',color='gray');axs[0].set_ylabel('28-day coverage (%)');axs[0].set_title('(a) Calibration-age sensitivity',loc='left');fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,fontsize=10,title='Calibration records')
axs[1].set_ylabel('Mean margin (MPa)');axs[1].set_title('(b) Associated margin',loc='left')
ms=['Fixed split pooled','Fixed split OPS','Source-fold CV+ pooled','Source-fold CV+ OPS'];labs=['Split / pooled','Split / OPS','CV+ / pooled','CV+ / OPS']
for i,m in enumerate(ms):
 z=cv[cv.method==m].iloc[0];axs[2].errorbar(z.coverage*100,i,xerr=[[100*(z.coverage-z.cov_lo)],[100*(z.cov_hi-z.coverage)]],fmt=['o','s','o','s'][i],color=['#0072B2','#0072B2','#D55E00','#D55E00'][i],capsize=3)
axs[2].set_yticks(range(4),labs);axs[2].invert_yaxis();axs[2].axvline(95,ls='--',color='gray');axs[2].set_xlabel('28-day coverage (%)');axs[2].set_title('(c) Reusing fitting sources',loc='left')
for ext in ['png','pdf']:fig.savefig(F/('R3_Fig7.'+ext),bbox_inches='tight',dpi=330)
