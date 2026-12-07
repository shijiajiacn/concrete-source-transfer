"""Generate input-only data overview and paper tables from audited data."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
df=pd.read_parquet(ROOT/'data/processed/primary_features.parquet')
all_df=pd.read_parquet(ROOT/'data/processed/all_records_audited.parquet')
sources=pd.read_csv(ROOT/'results/p2_source_sizes.csv')
summary=json.loads((ROOT/'results/p2_audit_summary.json').read_text())
features=['cement','slag','fly_ash','silica_fume','water','sp','coarse_agg','fine_agg',
          'age_d','binder','w_b','scm_frac','agg_binder','paste_vol']
units={x:'kg/m3' for x in features[:8]}
units.update(age_d='d',binder='kg/m3',w_b='ratio',scm_frac='fraction',agg_binder='ratio',paste_vol='nominal m3/m3')
stats=[]
for feature in features:
    x=df[feature].dropna()
    stats.append(dict(feature=feature,unit=units[feature],n=len(x),minimum=x.min(),q25=x.quantile(.25),
                      median=x.median(),q75=x.quantile(.75),maximum=x.max(),mean=x.mean(),std=x.std()))
stats=pd.DataFrame(stats);stats.to_csv(ROOT/'results/p2_feature_summary.csv',index=False)
rows=[]
for name,g in all_df[~all_df.synthetic].groupby('dataset_id'):
    rows.append(dict(dataset=name,observed_rows=len(g),eligible_before_duplicate_mean=int(g.primary_eligible.sum()),
                     primary_rows_after_mean=int(df.dataset_id.eq(name).sum()),original_sources=g.source_id.nunique(),
                     synthetic_rows=int(((all_df.dataset_id==name)&all_df.synthetic).sum())))
pd.DataFrame(rows).to_csv(ROOT/'results/p2_dataset_summary.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.8,'lines.linewidth':.8,
                     'xtick.major.width':.8,'ytick.major.width':.8,'pdf.fonttype':42,'ps.fonttype':42})
fig,axs=plt.subplots(2,2,figsize=(7.2,5.5))
colors=['#0072B2','#E69F00','#009E73']
sizes=sources.unique_mixes.sort_values(ascending=False).to_numpy()
axs[0,0].bar(np.arange(1,len(sizes)+1),sizes,width=.9,color=colors[0],linewidth=0)
axs[0,0].set(xlabel='Source block rank',ylabel='Distinct mixes',yscale='log')
datasets=sorted(df.dataset_id.unique())
for ax,feature,label in [(axs[0,1],'cement','Cement (kg/m³)'),(axs[1,0],'w_b','Water / binder'),(axs[1,1],'scm_frac','SCM / binder')]:
    groups=[df.loc[df.dataset_id.eq(k),feature].dropna().to_numpy() for k in datasets]
    bp=ax.boxplot(groups,tick_labels=datasets,patch_artist=True,widths=.5,showfliers=False,
                  medianprops={'color':'black','linewidth':.8},boxprops={'linewidth':.8},
                  whiskerprops={'linewidth':.8},capprops={'linewidth':.8})
    for patch,color in zip(bp['boxes'],colors):patch.set_facecolor(color);patch.set_alpha(.7)
    ax.set(xlabel='Dataset',ylabel=label)
for ax,letter in zip(axs.flat,['a','b','c','d']):
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    ax.grid(False);ax.tick_params(top=False,right=False)
    ax.text(-.16,1.05,f'({letter})',transform=ax.transAxes,fontweight='bold')
fig.tight_layout(pad=1.5,w_pad=2,h_pad=1.7)
fig.savefig(ROOT/'figures/Fig2_data_overview.pdf',bbox_inches='tight')
fig.savefig(ROOT/'figures/Fig2_data_overview.png',dpi=600,bbox_inches='tight')
plt.close(fig)
# Tables are generated from the result CSVs; no strength-label summary is plotted.
pd.DataFrame(rows).to_latex(ROOT/'paper/table_1_data.tex',index=False,escape=True)
stats.to_latex(ROOT/'paper/table_2_features.tex',index=False,float_format='%.4g',escape=True)
print(ROOT/'figures/Fig2_data_overview.pdf')
