from pathlib import Path
import ast
R=Path(__file__).resolve().parents[1]
s=(R/'tools/render_revision_r2.py').read_text().replace("F=R/'figures/revision_r2'","F=R/'figures/revision_r3'").replace('R2_Fig','R3_Fig').replace('within-source residuals','represented-source residuals').replace('Within source','Represented source')
s=s.replace("arr((3.6,3.1),(4.2,3.1),'<->');ax.text(3.9,3.5,'equal n',ha='center',fontsize=8)","ax.text(3.9,4.15,'A and B sampled to equal record counts',ha='center',fontsize=9)")
s=s.replace("axs[0,0].legend(fontsize=8.5)","axs[0,0].set_ylim(0,105);axs[0,0].legend(fontsize=8,loc='upper left')")
s=s.replace("axs[0,1].legend(fontsize=8.5)","axs[0,1].legend(fontsize=8,loc='lower left')")
s=s.replace("('Mean-threshold OPS',colors[3])", "('Mean-threshold OPS',colors[3])")
# Remove threshold averaging from main source-count figure to avoid identical margin curves.
s=s.replace(",('Mean-threshold OPS',colors[3])",'')
s=s.replace("for m,col in zip(sel,colors):","for m,col,style in zip(sel,colors,['-','--','-.',':']):").replace("100*z.coverage,'o-',color=col,label=m","100*z.coverage,marker='o',ls=style,color=col,label=m").replace("z.own_margin,'o-',color=col,label=m","z.own_margin,marker='o',ls=style,color=col,label=m")
s=s.replace("for method,col in zip(sel,colors):","for method,col,style in zip(sel,colors,['-','--','-.',':']):").replace("color=col,lw=1.3,label=method","color=col,lw=1.6,ls=style,label=method")
s=s.replace("axs[1].legend(fontsize=8);save(fig,'R3_Fig7')","fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=5,fontsize=9);save(fig,'R3_Fig7')")
s=s.replace("'font.size':11","'font.size':12").replace('fontsize=8.5','fontsize=10').replace('fontsize=8)','fontsize=10)').replace("axs[0,1].legend(fontsize=8,loc='lower left')","axs[0,1].set_ylim(65,101);axs[0,1].legend(fontsize=10,loc='lower left')")
exec(compile(s,__file__,'exec'))
# Redraw only the matched panel from original numeric tables.
t=(R/'tools/render_extended_paper_figures.py').read_text()
block=t[t.index('    matched=pd.read_csv'):t.index('    # Figure 4:')]
import textwrap
block=textwrap.dedent(block).replace('Rows / ','Random records / ').replace('Mixtures / ','Mixture groups / ').replace("save(fig,'Figure_3_matched')","save(fig,'R3_Fig3')")
MODELS=['xgb','xgb_mono','lgbm','cat','gp','deep_ens'];NAMES=['XGBoost','Monotone XGBoost','LightGBM','CatBoost','Gaussian process','Neural ensemble']
exec(block)
print('R3 figures rendered')

for ext in ['png','pdf']:shutil.copyfile(F/('R3_Fig7.'+ext),F/('R3_Fig8.'+ext))
