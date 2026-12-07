"""Exercise the unattended report stage in an isolated SYNTHETIC fixture."""
from pathlib import Path
import json,sys,tempfile
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'tools'))
import render_gate3 as report


def main():
    with tempfile.TemporaryDirectory(prefix='synthetic-p3-report-') as temp:
        root=Path(temp)
        for d in ['results','paper','figures','reports','output']: (root/d).mkdir()
        models=['xgb','xgb_mono','lgbm','cat','gp','deep_ens'];seeds=list(range(5))
        manifest={'config':{'models':models},'model_jobs':1950}
        (root/'results/p3_manifest.json').write_text(json.dumps(manifest))
        (root/'results/p3_summary.json').write_text(json.dumps({'status':'completed','H1':{'coverage':.94,'bootstrap_95':[.90,.97],
            'independent_sources':63,'assessment':'not_established_below_nominal','wilcoxon_one_sided_p':.1}}))
        points=[dict(model=m,scheme=s,seed=k,source_balanced_rmse=6.+k*.1)
                for m in models+['inner_cv_selected'] for s in ['random_rows','mix_grouped','loso'] for k in seeds]
        pd.DataFrame(points).to_csv(root/'results/p3_predictive_by_seed.csv',index=False)
        coverage=[dict(scheme='loso',method=m,seed=k,source_balanced_coverage=.94+k*.001,infinite_lower_fraction=0.,source_balanced_margin=5.)
                  for m in report.LABELS for k in seeds]
        pd.DataFrame(coverage).to_csv(root/'results/p3_coverage_by_seed.csv',index=False)
        sources=[dict(scheme='loso',method=m,seed=k,source=f's{i}',coverage=.8+(i%10)*.02)
                 for m in report.LABELS for k in seeds for i in range(63)]
        pd.DataFrame(sources).to_csv(root/'results/p3_coverage_by_source.csv',index=False)
        pd.DataFrame({'method':list(report.LABELS)}).to_csv(root/'results/p3_coverage_inference.csv',index=False)
        (root/'results/research_state.json').write_text('{}')
        (root/'paper/auto_numbers.tex').write_text('% SYNTHETIC fixture, not research results\n')
        report.R=root;report.OUT=root/'output';report.main()
        assert (root/'reports/gate_3.md').exists()
        assert (root/'figures/Fig3_prediction_coverage.pdf').stat().st_size>1000
        assert '\\newcommand{\\PThreeRandomCoverage}{0.9400}' in (root/'paper/auto_numbers.tex').read_text()
        assert (root/'results/research_state.json').read_text().find('completed')>0
        assert len(list((root/'output').iterdir()))==5
    out={'status':'passed','purpose':'isolated synthetic report integration; no real results generated',
         'checks':['figure PDF/PNG generation','five-seed table','number macros','export paths','completion state']}
    (R/'results/p3_report_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(out)


if __name__=='__main__':main()
