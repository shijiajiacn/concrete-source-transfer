"""R10 tables from results/revision_r10/selected_level_summary.json."""
from pathlib import Path
import json
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; O = R / 'results/revision_r10'; T = O / 'tables'; T.mkdir(exist_ok=True)
S = json.loads((O / 'selected_level_summary.json').read_text(encoding='utf-8'))
z = pd.read_csv(O / 'selected_level_by_partition.csv')
def n(v, d=1): return f'{v:.{d}f}'.replace('-', '−')
def ci(v, l, h): return f'{n(100*v)} [{n(100*l)}, {n(100*h)}]'
def a3(v): return f'{v:.3f}'
def row(c, o):
    v = S[str(c)][o]
    return [str(c), o.capitalize(), f"{a3(v['alpha_median'])} [{a3(v['alpha_q25'])}, {a3(v['alpha_q75'])}]", n(100 * v['inner_failure']),
            ci(v['acceptance'], v['acc_lo'], v['acc_hi']), ci(v['failure'], v['fail_lo'], v['fail_hi']), ci(v['recall'], v['rec_lo'], v['rec_hi'])]
H = ['Target (MPa)', 'Calibration origin', 'Selected alpha, median [IQR]', 'Mean inner failure (%)', 'Test acceptance (%)', 'Test failure (%)', 'Recall (%)']
def md(rows): return '\n'.join(['| ' + ' | '.join(H) + ' |', '| ' + ' | '.join(['---'] * len(H)) + ' |'] + ['| ' + ' | '.join(r) + ' |' for r in rows])
(T / 'T6d.md').write_text('**(d) Controlled comparison with the nominal level tuned on calibration data to a 5% failure tolerance.**\n\n' + md([row(c, o) for c in [40, 50] for o in ['represented', 'excluded']]) + '\n', encoding='utf-8', newline='\n')
inf = z.assign(inf=~np.isfinite(z.margin)).groupby(['target', 'origin']).inf.mean()
fd = {c: S[str(c)]['failure_diff'] for c in [30, 40, 50]}
cap = ('**Table S{SELECT}. Nominal level tuned to a 5% failure tolerance using calibration data only.** Fixed XGBoost, all-age calibration pools of equal record count, 28-day screening. '
       'In each partition, every calibration source with 28-day records was screened with thresholds from the other sources of its pool; the selected level is the last of the 200 alpha values before the source-balanced inner failure first exceeds 5%. '
       'The full pool at that level then screened the test source. Mean inner failure averages the leave-one-source-out estimate at the selected level over partitions, then sources. '
       'Test outcomes are source balanced with 95% source-bootstrap intervals (10,000 resamples). '
       f"Excluded-minus-represented test failure: {n(100*fd[30]['diff'],2)} [{n(100*fd[30]['lo'],2)}, {n(100*fd[30]['hi'],2)}], {n(100*fd[40]['diff'],2)} [{n(100*fd[40]['lo'],2)}, {n(100*fd[40]['hi'],2)}] and {n(100*fd[50]['diff'],2)} [{n(100*fd[50]['lo'],2)}, {n(100*fd[50]['hi'],2)}] percentage points at 30, 40 and 50 MPa. "
       f"Selected levels too small for a finite threshold accept no candidate; this occurred in {n(100*inf[(40,'excluded')])}% and {n(100*inf[(50,'excluded')])}% of excluded-source partitions at 40 and 50 MPa.")
(T / 'S_SELECT.md').write_text(cap + '\n\n' + md([row(c, o) for c in [30, 40, 50] for o in ['represented', 'excluded']]) + '\n', encoding='utf-8', newline='\n')
print((T / 'T6d.md').read_text(encoding='utf-8')); print((T / 'S_SELECT.md').read_text(encoding='utf-8'))
