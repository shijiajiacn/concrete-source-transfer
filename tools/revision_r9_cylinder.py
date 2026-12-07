"""R9 geometry-restricted controlled comparison (new CPU refits).

Design, specified before outcomes:
- 'cpu_full': CPU replica of the R2 controlled XGBoost fit on the stored R2 memberships (reference for CPU/GPU differences).
- 'cylinder': every role (fit, represented calibration, excluded calibration, test) is restricted to records with
  published cylinder-equivalent strength. Represented/excluded pools are re-equalized to their smaller record count
  with the R2 seed rule. Partitions whose test source has no such records, or whose pools have <19 records, are skipped.
Fixed R2 XGBoost configuration, CPU 'hist'. Outputs: results/revision_r9/cylinder/, results/revision_r9/cpu_full/.
"""
from pathlib import Path
import json, sys, hashlib
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from tools.revision_r9_cpu import fit_predict, XP
O = R / 'results/revision_r9'
x = pd.read_parquet(R / 'data/processed/primary_features.parquet').set_index('record_id', drop=False)
y = pd.read_parquet(R / 'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa
cyl = set(x.index[x.specimen.eq('cylinder_equivalent_published')])
(O / 'cylinder_protocol.json').write_text(json.dumps(dict(xgb=XP, device='cpu', tree_method='hist', restriction='specimen == cylinder_equivalent_published in fit, both calibration pools and test',
    memberships='R2 controlled plan.json groups', equalize='min(|A|,|B|) without replacement, rng seed+salt+4000', min_pool=19), indent=2))
files = sorted((R / 'results/revision_r2/controlled').glob('*/plan.json'))
for k, p in enumerate(files):
    pl = json.loads(p.read_text()); seed, source = pl['seed'], pl['source']
    salt = int(hashlib.sha256(source.encode()).hexdigest()[:8], 16)
    F = x.loc[pl['fit_ids']]; A = x.loc[pl['groups']['A']]; B = x.loc[pl['groups']['B']]; T = x.loc[pl['groups']['T']]
    for name, (Fx, Ax, Bx, Tx) in {'cpu_full': (F, A, B, T),
                                   'cylinder': tuple(v[v.index.isin(cyl)] for v in (F, A, B, T))}.items():
        dest = O / name / p.parent.name / 'xgb.parquet'
        if dest.exists(): continue
        if name == 'cylinder':
            if len(Tx) == 0 or min(len(Ax), len(Bx)) < 19: continue
            rg = np.random.default_rng(seed + salt + 4000); n = min(len(Ax), len(Bx))
            Ax = Ax.iloc[rg.choice(len(Ax), n, replace=False)]; Bx = Bx.iloc[rg.choice(len(Bx), n, replace=False)]
        groups = {'A': Ax, 'B': Bx, 'T': Tx}
        pred = fit_predict(Fx, y.loc[Fx.index].to_numpy(), list(groups.values()), seed)
        out = []
        for (role, C), mu in zip(groups.items(), pred):
            q = C[['record_id', 'source_block', 'mix_id', 'age_d']].copy(); q['y'] = y.loc[C.index].to_numpy(); q['mu'] = mu; q['role'] = role; out.append(q)
        dest.parent.mkdir(parents=True, exist_ok=True); pd.concat(out).to_parquet(dest, index=False)
        (dest.parent / 'plan.json').write_text(json.dumps(dict(seed=seed, source=source, nfit=len(Fx), ncal=len(Ax),
            A_sources=int(Ax.source_block.nunique()), B_sources=int(Bx.source_block.nunique()))))
    print(k + 1, len(files), source, flush=True)
print('COMPLETED', flush=True)
