"""Summaries of the R9 CPU refits (cpu_full reference and cylinder-only controlled comparison)."""
from pathlib import Path
import json
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; O = R / 'results/revision_r9'
import sys; sys.path.insert(0, str(R))
from src.conformal.lower_bounds import conformal_quantile
NB = 10000; MARGINS = [10, 12, 15]
ALPHAS = np.unique(np.round(np.concatenate([np.linspace(.002, .05, 49), np.linspace(.05, .5, 91)]), 5))


def qvec(r, alphas):
    s = np.sort(r); n = len(s); rank = np.ceil((n + 1) * (1 - alphas) - 1e-12).astype(int)
    out = np.full(len(alphas), np.inf); ok = rank <= n; out[ok] = s[rank[ok] - 1]; return out


def summarize(name, restrict_sources=None):
    rows = []; parts = []
    for p in sorted((O / name).glob('*/plan.json')):
        pl = json.loads(p.read_text()); d = pd.read_parquet(p.parent / 'xgb.parquet')
        if restrict_sources is not None and pl['source'] not in restrict_sources: continue
        T = d[d.role == 'T']; mu, yt = T.mu.to_numpy(), T.y.to_numpy(); m28 = (T.age_d == 28).to_numpy()
        parts.append(pl)
        for origin, role in [('represented', 'A'), ('excluded', 'B')]:
            C = d[d.role == role]; q = qvec((C.mu - C.y).to_numpy(), ALPHAS); L = mu[None, :] - q[:, None]
            row = dict(seed=pl['seed'], source=pl['source'], origin=origin, mse=np.mean((mu - yt) ** 2))
            cov = (yt[None, :] >= L).mean(1)
            i05 = int(np.argmin(np.abs(ALPHAS - .05))); row['coverage'] = cov[i05]; row['margin'] = q[i05]
            o = np.argsort(q)
            for m in MARGINS:
                row[f'cov_m{m}'] = np.interp(m, q[o], cov[o]) if q.min() <= m <= q[np.isfinite(q)].max() else np.nan
            if m28.any():
                a = L[i05, m28] >= 40; row['acc40'] = a.mean(); row['jf40'] = (a & (yt[m28] < 40)).mean()
            else: row['acc40'] = row['jf40'] = np.nan
            rows.append(row)
    z = pd.DataFrame(rows); src = z.groupby(['source', 'origin']).mean(numeric_only=True).unstack('origin')
    nS = len(src); rng = np.random.default_rng(20261207)
    W = np.stack([np.bincount(rng.integers(nS, size=nS), minlength=nS) for _ in range(NB)]) / nS
    def paired(col, scale=100):
        v = scale * (src[col].excluded - src[col].represented).to_numpy(); ok = np.isfinite(v)
        Wk = W[:, ok]; Wk = Wk / Wk.sum(1, keepdims=True)
        bt = Wk @ v[ok]; return dict(diff=float(v[ok].mean()), lo=float(np.quantile(bt, .025)), hi=float(np.quantile(bt, .975)), sources=int(ok.sum()))
    out = dict(sources=nS, partitions=len(parts), rmse=float(np.sqrt(src.mse.represented.mean())),
               represented=float(src.coverage.represented.mean()), excluded=float(src.coverage.excluded.mean()),
               coverage=paired('coverage'), margin=paired('margin', 1),
               margin_represented=float(src.margin.represented.mean()), margin_excluded=float(src.margin.excluded.mean()),
               common_margin={m: dict(represented=float(np.nanmean(src[f'cov_m{m}'].represented)), excluded=float(np.nanmean(src[f'cov_m{m}'].excluded))) for m in MARGINS})
    ok = src.acc40.represented.notna()
    acc = src.acc40[ok]; jf = src.jf40[ok]
    out['screen40'] = {o: dict(acceptance=float(acc[o].mean()), failure=float(jf[o].mean() / acc[o].mean())) for o in ['represented', 'excluded']}
    if parts and 'nfit' in parts[0]:
        pp = pd.DataFrame(parts); out['partition_ranges'] = {k: [int(pp[k].min()), int(np.median(pp[k])), int(pp[k].max())] for k in ['nfit', 'ncal', 'A_sources', 'B_sources']}
    return out


cyl = summarize('cylinder'); srcs = set(pd.Series([json.loads(p.read_text())['source'] for p in (O / 'cylinder').glob('*/plan.json')]))
res = dict(cylinder=cyl, cpu_full=summarize('cpu_full'), cpu_full_same_sources=summarize('cpu_full', srcs))
(O / 'cylinder_summary.json').write_text(json.dumps(res, indent=2, default=float)); print(json.dumps(res, indent=1, default=float))
