"""R10: operating-level selection from calibration data only (frozen R2 controlled predictions, no refitting).

Specified before inspecting outcomes. For each controlled partition and each calibration pool
(represented A or excluded B, equal record counts, all ages):
  1. Inner leave-one-source-out within the pool: thresholds q(alpha) from the remaining pool sources
     screen the held-out pool source's 28-day records at target c. Source-balanced inner acceptance
     and joint failure give an inner failure curve over the 200-level alpha grid used in R9.
  2. Selected level alpha*: scanning alpha upward from 0.002, the last level before the inner failure
     among accepted candidates first exceeds the 5% tolerance (levels with no inner acceptance count as
     satisfying it).
  3. The full pool at alpha* screens the test source's 28-day records; test outcomes are never used
     for selection.
Aggregation as in the manuscript: seed average within test source, then equal source weights;
failure = E[joint failure]/E[acceptance]; recall = E[accepted and qualifying]/E[qualifying];
10,000 source-bootstrap resamples (seed 20261207).
Outputs: results/revision_r10/.
"""
from pathlib import Path
import json
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]
O = R / 'results/revision_r10'; O.mkdir(exist_ok=True)
ALPHAS = np.unique(np.round(np.concatenate([np.linspace(.002, .05, 49), np.linspace(.05, .80, 151)]), 5))
TARGETS = [30, 40, 50]; TOL = 0.05; NB = 10000
files = sorted((R / 'results/revision_r2/controlled').glob('*/plan.json')); assert len(files) == 315


def qvec(r, alphas):
    s = np.sort(r); n = len(s)
    rank = np.ceil((n + 1) * (1 - alphas) - 1e-12).astype(int)
    out = np.full(len(alphas), np.inf); ok = rank <= n
    out[ok] = s[rank[ok] - 1]; return out


def select(acc, jf):
    """Last alpha before inner failure first exceeds TOL (no acceptance counts as satisfying)."""
    with np.errstate(invalid='ignore', divide='ignore'):
        f = np.where(acc > 0, jf / acc, 0.0)
    bad = np.flatnonzero(f > TOL)
    return 0 if len(bad) and bad[0] == 0 else (bad[0] - 1 if len(bad) else len(ALPHAS) - 1)


rows = []
for p in files:
    pl = json.loads(p.read_text()); d = pd.read_parquet(p.parent / 'xgb.parquet')
    T = d[d.role == 'T']; T28 = T[T.age_d == 28]
    if T28.empty: continue
    mu, y = T28.mu.to_numpy(), T28.y.to_numpy()
    for origin, role in [('represented', 'A'), ('excluded', 'B')]:
        C = d[d.role == role]; r_all = (C.mu - C.y).to_numpy(); src = C.source_block.to_numpy()
        held = [s for s in np.unique(src) if ((src == s) & (C.age_d.to_numpy() == 28)).any()]
        qfull = qvec(r_all, ALPHAS)
        for c in TARGETS:
            ia = []; ij = []
            for s in held:
                q = qvec(r_all[src != s], ALPHAS); H = C[(src == s) & (C.age_d.to_numpy() == 28)]
                a = (H.mu.to_numpy()[None, :] - q[:, None]) >= c; bad = H.y.to_numpy() < c
                ia.append(a.mean(1)); ij.append((a & bad[None, :]).mean(1))
            ia = np.mean(ia, 0); ij = np.mean(ij, 0); k = select(ia, ij)
            a = (mu - qfull[k]) >= c; good = y >= c
            rows.append(dict(seed=pl['seed'], source=pl['source'], origin=origin, target=c, alpha=ALPHAS[k],
                             margin=qfull[k], inner_acc=ia[k], inner_fail=ij[k] / ia[k] if ia[k] > 0 else np.nan,
                             held_sources=len(held), acc=a.mean(), jf=(a & ~good).mean(), aq=(a & good).mean(),
                             qual=good.mean()))
z = pd.DataFrame(rows); z.to_csv(O / 'selected_level_by_partition.csv', index=False)

src_mean = z.groupby(['target', 'origin', 'source']).mean(numeric_only=True)
sources = sorted(z.source.unique()); nS = len(sources)
rng = np.random.default_rng(20261207)
W = np.stack([np.bincount(rng.integers(nS, size=nS), minlength=nS) for _ in range(NB)]).astype(float) / nS
summary = {}
for c in TARGETS:
    out = {}; boot = {}
    for o in ['represented', 'excluded']:
        m = src_mean.loc[(c, o)].reindex(sources)
        A, J, Q, G = (m[k].to_numpy() for k in ['acc', 'jf', 'aq', 'qual'])
        Ab, Jb, Qb, Gb = W @ A, W @ J, W @ Q, W @ G
        with np.errstate(invalid='ignore', divide='ignore'):
            fb = Jb / Ab
        boot[o] = dict(fail=fb, acc=Ab, rec=Qb / Gb)
        ok = np.isfinite(fb)
        out[o] = dict(alpha_median=float(z.query('target==@c and origin==@o').alpha.median()),
                      alpha_q25=float(z.query('target==@c and origin==@o').alpha.quantile(.25)),
                      alpha_q75=float(z.query('target==@c and origin==@o').alpha.quantile(.75)),
                      margin=float(m.margin.mean()), inner_failure=float(np.nanmean(m.inner_fail)),
                      acceptance=float(A.mean()), acc_lo=float(np.quantile(Ab, .025)), acc_hi=float(np.quantile(Ab, .975)),
                      failure=float(J.mean() / A.mean()), fail_lo=float(np.quantile(fb[ok], .025)), fail_hi=float(np.quantile(fb[ok], .975)),
                      recall=float(Q.mean() / G.mean()), rec_lo=float(np.quantile(Qb / Gb, .025)), rec_hi=float(np.quantile(Qb / Gb, .975)),
                      valid_resamples=int(ok.sum()))
    d = boot['excluded']['fail'] - boot['represented']['fail']; ok = np.isfinite(d)
    out['failure_diff'] = dict(diff=out['excluded']['failure'] - out['represented']['failure'],
                               lo=float(np.quantile(d[ok], .025)), hi=float(np.quantile(d[ok], .975)))
    da = boot['excluded']['acc'] - boot['represented']['acc']
    out['acceptance_diff'] = dict(diff=out['excluded']['acceptance'] - out['represented']['acceptance'],
                                  lo=float(np.quantile(da, .025)), hi=float(np.quantile(da, .975)))
    summary[str(c)] = out
summary['protocol'] = dict(tolerance=TOL, alphas=len(ALPHAS), bootstrap=NB, bootstrap_seed=20261207,
                           rule='last alpha before inner source-held failure among accepted first exceeds tolerance',
                           partitions=int(z.groupby(['seed', 'source']).ngroups), sources=nS,
                           status='R10 analysis on frozen R2 controlled predictions; test outcomes not used for selection')
(O / 'selected_level_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8', newline='\n')
print(json.dumps(summary, indent=1))
