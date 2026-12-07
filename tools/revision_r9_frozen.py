"""R9 analyses on frozen R2 controlled predictions (no refitting).

New analyses, specified before inspecting their outcomes:
  1. Controlled represented/excluded risk-acceptance curves at 28 days, equal-acceptance
     failure and recall comparisons, recall of truly qualifying candidates.
  2. Source-level coverage distribution of the controlled bounds.
  3. Source-count-matched calibration (represented sources subsampled to the excluded count,
     then equal record counts).
  4. Between/within-source variance of calibration residuals and a random-effects Gaussian bound.
  5. Source-level error attribution: covariate distance to the fit set versus source offsets.
Inputs: results/revision_r2/controlled/*/{xgb.parquet,plan.json}. Outputs: results/revision_r9/.
"""
from pathlib import Path
import json, sys, hashlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr

R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from src.conformal.lower_bounds import conformal_quantile, estimate_bias_components
O = R / 'results/revision_r9'; O.mkdir(exist_ok=True)
FEATURES = ['cement','slag','fly_ash','silica_fume','water','sp','coarse_agg','fine_agg','age_d',
            'temperature_c','w_b','scm_frac','agg_binder','binder','total_mass','paste_vol']
ALPHAS = np.unique(np.round(np.concatenate([np.linspace(.002, .05, 49), np.linspace(.05, .80, 151)]), 5))
TARGETS = [30, 40, 50]
NB = 10000
Z95 = 1.6448536269514722

x = pd.read_parquet(R / 'data/processed/primary_features.parquet').set_index('record_id', drop=False)
files = sorted((R / 'results/revision_r2/controlled').glob('*/plan.json')); assert len(files) == 315


def qvec(r, alphas):
    s = np.sort(r); n = len(s)
    rank = np.ceil((n + 1) * (1 - alphas) - 1e-12).astype(int)
    out = np.full(len(alphas), np.inf); ok = rank <= n
    out[ok] = s[rank[ok] - 1]; return out


KEEP = [i for i in range(len(FEATURES)) if FEATURES[i] != 'temperature_c']
_all = x[FEATURES].to_numpy(float).copy(); _all[:, 8] = np.log1p(_all[:, 8])
MED = np.nanmedian(_all, 0); _all = np.where(np.isfinite(_all), _all, MED)
GMU, GSD = _all[:, KEEP].mean(0), _all[:, KEEP].std(0)  # archive-wide, feature-only scaling


def knn_distance(F, T, k=5):
    a = F[FEATURES].to_numpy(float).copy(); b = T[FEATURES].to_numpy(float).copy()
    a[:, 8] = np.log1p(a[:, 8]); b[:, 8] = np.log1p(b[:, 8])
    a = np.where(np.isfinite(a), a, MED); b = np.where(np.isfinite(b), b, MED)
    a = (a[:, KEEP] - GMU) / GSD; b = (b[:, KEEP] - GMU) / GSD
    d = np.sqrt(((b[:, None, :] - a[None, :, :]) ** 2).sum(-1))
    return np.sort(d, 1)[:, :k].mean(1)


part = []; curves = []; matched = []; varcomp = []; attrib = []
for p in files:
    pl = json.loads(p.read_text()); seed, source = pl['seed'], pl['source']
    d = pd.read_parquet(p.parent / 'xgb.parquet')
    A, B, T = d[d.role == 'A'], d[d.role == 'B'], d[d.role == 'T']
    mu, yt = T.mu.to_numpy(), T.y.to_numpy(); m28 = (T.age_d == 28).to_numpy()
    for origin, C in [('represented', A), ('excluded', B)]:
        r = (C.mu - C.y).to_numpy(); q = qvec(r, ALPHAS)
        L = mu[None, :] - q[:, None]
        cov = (yt[None, :] >= L).mean(1)
        rec = dict(seed=seed, source=source, origin=origin)
        row = {**rec, 'alpha': ALPHAS, 'margin': q, 'coverage': cov}
        for c in TARGETS:
            if m28.any():
                a = L[:, m28] >= c; good = yt[m28] >= c
                row[f'acc{c}'] = a.mean(1); row[f'jf{c}'] = (a & ~good).mean(1)
                row[f'aq{c}'] = (a & good).mean(1); row[f'qual{c}'] = np.full(len(ALPHAS), good.mean())
                row[f'anc{c}'] = (a & (yt[m28][None, :] < L[:, m28])).mean(1)
            else:
                for k in ['acc', 'jf', 'aq', 'qual', 'anc']: row[f'{k}{c}'] = np.full(len(ALPHAS), np.nan)
        curves.append(pd.DataFrame(row))
        # Random-effects Gaussian bound from calibration residual components.
        comp = estimate_bias_components(r, C.source_block.to_numpy())
        qre = float(np.mean(r)) + Z95 * np.sqrt(comp['between'] + comp['within'])
        varcomp.append(dict(**rec, n=len(r), sources=C.source_block.nunique(), mean_residual=float(np.mean(r)),
                            between=comp['between'], within=comp['within'],
                            share_between=comp['between'] / (comp['between'] + comp['within']),
                            re_margin=qre, re_coverage=float(np.mean(yt >= mu - qre)),
                            q95=float(conformal_quantile(r, .05))))
    # Source-count-matched comparison: same number of sources and records in both pools.
    salt = int(hashlib.sha256(source.encode()).hexdigest()[:8], 16); rng = np.random.default_rng(seed + salt + 9000)
    asrc = np.array(sorted(A.source_block.unique())); k = B.source_block.nunique()
    covs = {'represented': [], 'excluded': []}; mars = {'represented': [], 'excluded': []}
    for _ in range(100):
        ss = rng.choice(asrc, size=min(k, len(asrc)), replace=False)
        Ak = A[A.source_block.isin(ss)]; n = min(len(Ak), len(B))
        Ak = Ak.iloc[rng.choice(len(Ak), n, replace=False)]; Bk = B.iloc[rng.choice(len(B), n, replace=False)]
        for origin, C in [('represented', Ak), ('excluded', Bk)]:
            qq = conformal_quantile((C.mu - C.y).to_numpy(), .05)
            covs[origin].append(np.mean(yt >= mu - qq)); mars[origin].append(qq)
    for origin in covs:
        matched.append(dict(seed=seed, source=source, origin=origin, sources=k, coverage=np.mean(covs[origin]),
                            margin=np.mean(mars[origin]), finite=np.mean(np.isfinite(mars[origin]))))
    # Error attribution: covariate distance of test records to the common fit set.
    F = x.loc[pl['fit_ids']]; Tx = x.loc[T.record_id]
    dist = knn_distance(F, Tx)
    res = mu - yt
    attrib.append(dict(seed=seed, source=source, n=len(T), mean_residual=res.mean(), mse=np.mean(res ** 2),
                       knn_distance=float(np.median(dist)), w_b=float(Tx.w_b.mean()), scm=float(Tx.scm_frac.mean()),
                       binder=float(Tx.binder.mean()), share28=float(m28.mean()),
                       cylinder=float((Tx.specimen == 'cylinder_equivalent_published').mean()),
                       dataset=Tx.dataset_id.iloc[0]))
    part.append(source)

cv = pd.concat(curves, ignore_index=True)
cv.to_parquet(O / 'controlled_curves_by_partition.parquet', index=False)
pd.DataFrame(matched).to_csv(O / 'source_count_matched_by_partition.csv', index=False)
pd.DataFrame(varcomp).to_csv(O / 'variance_components_by_partition.csv', index=False)
pd.DataFrame(attrib).to_csv(O / 'error_attribution_by_partition.csv', index=False)

# ---------- aggregation: seed average within source, then equal source weights ----------
cols = ['margin', 'coverage'] + [f'{k}{c}' for c in TARGETS for k in ['acc', 'jf', 'aq', 'qual', 'anc']]
src = cv.groupby(['origin', 'source', 'alpha'])[cols].mean()
sources = sorted(cv.source.unique()); nS = len(sources)
def cube(origin, col):
    return src.xs(origin, level='origin')[col].unstack('alpha').reindex(sources).to_numpy()  # S x alpha
rng = np.random.default_rng(20261207)
W = np.stack([np.bincount(rng.integers(nS, size=nS), minlength=nS) for _ in range(NB)]).astype(float)  # NB x S
summary = {}
curve_rows = []
for c in TARGETS:
    valid = ~np.isnan(cube('represented', f'acc{c}')[:, 0])
    Wv = W[:, valid]; Wv = Wv / Wv.sum(1, keepdims=True).clip(1e-12)
    agg = {}
    for o in ['represented', 'excluded']:
        for k in ['acc', 'jf', 'aq', 'qual', 'anc']:
            M = cube(o, f'{k}{c}')[valid]
            agg[(o, k)] = (M.mean(0), Wv @ M)
        acc, accB = agg[(o, 'acc')]; jf, jfB = agg[(o, 'jf')]; aq, aqB = agg[(o, 'aq')]; ql, qlB = agg[(o, 'qual')]
        anc, ancB = agg[(o, 'anc')]
        for i, a in enumerate(ALPHAS):
            curve_rows.append(dict(target=c, origin=o, alpha=a, acceptance=acc[i], failure=jf[i] / acc[i] if acc[i] > 0 else np.nan,
                                   recall=aq[i] / ql[i], noncoverage=anc[i] / acc[i] if acc[i] > 0 else np.nan))
    # nominal 0.05 operating point: recall
    i05 = int(np.argmin(np.abs(ALPHAS - .05)))
    rec = {}
    for o in ['represented', 'excluded']:
        aq, aqB = agg[(o, 'aq')]; ql, qlB = agg[(o, 'qual')]
        rec[o] = (aq[i05] / ql[i05], aqB[:, i05] / qlB[:, i05])
    dB = rec['excluded'][1] - rec['represented'][1]
    summary[f'recall_{c}'] = dict(qualifying_share=float(agg[('excluded', 'qual')][0][i05]),
                                  represented=float(rec['represented'][0]), excluded=float(rec['excluded'][0]),
                                  diff=float(rec['excluded'][0] - rec['represented'][0]),
                                  lo=float(np.quantile(dB, .025)), hi=float(np.quantile(dB, .975)))
    # equal-acceptance comparison: interpolate failure and recall along each origin's curve
    levels = {30: [30, 40, 50, 60], 40: [15, 20, 25, 30, 35], 50: [5, 8, 10, 15]}[c]
    eq = []
    def at_acc(accv, numv, denv, level):
        o = np.argsort(accv); av = accv[o]
        if level / 100 < av[0] or level / 100 > av[-1]: return np.nan
        return np.interp(level / 100, av, (numv / denv)[o]) if np.ndim(denv) else np.interp(level / 100, av, numv[o] / denv)
    for lev in levels:
        out = dict(target=c, acceptance=lev)
        for metric in ['failure', 'recall']:
            pt = {}; bt = {}
            for o in ['represented', 'excluded']:
                acc, accB = agg[(o, 'acc')]
                num, numB = agg[(o, 'jf' if metric == 'failure' else 'aq')]
                den, denB = (agg[(o, 'acc')] if metric == 'failure' else agg[(o, 'qual')])
                pt[o] = at_acc(acc, num, den, lev)
                bt[o] = np.array([at_acc(accB[b], numB[b], denB[b], lev) for b in range(NB)])
            dd = bt['excluded'] - bt['represented']; ok = np.isfinite(dd)
            out.update({f'{metric}_represented': pt['represented'], f'{metric}_excluded': pt['excluded'],
                        f'{metric}_diff': pt['excluded'] - pt['represented'],
                        f'{metric}_lo': float(np.quantile(dd[ok], .025)) if ok.sum() else np.nan,
                        f'{metric}_hi': float(np.quantile(dd[ok], .975)) if ok.sum() else np.nan,
                        f'{metric}_valid': int(ok.sum())})
        eq.append(out)
    pd.DataFrame(eq).to_csv(O / f'equal_acceptance_{c}.csv', index=False)
    summary[f'equal_acceptance_{c}'] = eq
pd.DataFrame(curve_rows).to_csv(O / 'controlled_risk_acceptance_curves.csv', index=False)

# ---------- source-level coverage distribution at nominal 95% ----------
i05 = int(np.argmin(np.abs(ALPHAS - .05))); a05 = ALPHAS[i05]
sc = cv[cv.alpha == a05].groupby(['origin', 'source']).coverage.mean().unstack('origin')
dist = {}
for o in ['represented', 'excluded']:
    v = sc[o].to_numpy()
    dist[o] = dict(mean=float(v.mean()), p05=float(np.quantile(v, .05)), p10=float(np.quantile(v, .10)),
                   p25=float(np.quantile(v, .25)), median=float(np.median(v)), share_ge90=float((v >= .9).mean()),
                   share_lt80=float((v < .8).mean()), n=len(v))
summary['source_coverage_distribution'] = dist
sc.to_csv(O / 'source_coverage_controlled.csv')

# ---------- source-count matched ----------
mt = pd.read_csv(O / 'source_count_matched_by_partition.csv').groupby(['source', 'origin'])[['coverage', 'margin', 'finite']].mean().unstack('origin')
dcov = 100 * (mt.coverage.excluded - mt.coverage.represented).to_numpy(); dmar = (mt.margin.excluded - mt.margin.represented).to_numpy()
Wn = W / nS
summary['source_count_matched'] = dict(represented=float(mt.coverage.represented.mean()), excluded=float(mt.coverage.excluded.mean()),
    margin_represented=float(mt.margin.represented.mean()), margin_excluded=float(mt.margin.excluded.mean()),
    diff_pp=float(dcov.mean()), lo=float(np.quantile(Wn @ dcov, .025)), hi=float(np.quantile(Wn @ dcov, .975)),
    margin_diff=float(dmar.mean()), margin_lo=float(np.quantile(Wn @ dmar, .025)), margin_hi=float(np.quantile(Wn @ dmar, .975)),
    finite_share=float(mt.finite.min().min()),
    excluded_sources=pd.read_csv(O / 'source_count_matched_by_partition.csv').sources.describe()[['min', '50%', 'max']].to_dict())

# ---------- variance components and random-effects Gaussian bound ----------
vc = pd.read_csv(O / 'variance_components_by_partition.csv')
g = vc.groupby(['source', 'origin'])[['mean_residual', 'between', 'within', 'share_between', 're_margin', 're_coverage', 'q95']].mean().unstack('origin')
summary['variance_components'] = {o: dict(mean_residual=float(g.mean_residual[o].mean()), between=float(g.between[o].mean()),
    within=float(g.within[o].mean()), share_between=float(g.share_between[o].mean()), sd_between=float(np.sqrt(g.between[o].mean())),
    sd_within=float(np.sqrt(g.within[o].mean())), re_margin=float(g.re_margin[o].mean()), re_coverage=float(g.re_coverage[o].mean()),
    conformal_margin=float(g.q95[o].mean())) for o in ['represented', 'excluded']}
dre = 100 * (g.re_coverage.excluded - g.re_coverage.represented).to_numpy()
summary['variance_components']['re_coverage_diff'] = dict(diff=float(dre.mean()), lo=float(np.quantile(Wn @ dre, .025)), hi=float(np.quantile(Wn @ dre, .975)))

# ---------- error attribution ----------
at = pd.read_csv(O / 'error_attribution_by_partition.csv').groupby('source').agg(
    mean_residual=('mean_residual', 'mean'), mse=('mse', 'mean'), knn_distance=('knn_distance', 'mean'), w_b=('w_b', 'mean'),
    scm=('scm', 'mean'), binder=('binder', 'mean'), share28=('share28', 'mean'), cylinder=('cylinder', 'mean'), n=('n', 'mean'))
at['offset2'] = at.mean_residual ** 2; at['abs_offset'] = at.mean_residual.abs()
rows = []
for col in ['knn_distance', 'w_b', 'scm', 'binder', 'share28', 'cylinder']:
    rho = spearmanr(at[col], at.abs_offset).statistic
    bt = []
    for b in range(NB):
        ix = rng.integers(nS, size=nS); bt.append(spearmanr(at[col].to_numpy()[ix], at.abs_offset.to_numpy()[ix]).statistic)
    rows.append(dict(descriptor=col, spearman_abs_offset=float(rho), lo=float(np.nanquantile(bt, .025)), hi=float(np.nanquantile(bt, .975))))
pd.DataFrame(rows).to_csv(O / 'error_attribution_spearman.csv', index=False); at.to_csv(O / 'error_attribution_by_source.csv')
summary['error_attribution'] = rows
summary['offset_direction'] = dict(sources=nS, positive=int((at.mean_residual > 0).sum()), negative=int((at.mean_residual < 0).sum()),
    positive_share_of_offset2=float(at.offset2[at.mean_residual > 0].sum() / at.offset2.sum()))
# Residual tertiles of covariate distance: how much of the source-mean component lies in the most distant third?
tq = pd.qcut(at.knn_distance, 3, labels=['near', 'middle', 'far'])
summary['distance_tertiles'] = {str(k): dict(sources=int(v.shape[0]), mean_abs_offset=float(v.abs_offset.mean()),
    rmse=float(np.sqrt(v.mse.mean())), share_offset2=float(v.offset2.sum() / at.offset2.sum())) for k, v in at.groupby(tq, observed=True)}
summary['protocol'] = dict(status='R9 analyses on frozen R2 predictions; no refitting', alphas=len(ALPHAS), bootstrap=NB,
    bootstrap_seed=20261207, matched_draws_per_partition=100, knn_k=5, knn_space='15 descriptors (temperature excluded), log age, archive-wide feature-only standardization')
(O / 'frozen_summary.json').write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary, indent=1, default=float)[:6000])
