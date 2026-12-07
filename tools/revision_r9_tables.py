"""Markdown tables for the R9 manuscript from R9 result files (no new estimation beyond bootstrap of stored curves)."""
from pathlib import Path
import json
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; D = R / 'results/revision_r9'; T = D / 'tables'; T.mkdir(exist_ok=True)
S = json.loads((D / 'frozen_summary.json').read_text()); C = json.loads((D / 'cylinder_summary.json').read_text())
r2 = json.loads((R / 'results/revision_r2/summary.json').read_text())
def n(v, d=2): return f'{v:.{d}f}'.replace('-', '−')
def p(v, d=1): return n(100 * v, d)
def md(h, rows): return '\n'.join(['| ' + ' | '.join(h) + ' |', '| ' + ' | '.join(['---'] * len(h)) + ' |'] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows])

# Recall at nominal 95% with per-origin source-bootstrap intervals.
cv = pd.read_parquet(D / 'controlled_curves_by_partition.parquet'); a05 = cv.alpha.unique()[np.argmin(np.abs(cv.alpha.unique() - .05))]
z = cv[cv.alpha == a05].groupby(['origin', 'source']).mean(numeric_only=True)
rng = np.random.default_rng(20261207); recall = {}
for c in [30, 40, 50]:
    for o in ['represented', 'excluded']:
        g = z.loc[o].dropna(subset=[f'acc{c}']); aq, ql = g[f'aq{c}'].to_numpy(), g[f'qual{c}'].to_numpy(); k = len(g)
        ix = rng.integers(k, size=(10000, k)); bt = aq[ix].mean(1) / ql[ix].mean(1)
        recall[(c, o)] = (aq.mean() / ql.mean(), np.quantile(bt, .025), np.quantile(bt, .975))
json.dump({f'{c}_{o}': v for (c, o), v in recall.items()}, open(D / 'recall_intervals.json', 'w'), indent=1)

# Table 4c: design robustness of the controlled gap.
xg, nu = r2['controlled_xgb'], r2['no_uci_xgb']; sm = S['source_count_matched']; cy = C['cylinder']; cf = C['cpu_full']
rows = [['Primary controlled design (63 sources)', p(xg['within']), p(xg['excluded']), f"{n(xg['coverage']['mean'])} [{n(xg['coverage']['lo'])}, {n(xg['coverage']['hi'])}]", f"{n(xg['margin']['mean'])} [{n(xg['margin']['lo'])}, {n(xg['margin']['hi'])}]"],
        ['Matched calibration source count', p(sm['represented']), p(sm['excluded']), f"{n(sm['diff_pp'])} [{n(sm['lo'])}, {n(sm['hi'])}]", f"{n(sm['margin_diff'])} [{n(sm['margin_lo'])}, {n(sm['margin_hi'])}]"],
        ['Cylinder-equivalent records only (61 sources)', p(cy['represented']), p(cy['excluded']), f"{n(cy['coverage']['diff'])} [{n(cy['coverage']['lo'])}, {n(cy['coverage']['hi'])}]", f"{n(cy['margin']['diff'])} [{n(cy['margin']['lo'])}, {n(cy['margin']['hi'])}]"],
        ['UCI-linked block removed (62 sources)', p(nu['within']), p(nu['excluded']), f"{n(nu['coverage']['mean'])} [{n(nu['coverage']['lo'])}, {n(nu['coverage']['hi'])}]", f"{n(nu['margin']['mean'])} [{n(nu['margin']['lo'])}, {n(nu['margin']['hi'])}]"]]
(T / 'T4c.md').write_text('**(c) Robustness of the calibration-origin gap (XGBoost, nominal 95%).**\n\n' + md(['Design', 'Represented coverage (%)', 'Excluded coverage (%)', 'Difference (pp)', 'Margin difference (MPa)'], rows), encoding='utf-8', newline='\n')

# Table 6c: equal-acceptance comparison at 40 MPa.
e = pd.read_csv(D / 'equal_acceptance_40.csv')
rows = [[int(v.acceptance), p(v.failure_represented), p(v.failure_excluded), f'{n(100*v.failure_diff)} [{n(100*v.failure_lo)}, {n(100*v.failure_hi)}]', p(v.recall_represented), p(v.recall_excluded)] for _, v in e.iterrows()]
(T / 'T6c.md').write_text('**(c) Controlled comparison at equal acceptance, 40 MPa target.**\n\n' + md(['Acceptance (%)', 'Represented failure (%)', 'Excluded failure (%)', 'Difference (pp)', 'Represented recall (%)', 'Excluded recall (%)'], rows), encoding='utf-8', newline='\n')

# Supplementary tables.
rows = []
for c in [30, 40, 50]:
    for _, v in pd.read_csv(D / f'equal_acceptance_{c}.csv').iterrows():
        rows.append([c, int(v.acceptance), p(v.failure_represented), p(v.failure_excluded), f'{n(100*v.failure_diff)} [{n(100*v.failure_lo)}, {n(100*v.failure_hi)}]', f'{n(100*v.recall_diff)} [{n(100*v.recall_lo)}, {n(100*v.recall_hi)}]', int(v.failure_valid)])
(T / 'S_EQACC.md').write_text('**Table S{EQACC}. Controlled represented/excluded screening at equal acceptance.** Fixed XGBoost, all-age calibration, 28-day evaluation. Each origin\'s source-balanced failure and recall are linearly interpolated along its own curve over 200 nominal levels (alpha 0.002–0.80); paired intervals repeat the interpolation in 10,000 source resamples. Valid resamples are those in which both curves reach the requested acceptance.\n\n'
                              + md(['Target (MPa)', 'Acceptance (%)', 'Represented failure (%)', 'Excluded failure (%)', 'Failure difference (pp)', 'Recall difference (pp)', 'Valid resamples'], rows), encoding='utf-8', newline='\n')
rows = []
for c in [30, 40, 50]:
    rr, ee = recall[(c, 'represented')], recall[(c, 'excluded')]; d = S[f'recall_{c}']
    rows.append([c, p(d['qualifying_share']), f'{p(rr[0])} [{p(rr[1])}, {p(rr[2])}]', f'{p(ee[0])} [{p(ee[1])}, {p(ee[2])}]', f"{n(100*d['diff'])} [{n(100*d['lo'])}, {n(100*d['hi'])}]"])
(T / 'S_RECALL.md').write_text('**Table S{RECALL}. Recall of qualifying 28-day candidates at the nominal 95% level.** Recall is the source-balanced share of observations with strength at or above the target whose lower bound also reaches the target, E[a·1{y ≥ c}]/E[1{y ≥ c}]. Qualifying share is the source-balanced fraction of 28-day test observations at or above the target. Brackets give 95% source-bootstrap intervals.\n\n'
                               + md(['Target (MPa)', 'Qualifying share (%)', 'Represented recall (%)', 'Excluded recall (%)', 'Difference (pp)'], rows), encoding='utf-8', newline='\n')
dist = S['source_coverage_distribution']
rows = [[o.capitalize(), p(dist[o]['p05']), p(dist[o]['p10']), p(dist[o]['p25']), p(dist[o]['median']), p(dist[o]['share_ge90']), p(dist[o]['share_lt80'])] for o in ['represented', 'excluded']]
(T / 'S_SOURCECOV.md').write_text('**Table S{SOURCECOV}. Source-level coverage of the controlled XGBoost bounds at the nominal 95% level.** Coverage is averaged over seeds within each of the 63 test sources; quantiles describe the distribution across sources.\n\n'
                                  + md(['Calibration origin', '5th percentile (%)', '10th percentile (%)', '25th percentile (%)', 'Median (%)', 'Sources ≥90% (%)', 'Sources <80% (%)'], rows), encoding='utf-8', newline='\n')
ex = sm['excluded_sources']
rows = [['Represented, subsampled', p(sm['represented']), n(sm['margin_represented'])], ['Excluded, record-matched', p(sm['excluded']), n(sm['margin_excluded'])], ['Excluded − represented', f"{n(sm['diff_pp'])} pp [{n(sm['lo'])}, {n(sm['hi'])}]", f"{n(sm['margin_diff'])} [{n(sm['margin_lo'])}, {n(sm['margin_hi'])}]"]]
(T / 'S_MATCHED.md').write_text(f"**Table S{{MATCHED}}. Calibration-origin comparison with matched source and record counts.** In every controlled partition, represented calibration was restricted to a random subset of its sources equal in number to the excluded sources ({int(ex['min'])}–{int(ex['max'])}, median {int(ex['50%'])}); both pools were then subsampled to the same record count. Outcomes average 100 draws per partition; fixed XGBoost predictions are unchanged. Brackets give 95% source-bootstrap intervals.\n\n"
                                + md(['Calibration', 'Coverage (%)', 'Mean margin (MPa)'], rows), encoding='utf-8', newline='\n')
pr = cy['partition_ranges']; cm = cy['common_margin']; cfm = C['cpu_full_same_sources']
rows = [['Cylinder-equivalent fit, calibration and test', cy['sources'], f"{pr['nfit'][0]}–{pr['nfit'][2]}", f"{pr['ncal'][0]}–{pr['ncal'][2]}", n(cy['rmse']), p(cy['represented']), p(cy['excluded']), f"{n(cy['coverage']['diff'])} [{n(cy['coverage']['lo'])}, {n(cy['coverage']['hi'])}]"],
        ['Full controlled design, CPU refit', cf['sources'], '647–1942', '132–438', n(cf['rmse']), p(cf['represented']), p(cf['excluded']), f"{n(cf['coverage']['diff'])} [{n(cf['coverage']['lo'])}, {n(cf['coverage']['hi'])}]"],
        ['Full controlled design, CPU refit, same 61 sources', cfm['sources'], '647–1942', '132–438', n(cfm['rmse']), p(cfm['represented']), p(cfm['excluded']), f"{n(cfm['coverage']['diff'])} [{n(cfm['coverage']['lo'])}, {n(cfm['coverage']['hi'])}]"]]
rows2 = [[m, p(cm[str(m)]['represented']), p(cm[str(m)]['excluded']), n(100 * (cm[str(m)]['excluded'] - cm[str(m)]['represented']))] for m in [10, 12, 15]]
sc = cy['screen40']
(T / 'S_CYL.md').write_text('**Table S{CYL}. Controlled comparison refitted with published cylinder-equivalent records only.** Fitting records, both calibration pools and test records were restricted to published cylinder-equivalent strengths, using the stored controlled memberships; represented and excluded pools were re-equalized in record count. Fixed XGBoost settings were refitted on CPU (histogram method). The CPU refits of the full design show the numerical agreement with the original GPU fits (13.78 pp). Brackets give 95% source-bootstrap intervals.\n\n'
                            + md(['Design', 'Sources', 'Fit records', 'Calibration records', 'RMSE (MPa)', 'Represented coverage (%)', 'Excluded coverage (%)', 'Difference (pp)'], rows)
                            + '\n\nCylinder-equivalent design at common average margins and at the 40 MPa nominal operating point:\n\n'
                            + md(['Margin (MPa)', 'Represented coverage (%)', 'Excluded coverage (%)', 'Difference (pp)'], rows2)
                            + '\n\n' + md(['Origin', 'Mean margin (MPa)', '40 MPa acceptance (%)', '40 MPa accepted failure (%)'],
                                         [['Represented', n(cy['margin_represented']), p(sc['represented']['acceptance']), p(sc['represented']['failure'])], ['Excluded', n(cy['margin_excluded']), p(sc['excluded']['acceptance']), p(sc['excluded']['failure'])]]), encoding='utf-8', newline='\n')
vc = S['variance_components']
rows = [[o.capitalize(), n(vc[o]['mean_residual']), n(vc[o]['sd_between']), n(vc[o]['sd_within']), p(vc[o]['share_between']), n(vc[o]['conformal_margin']), n(vc[o]['re_margin']), p(vc[o]['re_coverage'])] for o in ['represented', 'excluded']]
d = vc['re_coverage_diff']
(T / 'S_VARCOMP.md').write_text(f"**Table S{{VARCOMP}}. Between- and within-source components of controlled calibration residuals.** Components use the method-of-moments estimator applied to overprediction residuals in each calibration set (sources with at least two records), averaged over partitions and then sources. The random-effects Gaussian bound is L = μ̂ − [r̄ + 1.645(σ²between + σ²within)^1/2]; its excluded-minus-represented coverage difference is {n(d['diff'])} pp [{n(d['lo'])}, {n(d['hi'])}].\n\n"
                                + md(['Calibration origin', 'Mean residual (MPa)', 'Between-source SD (MPa)', 'Within-source SD (MPa)', 'Between share of variance (%)', 'Conformal margin (MPa)', 'Random-effects margin (MPa)', 'Random-effects coverage (%)'], rows), encoding='utf-8', newline='\n')
names = {'knn_distance': 'Distance to five nearest fitting mixtures', 'w_b': 'Mean water/binder ratio', 'scm': 'Mean SCM fraction', 'binder': 'Mean binder content', 'share28': 'Share of 28-day records', 'cylinder': 'Share of cylinder-equivalent records'}
rows = [[names[r['descriptor']], n(r['spearman_abs_offset']), f"{n(r['lo'])} to {n(r['hi'])}"] for r in S['error_attribution']]
tt = S['distance_tertiles']; od = S['offset_direction']
rows2 = [[k.capitalize(), tt[k]['sources'], n(tt[k]['mean_abs_offset']), n(tt[k]['rmse']), p(tt[k]['share_offset2'])] for k in ['near', 'middle', 'far']]
(T / 'S_ATTRIB.md').write_text(f"**Table S{{ATTRIB}}. Source-level association of controlled XGBoost source offsets with recorded descriptors.** Each test source contributes its seed-averaged absolute mean residual. Distance is the median, over the source's test mixtures, of the mean Euclidean distance to the five nearest fitting mixtures in 15 standardized descriptors (log age; temperature excluded; archive-wide feature scaling). Intervals use 10,000 source resamples. The 28-day and cylinder-equivalent shares rank sources identically because most sources are entirely 28-day and cylinder-equivalent. {od['positive']} of {od['sources']} sources had positive mean residuals (overprediction) and contributed {p(od['positive_share_of_offset2'])}% of the summed squared source offsets.\n\n"
                               + md(['Source descriptor', 'Spearman ρ with absolute mean residual', '95% interval'], rows)
                               + '\n\nDistance tertiles:\n\n' + md(['Distance tertile', 'Sources', 'Mean absolute offset (MPa)', 'RMSE (MPa)', 'Share of squared offsets (%)'], rows2), encoding='utf-8', newline='\n')
print(json.dumps({f'{c}_{o}': [round(100*x, 1) for x in v] for (c, o), v in recall.items()}))
for f in sorted(T.glob('*.md')): print('-----', f.name); print(f.read_text(encoding='utf-8'))
