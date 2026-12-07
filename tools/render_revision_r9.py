"""R9 figures: two new data figures, renumbered inherited plates and a corrected graphical abstract."""
from pathlib import Path
import shutil, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr
R = Path(__file__).resolve().parents[1]; D = R / 'results/revision_r9'; F = R / 'figures/revision_r9'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 11, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE, GREEN, PURPLE, GREY = '#0072B2', '#D55E00', '#009E73', '#7B3294', '#7f7f7f'


def save(fig, name):
    from matplotlib.text import Text
    scale = fig.get_figwidth() / 6.77
    for item in fig.findobj(match=Text):
        if item.get_text(): item.set_fontsize(max(item.get_fontsize(), 8.0 * scale))
    for ax in fig.axes:
        for item in [ax.xaxis.label, ax.yaxis.label]: item.set_fontsize(max(item.get_fontsize(), 8.6 * scale))
        for key in ['left', 'bottom']:
            if key in ax.spines: ax.spines[key].set_linewidth(.7)
        ax.tick_params(width=.7, length=3)
        for title in [ax.title, ax._left_title]:
            if title.get_text(): title.set_fontsize(8.6 * scale)
    for ext in ['pdf', 'png']: fig.savefig(F / (name + '.' + ext), bbox_inches='tight', pad_inches=.06, dpi=330)
    plt.close(fig)


# Inherited plates: numerical content unchanged, renumbered for the R9 order.
src8 = R / 'figures/revision_r8'
for old, new in [('R8_Fig1', 'R9_Fig1'), ('R8_Fig2', 'R9_Fig2'), ('R8_Fig3', 'R9_Fig3'), ('R8_Fig4', 'R9_Fig4'), ('R8_Fig5', 'R9_Fig5'),
                 ('R8_Fig7', 'R9_Fig7'), ('R8_Fig8', 'R9_Fig9'), ('R8_Fig6', 'R9_FigS1'), ('R8_FigS_benchmark', 'R9_FigS2')]:
    for ext in ['pdf', 'png']: shutil.copyfile(src8 / f'{old}.{ext}', F / f'{new}.{ext}')
for ext in ['pdf', 'png']: shutil.copyfile(R / f'figures/revision_r3/R3_FigS7.{ext}', F / f'R9_FigS3.{ext}')

S = json.loads((D / 'frozen_summary.json').read_text()); C = json.loads((D / 'cylinder_summary.json').read_text())
r2 = json.loads((R / 'results/revision_r2/summary.json').read_text())

# ---------------- Figure 6: why represented calibration understates transfer error ----------------
fig, axs = plt.subplots(2, 2, figsize=(10.4, 7.6), layout='constrained')
ax = axs[0, 0]
xg = r2['controlled_xgb']['coverage']; nu = r2['no_uci_xgb']['coverage']; sm = S['source_count_matched']; cy = C['cylinder']['coverage']
rows = [('Controlled XGBoost (Table 4a)', xg['mean'], xg['lo'], xg['hi'], BLUE),
        ('Matched source count', sm['diff_pp'], sm['lo'], sm['hi'], GREEN),
        ('Cylinder-equivalent only\n(fit, calibration, test)', cy['diff'], cy['lo'], cy['hi'], PURPLE),
        ('UCI-linked block removed', nu['mean'], nu['lo'], nu['hi'], ORANGE)]
for i, (lab, m, lo, hi, col) in enumerate(rows):
    ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt='o', color=col, capsize=4, ms=7)
    ax.text(hi + .6, i, f'{m:.1f}', va='center', fontsize=10)
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis(); ax.axvline(0, color=GREY, ls='--', lw=.8)
ax.set(xlim=(-1, 26), xlabel='Excluded − represented coverage (pp)', title='(a) Coverage gap across designs')

ax = axs[0, 1]
vc = S['variance_components']; xx = np.arange(2); w = .36
b1 = [vc['represented']['sd_between'], vc['excluded']['sd_between']]; b2 = [vc['represented']['sd_within'], vc['excluded']['sd_within']]
ax.bar(xx - w / 2, b1, w, color=[BLUE, ORANGE], label='Between sources')
ax.bar(xx + w / 2, b2, w, color=[BLUE, ORANGE], alpha=.45, hatch='//', edgecolor='white', label='Within sources')
for xv, v in zip(np.r_[xx - w / 2, xx + w / 2], b1 + b2): ax.text(xv, v + .2, f'{v:.1f}', ha='center', fontsize=10)
ax.set_xticks(xx, ['Represented\ncalibration', 'Excluded\ncalibration']); ax.set(ylabel='Residual SD (MPa)', ylim=(0, 12), title='(b) Calibration residual components')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor='#999999', label='Between sources'), Patch(facecolor='#999999', alpha=.45, hatch='//', edgecolor='white', label='Within sources')], frameon=False, loc='upper left', fontsize=9)

ax = axs[1, 0]
sc = pd.read_csv(D / 'source_coverage_controlled.csv')
for o, col in [('represented', BLUE), ('excluded', ORANGE)]:
    v = np.sort(100 * sc[o].to_numpy()); ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post', color=col, lw=1.8, label=o.capitalize())
ax.axvline(90, color=GREY, ls='--', lw=.8)
ax.set(xlabel='Source-level coverage (%)', ylabel='Cumulative share of test sources', title='(c) Coverage across 63 test sources', xlim=(0, 101))
ax.legend(frameon=False, loc='upper left')

ax = axs[1, 1]
at = pd.read_csv(D / 'error_attribution_by_source.csv')
pos = at.mean_residual > 0
ax.scatter(at.knn_distance[pos], at.abs_offset[pos], s=26, color=ORANGE, label='Overprediction', alpha=.85, linewidths=0)
ax.scatter(at.knn_distance[~pos], at.abs_offset[~pos], s=26, color=BLUE, marker='s', label='Underprediction', alpha=.85, linewidths=0)
rho = [r for r in S['error_attribution'] if r['descriptor'] == 'knn_distance'][0]
ax.set_ylim(0, 40)
ax.text(.97, .86, f"Spearman ρ = {rho['spearman_abs_offset']:.2f}\n95% CI {rho['lo']:.2f} to {rho['hi']:.2f}", transform=ax.transAxes, ha='right', va='top', fontsize=9.5)
ax.set(xlabel='Distance to fitting mixtures (standardized, 5-NN)', ylabel='|Source-mean residual| (MPa)', title='(d) Source offset and composition distance')
ax.legend(frameon=False, loc='upper left', ncol=2, fontsize=9, columnspacing=1.0, handletextpad=.3)
save(fig, 'R9_Fig6')

# ---------------- Figure 8: controlled screening curves ----------------
cv = pd.read_csv(D / 'controlled_risk_acceptance_curves.csv')
fig, axs = plt.subplots(2, 2, figsize=(10.4, 7.4), layout='constrained'); axs = axs.ravel()
for ax, c in zip(axs[:3], [30, 40, 50]):
    for o, col, mk in [('represented', BLUE, 'o'), ('excluded', ORANGE, 's')]:
        z = cv[(cv.target == c) & (cv.origin == o) & (cv.acceptance > 0.004)].sort_values('acceptance')
        ax.plot(100 * z.acceptance, 100 * z.failure, color=col, lw=1.6, label=o.capitalize())
        p = cv[(cv.target == c) & (cv.origin == o) & (np.isclose(cv.alpha, .05))].iloc[0]
        ax.plot(100 * p.acceptance, 100 * p.failure, mk, color=col, ms=8, mec='black', mew=.6)
    ax.axhline(5, color=GREY, ls=':', lw=.8)
    ax.set(xlabel='Acceptance (%)', title=f'({"abc"[[30, 40, 50].index(c)]}) {c} MPa target', xlim=(0, None), ylim=(0, None))
[a.set_ylabel('Failure among accepted (%)') for a in axs[:3]]; axs[0].legend(frameon=False, loc='upper left', fontsize=9.5)
ax = axs[3]; xx = np.arange(3); w = .36
for k, (o, col) in enumerate([('represented', BLUE), ('excluded', ORANGE)]):
    vals = [100 * S[f'recall_{c}'][o] for c in [30, 40, 50]]
    ax.bar(xx + (k - .5) * w, vals, w, color=col, label=o.capitalize())
    for xv, v in zip(xx + (k - .5) * w, vals): ax.text(xv, v + 1.2, f'{v:.0f}', ha='center', fontsize=9.5)
ax.set_xticks(xx, ['30', '40', '50']); ax.set(xlabel='Target (MPa)', ylabel='Recall of qualifying mixtures (%)', ylim=(0, 92), title='(d) Recall at nominal 95%')
save(fig, 'R9_Fig8')

# ---------------- Graphical abstract (overlap corrected; adds equal-acceptance message) ----------------
fig = plt.figure(figsize=(12, 4.4), layout='constrained'); gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1.2]); ax = fig.add_subplot(gs[0]); ax.axis('off')
ax.text(.02, .96, 'Calibrate for the new source', fontsize=15, fontweight='bold', va='top')
for yy, txt, col in [(.61, 'Represented sources\nAlso supply fitting data', BLUE), (.31, 'Excluded sources\nAbsent from fitting', ORANGE)]:
    ax.add_patch(FancyBboxPatch((.02, yy), .94, .20, boxstyle='round,pad=.015', facecolor=col, alpha=.13, edgecolor='none')); ax.text(.49, yy + .10, txt, ha='center', va='center', fontsize=11)
ax.text(.02, .05, 'Same fitted predictor, test records\nand calibration record count', fontsize=10)
ax = fig.add_subplot(gs[1]); ax.bar([0, 1], [80.6, 94.4], color=[BLUE, ORANGE], width=.6); ax.axhline(95, color='gray', ls='--')
ax.set(ylim=(0, 118), ylabel='Source-held coverage (%)', title='Nominal 95% lower bound'); ax.set_xticks([0, 1], ['Represented', 'Excluded'])
for xx_, val, mg in [(0, 80.6, '9.2 MPa'), (1, 94.4, '17.4 MPa')]:
    ax.text(xx_, val + 2, f'{val:.1f}%', ha='center', fontsize=12)
    ax.text(xx_, 12, f'Margin\n{mg}', ha='center', fontsize=10, color='white', fontweight='bold')
ax = fig.add_subplot(gs[2]); z = cv[(cv.target == 40)]
for o, col, mk in [('represented', BLUE, 'o'), ('excluded', ORANGE, 's')]:
    q = z[(z.origin == o) & (z.acceptance > .004)].sort_values('acceptance'); ax.plot(100 * q.acceptance, 100 * q.failure, color=col, lw=1.8, label=o.capitalize())
    p = z[(z.origin == o) & np.isclose(z.alpha, .05)].iloc[0]; ax.plot(100 * p.acceptance, 100 * p.failure, mk, color=col, ms=9, mec='black', mew=.6)
ax.annotate('Nominal 95%:\n22.1% accepted,\n3.1% failed', (22.1, 3.1), (3, 6.0), fontsize=9.5, arrowprops=dict(arrowstyle='->', lw=.7))
ax.annotate('Nominal 95%:\n42.6% accepted,\n7.5% failed', (42.6, 7.5), (43, 1.0), fontsize=9.5, arrowprops=dict(arrowstyle='->', lw=.7))
ax.set(xlabel='Acceptance (%)', ylabel='Failure among accepted (%)', title='40 MPa target: one trade-off curve', xlim=(0, 60), ylim=(0, 14))
ax.legend(frameon=False, loc='upper left', fontsize=10)
fig.text(.5, -.06, 'Trial planning:  Source-held evaluation  →  Coverage + MPa margin  →  Target-specific screening  →  Local trial validation', ha='center', fontsize=11, color='#333333')
save(fig, 'R9_Graphical_Abstract')
print('COMPLETED')
