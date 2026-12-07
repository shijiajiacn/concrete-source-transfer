"""Calculate feasibility limits from mathematical definitions, not empirical model results."""
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
alpha = Fraction(1, 20)
min_groups = math.ceil(1 / alpha) - 1
z = NormalDist().inv_cdf(0.975)
wilson_n = next(n for n in range(1, 10000) if z*z/(n+z*z) <= float(alpha))
out = {
    'kind': 'analytic protocol feasibility, not research experimental results',
    'alpha': float(alpha), 'nominal_coverage': float(1-alpha),
    'minimum_calibration_groups_for_finite_single_rank_quantile': min_groups,
    'rank_formula': 'ceil((n_cal+1)*(1-alpha)); if rank>n_cal, q=+infinity and lower bound=-infinity',
    'six_group_best_finite_rank_coverage': 6/7,
    'zero_failures_minimum_independent_decisions_for_two_sided_95_wilson_upper_at_most_alpha': wilson_n,
    'psi_to_MPa': 0.006894757293168,
    'taskbook_ksi_factor': 6.894757,
    'taskbook_unit_factor_ratio': 6.894757 / 0.006894757293168,
    'notes': [
        'The finite-quantile limit applies to a simple one-independent-score-per-calibration-source rank construction, not to all hierarchical algorithms.',
        'Hierarchical exchangeability provides a marginal statement over a randomly drawn new source and a within-source observation, not arbitrary source-conditional validity.',
        'Leave-one-source-out scores from different fitted models require their own validity argument; naive pooling is not the standard split conformal theorem.',
        'Repeating trial subsampling, seeds, or candidate selection does not create independent source units.',
        'FDR control of an eligible set need not survive selecting its minimum-GWP member.',
        'An unconditional simultaneous failure bound with abstention does not imply the same failure rate conditional on issuing a design.',
        'The code 1.645 sigma margin presupposes a strength-distribution model; marginal conformal coverage is not automatically equivalent to production characteristic strength.',
        'For k trial batches, a source needs k distinct eligible mix IDs plus at least one remaining candidate, and enough calibration sources must satisfy the same protocol.'
    ]
}
(ROOT/'results/protocol_math_checks.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(ROOT/'results/protocol_math_checks.json')
