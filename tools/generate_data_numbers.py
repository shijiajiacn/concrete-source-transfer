"""Generate data-only manuscript macros from audited result records."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
a=json.loads((ROOT/'results/p2_audit_summary.json').read_text())
v=json.loads((ROOT/'results/p2_validation.json').read_text())
macros={'PrimaryRecords':a['primary_rows_after_duplicate_mean'],
        'PrimaryMixGroups':v['unique_primary_mixes'],
        'PrimarySourceBlocks':a['primary_source_blocks'],
        'EvaluationSourceBlocks':a['evaluation_source_blocks'],
        'CommonBudgetSources':a['candidate_pool_source_counts_by_k']['10']}
text='% Generated from results/p2_audit_summary.json and p2_validation.json\n'
text+=''.join('\\newcommand{\\'+name+'}{'+str(value)+'}\n' for name,value in macros.items())
(ROOT/'paper/auto_numbers.tex').write_text(text)
