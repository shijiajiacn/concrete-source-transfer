"""Check candidate-factor units/completeness; do not calculate unapproved mix GWP."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1]
f=yaml.safe_load((ROOT/'configs/emission_factors.yaml').read_text())
d=yaml.safe_load((ROOT/'configs/densities.yaml').read_text())
x=pd.read_parquet(ROOT/'data/processed/primary_features.parquet')
checks={}
for material,factor in f['base'].items():
    if factor.get('original_unit')=='kgCO2e/t':
        assert abs(factor['value']-factor['original_value']/1000)<1e-12
    count=int(x[material].fillna(0).ne(0).sum())
    assert not(count and factor['value'] is None),f'Missing factor for {material}'
    checks[material]={'nonzero_primary_records':count,'candidate_factor_available':factor['value'] is not None}
assert f['author_approved'] is False
result={'status':'candidate_inventory_checked_for_review_not_author_approved',
        'unit_conversion_checks':'passed','ingredient_completeness_checks':checks,
        'all_nonzero_primary_ingredients_have_candidate_factors':True,
        'gb51366_original_pdf_evidence_pages':{'cement_and_aggregates':43,'water':45},
        'mpa_2025_pdf_evidence_pages':{'cement':2,'additions_and_allocation_notes':3},
        'regional_and_allocation_consistency':'mixed-region reference inventory; scenario comparison required',
        'reported_boxcrete_gwp_validation':'not_assessed_units_boundary_unverified',
        'mix_gwp_computed':False,'factors':f,'densities':d}
(ROOT/'results/p2_assumptions.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print('Candidate assumptions validated; no mix GWP calculated.')
