"""Harmonize and audit sources without training or comparing predictive performance."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from zipfile import ZipFile

import numpy as np
import openpyxl
import pandas as pd
from scipy.spatial import cKDTree
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / 'data/processed'
PROCESSED.mkdir(parents=True, exist_ok=True)
MASS = ['cement','slag','fly_ash','silica_fume','other_scm','water','sp','coarse_agg','fine_agg','accelerator']
PSI_MPA = 0.006894757293168


def canonical_ref(text):
    text = str(text or '').strip()
    match = re.search(r'10\.\d{4,9}/[^\s]+', text, flags=re.I)
    if match:
        return 'doi:' + match.group().rstrip('.,;').lower()
    if text.startswith('http'):
        u=urlsplit(text)
        return 'url:' + u.netloc.lower().removeprefix('www.') + u.path.rstrip('/')
    return None


def number(x):
    try: return float(x) if x is not None and str(x).strip() else np.nan
    except (ValueError,TypeError): return np.nan


def base(dataset, row_id, source, raw_mix, units=True):
    return dict(dataset_id=dataset, record_id=f'{dataset}:{row_id}', raw_mix_id=str(raw_mix),
                source_original=source, source_id=source, specimen='unknown',
                strength_scale='unknown', units_verified=units, synthetic=False,
                age_d=np.nan, temperature_c=np.nan, reference=None,
                strength_mpa=np.nan, reported_strength=np.nan,
                **{m:np.nan for m in MASS})


def structural_zeros(r, keys):
    # Only ingredients absent from the source's explicitly defined ingredient system.
    for key in keys:r[key]=0.0


def load_d1():
    with ZipFile(ROOT/'data/raw/D1/uci_concrete.zip') as z:
        name=next(n for n in z.namelist() if n.lower().endswith('.xls'))
        data=pd.read_excel(z.open(name),engine='xlrd')
    out=[]
    for idx,vals in enumerate(data.itertuples(index=False,name=None),start=2):
        r=base('D1',idx,'dataset:D1',f'row{idx}')
        for k,v in zip(['cement','slag','fly_ash','water','sp','coarse_agg','fine_agg','age_d','strength_mpa'],vals):r[k]=number(v)
        structural_zeros(r,['silica_fume','other_scm','accelerator'])
        r['reported_strength']=r['strength_mpa']
        r['strength_scale']='published_UCI_MPa_geometry_unverified'
        out.append(r)
    return out


def load_d2():
    w=openpyxl.load_workbook(ROOT/'data/raw/D2/SCM-based concrete.xlsx',data_only=True)
    s=w.active
    refs={}
    for merged in s.merged_cells.ranges:
        if merged.min_col==25:
            text=s.cell(merged.min_row,25).value
            for row in range(merged.min_row,merged.max_row+1):refs[row]=text
    out=[]; repairs=[]
    for row in range(2,s.max_row+1):
        mix=s.cell(row,1).value
        if mix is None:continue
        text=s.cell(row,25).value or refs.get(row)
        ref=canonical_ref(text)
        match=re.match(r'^R\d+',str(mix))
        source=ref or ('D2:'+match.group() if match else 'unresolved:D2:'+str(row))
        r=base('D2',row,source,mix)
        for key,col in {'cement':2,'water':3,'coarse_agg':4,'fine_agg':5,'fly_ash':6,'silica_fume':7,'slag':8,'sp':9,'strength_mpa':10}.items():r[key]=number(s.cell(row,col).value)
        structural_zeros(r,['other_scm','accelerator'])
        r.update(age_d=28.0,specimen='cylinder_equivalent_published',
                 strength_scale='published_cylinder_equivalent_MPa',reference=text,
                 reported_strength=r['strength_mpa'])
        if not match:
            repairs.append(dict(record_id=r['record_id'],raw_mix_id=str(mix),
                                assigned_source=source,evidence='explicit merged Reference cell',reference=text))
        out.append(r)
    (ROOT/'results/p2_source_repairs.json').write_text(json.dumps(repairs,ensure_ascii=False,indent=2)+'\n')
    return out


def load_d3():
    data=pd.read_csv(ROOT/'data/raw/D3/boxcrete_data.csv')
    out=[]
    for idx,row in data.iterrows():
        source='D3:material:'+str(int(row['Material Source']))
        r=base('D3',idx+2,source,row['Mix Name'])
        for k,col in {'cement':'Cement (kg/m3)','slag':'Slag (kg/m3)','fly_ash':'Fly Ash (kg/m3)',
          'water':'Water (kg/m3)','sp':'HRWR (kg/m3)','coarse_agg':'Coarse Aggregates (kg/m3)',
          'fine_agg':'Fine Aggregate (kg/m3)','age_d':'Time','temperature_c':'Temp (C)'}.items():r[k]=number(row[col])
        structural_zeros(r,['silica_fume','other_scm','accelerator'])
        r['reported_strength']=number(row['Strength (Mean)'])
        r['strength_mpa']=r['reported_strength']*PSI_MPA
        r['strength_scale']='published_BOxCrete_psi_converted_MPa_geometry_unverified'
        r['reported_gwp']=number(row['GWP'])
        out.append(r)
    return out


def load_d4():
    data=pd.read_excel(ROOT/'data/raw/D4/Pavement_Concrete_Compressive_Strength_Dataset.xlsx')
    out=[]
    for idx,row in data.iterrows():
        r=base('D4',idx+2,'dataset:D4',f'row{idx+2}')
        for k,col in {'cement':'Cement_(kg/m³)','water':'Water_(kg/m³)','slag':'Slag_(kg/m³)',
                     'fly_ash':'Fly_Ash_(kg/m³)','coarse_agg':'Coarse_Aggregate_(kg/m³)',
                     'fine_agg':'Fine_Aggregate_(kg/m³)','age_d':'Age_(days)',
                     'strength_mpa':'Compressive_Strength_(MPa)'}.items():r[k]=number(row[col])
        structural_zeros(r,['other_scm','accelerator'])
        r['reported_strength']=r['strength_mpa']
        r['strength_scale']='reported_MPa_geometry_unverified'
        out.append(r)
    return out


def load_d5():
    data=pd.read_excel(ROOT/'data/raw/D5/混凝土抗压强度与坍落度.xlsx',sheet_name='抗压强度')
    out=[]
    for idx,row in data.iterrows():
        r=base('D5',idx+2,'dataset:D5',f'row{idx+2}',units=False)
        for k,col in {'cement':'Cement','water':'Water','fly_ash':'Fly_Ash',
          'silica_fume':'Silica_Fume','sp':'Water_reducing_Admixture',
          'accelerator':'Accelerating_Agent','fine_agg':'Fine_Aggregates',
          'coarse_agg':'Coarse_Aggregates','age_d':'Time','strength_mpa':'Strength'}.items():r[k]=number(row[col])
        structural_zeros(r,['slag','other_scm'])
        r['reported_strength']=r['strength_mpa']
        r['strength_scale']='assumed_MPa_ledger_units_and_geometry_unverified'
        out.append(r)
    return out


def load_d6():
    w=openpyxl.load_workbook(ROOT/'data/raw/D6/DataSet.xlsx',data_only=True)
    out=[]
    for s in w:
        synth=s.title.strip().lower()=='synthetic'
        for row in range(3,s.max_row+1):
            offset=0 if synth else 1
            cement=number(s.cell(row,1+offset).value)
            if not np.isfinite(cement):continue
            ref=None if synth else str(s.cell(row,1).value or '').strip()
            source=canonical_ref(ref) or ('synthetic:D6' if synth else 'unresolved:D6:'+str(row))
            r=base('D6',s.title.strip()+':'+str(row),source,f'row{row}')
            r.update(cement=cement,w_b_reported=number(s.cell(row,2+offset).value),
                glass_powder_pct=number(s.cell(row,3+offset).value),
                biomass_fly_ash_pct=number(s.cell(row,4+offset).value),
                rubber_pct=number(s.cell(row,5+offset).value),
                sp_pct=number(s.cell(row,6+offset).value),synthetic=synth,reference=ref,
                strength_mpa=number(s.cell(row,8+offset).value),
                strength_scale='reported_MPa_age_and_geometry_unverified')
            r['reported_strength']=r['strength_mpa']
            r['reported_gwp']=number(s.cell(row,11+offset).value)
            out.append(r)
    return out


class Union:
    def __init__(self,items):self.parent={x:x for x in items}
    def find(self,x):
        if self.parent[x]!=x:self.parent[x]=self.find(self.parent[x])
        return self.parent[x]
    def merge(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parent[max(a,b)]=min(a,b)


def digest(values):
    return hashlib.sha256('|'.join('NA' if pd.isna(v) else f'{float(v):.6f}' for v in values).encode()).hexdigest()[:20]


def main():
    protocol=yaml.safe_load((ROOT/'configs/data_protocol.yaml').read_text())
    df=pd.DataFrame(load_d1()+load_d2()+load_d3()+load_d4()+load_d5()+load_d6())
    assert df['record_id'].is_unique
    df['binder']=df[['cement','slag','fly_ash','silica_fume','other_scm']].sum(axis=1,min_count=5)
    df['w_b']=df['water']/df['binder']
    df['scm_frac']=(df['slag']+df['fly_ash']+df['silica_fume']+df['other_scm'])/df['binder']
    df['agg_binder']=(df['coarse_agg']+df['fine_agg'])/df['binder']
    df['total_mass']=df[MASS].sum(axis=1,min_count=len(MASS))
    df['available_mass_sum']=df[MASS].sum(axis=1,min_count=1)
    densities=yaml.safe_load((ROOT/'configs/densities.yaml').read_text())['values']
    volumes={}
    for material in MASS:
        density=densities[material]
        volumes[material]=df[material]/density if density else pd.Series(np.where(df[material].eq(0),0,np.nan),index=df.index)
    paste=['cement','slag','fly_ash','silica_fume','other_scm','water','sp','accelerator']
    df['paste_vol']=pd.DataFrame({m:volumes[m] for m in paste}).sum(axis=1,min_count=len(paste))
    df['paste_vol_basis']='nominal_densities_not_measured'
    df['complete_masses']=df[MASS].notna().all(axis=1)
    df['qc_nonpositive_strength']=df['strength_mpa'].notna()&(df['strength_mpa']<=0)
    df['qc_missing_strength']=df['strength_mpa'].isna()
    df['qc_mass']=df['total_mass'].notna()&~df['total_mass'].between(*protocol['mass_range_kg_m3'])
    df['qc_w_b']=df['w_b'].notna()&~df['w_b'].between(*protocol['water_binder_range'])
    df['qc_negative_ingredient']=(df[MASS]<0).any(axis=1)
    df['scope_mortar']=df['coarse_agg'].eq(0)
    df['scope_age_unknown']=df['age_d'].isna()
    df['scope_units_unverified']=~df['units_verified']
    df['qc_pass']=~df[['qc_nonpositive_strength','qc_missing_strength','qc_mass','qc_w_b','qc_negative_ingredient']].any(axis=1)
    df['primary_eligible']=df['dataset_id'].isin(protocol['primary_dataset_ids'])&df['qc_pass']&df['complete_masses']&~df['scope_mortar']&~df['scope_age_unknown']&df['units_verified']&~df['synthetic']&~df['source_id'].str.startswith('unresolved:')
    df['mix_id']=['mix:'+digest(v) for v in df[MASS].itertuples(index=False,name=None)]
    df['exact_recipe_id']=df['mix_id']
    # Missing material vectors are not evidence for linking two records.
    incomplete=~df['complete_masses']
    df.loc[incomplete,'mix_id']=df.loc[incomplete].apply(lambda r:'incomplete:'+r['dataset_id']+':'+r['mix_id'],axis=1)
    sources=Union(df['source_id'].unique())
    links=[]
    comparable=df[df['complete_masses']&df['units_verified']&~df['synthetic']]
    indices=comparable.index.to_numpy()
    tree=cKDTree(comparable[MASS].to_numpy())
    for a,b in sorted(tree.query_pairs(protocol['mass_match_tolerance_kg_m3'],p=np.inf)):
        ia,ib=indices[a],indices[b]
        ra,rb=df.loc[ia],df.loc[ib]
        if ra['dataset_id']==rb['dataset_id']:continue
        sources.merge(ra['source_id'],rb['source_id'])
        links.append(dict(record_a=ra['record_id'],record_b=rb['record_id'],
                         source_a=ra['source_id'],source_b=rb['source_id'],
                         max_mass_difference=float(np.max(np.abs(ra[MASS].to_numpy(float)-rb[MASS].to_numpy(float))))))
    df['source_block']=df['source_id'].map(sources.find)
    # Tolerance links also share a mix group, preventing cross-dataset age leakage.
    mixes=Union(df['mix_id'].unique())
    by_record=df.set_index('record_id')['mix_id'].to_dict()
    for link in links:mixes.merge(by_record[link['record_a']],by_record[link['record_b']])
    df['mix_id']=df['mix_id'].map(mixes.find)
    df['duplicate_key']=[hashlib.sha256(f"{s}|{m}|{a}|{t}|{sc}".encode()).hexdigest()[:24]
        for s,m,a,t,sc in df[['source_block','exact_recipe_id','age_d','temperature_c','strength_scale']].itertuples(index=False,name=None)]
    df['duplicate_n']=df.groupby('duplicate_key')['record_id'].transform('size')
    # Retain row-level lineage and QC flags, even for exclusions and synthetic data.
    df.to_parquet(PROCESSED/'all_records_audited.parquet',index=False)
    primary=df[df['primary_eligible']].copy()
    aggregated=[]
    for key,g in primary.groupby('duplicate_key',sort=True):
        r=g.iloc[0].to_dict()
        r['record_id']='aggregate:'+key
        r['origin_record_ids']='|'.join(g['record_id'])
        r['origin_datasets']='|'.join(sorted(g['dataset_id'].unique()))
        r['duplicate_n']=len(g)
        r['strength_mpa']=g['strength_mpa'].mean()
        aggregated.append(r)
    clean=pd.DataFrame(aggregated)
    source_n=clean.groupby('source_block')['mix_id'].nunique()
    clean['source_unique_mixes']=clean['source_block'].map(source_n)
    clean['train_only_source']=clean['source_unique_mixes']<protocol['source_min_raw_mixes']
    # Small sources retain their original IDs; train-only pool is an eligibility flag,
    # never a newly invented independent exchangeable source.
    clean['pool_label']=np.where(clean['train_only_source'],'small_sources',clean['source_block'])
    label_cols=['record_id','source_block','mix_id','strength_mpa','reported_strength']
    clean[label_cols].to_parquet(PROCESSED/'primary_labels.parquet',index=False)
    clean.drop(columns=['strength_mpa','reported_strength','reported_gwp'],errors='ignore').to_parquet(PROCESSED/'primary_features.parquet',index=False)
    clean.to_parquet(PROCESSED/'primary_audited.parquet',index=False)
    synthetic=df[df['synthetic']].copy(); synthetic.to_parquet(PROCESSED/'synthetic_excluded.parquet',index=False)
    flags=[c for c in df if c.startswith('qc_') and c!='qc_pass']+['scope_mortar','scope_age_unknown','scope_units_unverified']
    rows=[]
    for (dataset,source),g in df[~df['synthetic']].groupby(['dataset_id','source_id']):
        rows.append(dict(dataset_id=dataset,source_id=source,raw_rows=len(g),primary_eligible_rows=int(g['primary_eligible'].sum()),**{c:int(g[c].sum()) for c in flags}))
    pd.DataFrame(rows).to_csv(ROOT/'results/p2_source_audit.csv',index=False)
    source_table=clean.groupby('source_block').agg(rows=('record_id','size'),unique_mixes=('mix_id','nunique'),datasets=('origin_datasets',lambda x:'|'.join(sorted(set(x)))),age28_rows=('age_d',lambda x:int(x.eq(28).sum()))).reset_index()
    unique28=clean[clean['age_d'].eq(28)].groupby('source_block')['mix_id'].nunique()
    source_table['age28_unique_mixes']=source_table['source_block'].map(unique28).fillna(0).astype(int)
    source_table['evaluation_eligible']=source_table['unique_mixes']>=protocol['source_min_raw_mixes']
    for k in protocol['trial_budgets']:source_table[f'candidate_pool_can_support_k{k}']=source_table['age28_unique_mixes']>=k+1
    source_table.to_csv(ROOT/'results/p2_source_sizes.csv',index=False)
    summary={'raw_rows_all':len(df),'raw_rows_observed':int((~df['synthetic']).sum()),'synthetic_rows_excluded':len(synthetic),
      'raw_observed_by_dataset':df[~df['synthetic']].groupby('dataset_id').size().to_dict(),
      'primary_eligible_before_merge':len(primary),'primary_rows_after_duplicate_mean':len(clean),
      'duplicates_collapsed':len(primary)-len(clean),'primary_rows_by_dataset':clean.groupby('dataset_id').size().to_dict(),
      'primary_source_blocks':int(clean['source_block'].nunique()),'evaluation_source_blocks':int(source_table['evaluation_eligible'].sum()),
      'train_only_source_blocks':int((~source_table['evaluation_eligible']).sum()),
      'tolerance_linked_cross_dataset_row_pairs':len(links),'qc_and_scope_counts':{c:int(df[c].sum()) for c in flags},
      'candidate_pool_source_counts_by_k':{str(k):int((source_table['evaluation_eligible']&source_table[f'candidate_pool_can_support_k{k}']).sum()) for k in protocol['trial_budgets']},
      'note':'Data audit only. No fitting, calibration, test performance, or GWP optimization was run.'}
    (ROOT/'results/p2_audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (ROOT/'results/p2_cross_dataset_links.json').write_text(json.dumps(links,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
