"""Package the R9 submission files and the data/code deposit draft into the project folder.

Writes only new folders (07_投稿文件_R10, 08_数据代码存放包_R10); R8 and R9 deliverables are untouched.
"""
from pathlib import Path
import hashlib, json, shutil, sys, zipfile

R = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1])            # built outputs (SCI_CBM_review_R10)
DRIVE = Path(sys.argv[2])          # project folder
SUB = DRIVE / '07_投稿文件_R10'; DEP = DRIVE / '08_数据代码存放包_R10'
for d in (SUB, DEP): d.mkdir(exist_ok=True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------- submission folder ----------
files = []
for stem in ['CBM_R10_manuscript', 'CBM_R10_supplement', 'CBM_R10_cover_letter', 'CBM_R10_highlights']:
    for ext in ['pdf', 'docx', 'md']:
        files.append(SRC / f'{stem}.{ext}')
files += [SRC / 'CBM_R10_graphical_abstract.pdf', SRC / 'CBM_R10_graphical_abstract.png', SRC / 'revision_manifest.json',
          R / 'paper/CBM_R10_submission_materials.md', R / 'paper/reviewer_R10_response_zh.md', R / 'paper/reviewer_R9_response_zh.md']
for f in files: shutil.copyfile(f, SUB / f.name)
hl = [l[2:] for l in (R / 'paper/CBM_R10_highlights.md').read_text(encoding='utf-8').splitlines() if l.startswith('- ')]
(SUB / 'Highlights.txt').write_text('\n'.join(hl) + '\n', encoding='utf-8', newline='\n')
FIG = SUB / 'figures'; FIG.mkdir(exist_ok=True)
names = {f'R9_Fig{i}': f'Figure{i}' for i in range(1, 7)} | {'R9_Fig8': 'Figure7', 'R9_Fig9': 'Figure8', 'R9_FigS1': 'FigureS1', 'R9_Fig7': 'FigureS2', 'R9_FigS2': 'FigureS3', 'R9_FigS3': 'FigureS4', 'R9_Graphical_Abstract': 'Graphical_abstract'}
for stem, out in names.items():
    for ext in ['pdf', 'png']:
        shutil.copyfile(R / 'figures/revision_r9' / f'{stem}.{ext}', FIG / f'{out}.{ext}')
zp = SUB / 'CBM_R10_submission_package.zip'
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(SUB.rglob('*')):
        if p.is_file() and p != zp: z.write(p, p.relative_to(SUB))
(SUB / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(SUB).as_posix()}\n' for p in sorted(SUB.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS.txt'), encoding='utf-8', newline='\n')

# ---------- deposit draft ----------
include = ['src', 'tools', 'configs', 'env/requirements.lock.txt',
           'data/processed/primary_audited.parquet', 'data/processed/primary_features.parquet',
           'data/processed/primary_labels.parquet', 'data/processed/audit_report.md',
           'data/raw/D1', 'data/raw/D2', 'data/raw/D3',
           'results/revision_r2/controlled', 'results/revision_r8', 'results/revision_r9', 'results/revision_r10',
           'paper/manuscript_r10.md', 'paper/supplement_r10.md']
readme = """# Reproducibility package: Calibrating strength margins for trial-mixture screening at unseen concrete sources

Status: prepared for deposit; NOT yet released. Insert the repository DOI in the manuscript after deposit.

## Contents
- `src/`, `tools/`, `configs/`, `env/requirements.lock.txt`: analysis code, build scripts and the pinned environment.
  R9 analyses: `tools/revision_r9_frozen.py` (equal-acceptance risk, recall, source-level coverage, matched source count,
  variance components, error attribution), `tools/revision_r9_cpu.py` and `tools/revision_r9_cylinder.py` (CPU XGBoost refits:
  full controlled design and cylinder-equivalent-only design), `tools/revision_r9_cylinder_summary.py`, `tools/revision_r9_tables.py`,
  `tools/render_revision_r9.py` (figures) and `tools/build_revision_r9.py` (documents). R10: `tools/revision_r10_select.py`
  (operating level tuned to a failure tolerance on calibration data only), `tools/revision_r10_tables.py` and `tools/build_revision_r10.py`.
- `data/processed/`: the audited primary archive (2,735 records) with features and labels.
- `data/raw/D1–D3/`: upstream files for the three primary datasets, redistributed under their own licences.
- `results/revision_r2/controlled/`: controlled partitions (`plan.json`) and frozen XGBoost predictions (`xgb.parquet`, roles A = represented calibration, B = excluded calibration, T = test).
- `results/revision_r8/`, `results/revision_r9/`, `results/revision_r10/`: analysis outputs used in the manuscript, with logs and protocol files.

## Upstream data and licences
- D1, UCI Concrete Compressive Strength data: CC BY 4.0.
- D2, literature compilation on Mendeley Data: CC BY 4.0.
- D3, SustainableConcrete (BOxCrete) repository: MIT (licence file included).
Attribution to the original datasets must be retained. No new licence is assigned to third-party data. Raw files of datasets
D4–D6, which are not part of the primary archive, are excluded because their redistribution terms were not verified.
The full experiment archive (about 1.3 GB, including all primary-benchmark predictions) is kept by the authors and is not part of this package.

## Reproducing the R9 and R10 analyses
Run from `tools/` with the pinned environment and `python -X utf8`:
1. `revision_r9_frozen.py` (frozen predictions; about 2 minutes on CPU)
2. `revision_r9_cylinder.py`, then `revision_r9_cylinder_summary.py` (CPU refits)
3. `revision_r10_select.py` (about 1 minute on CPU)
4. `revision_r9_tables.py`, `revision_r10_tables.py`, `render_revision_r9.py`, `build_revision_r10.py` (set the environment variable `CONCRETE_OUT` to an output folder)
The CPU refits reproduce the GPU controlled gap within 0.11 percentage points; individual predictions differ by up to about 5 MPa.
"""
dz = DEP / 'concrete_source_transfer_reproducibility_R10.zip'
with zipfile.ZipFile(dz, 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('README_DEPOSIT.md', readme)
    for rel in include:
        p = R / rel
        for f in ([p] if p.is_file() else sorted(x for x in p.rglob('*') if x.is_file())):
            if '__pycache__' in f.parts or f.name == 'prepare_claude_handoff.py': continue
            z.write(f, f.relative_to(R).as_posix())
(DEP / 'README_DEPOSIT.md').write_text(readme, encoding='utf-8', newline='\n')
(DEP / 'SHA256SUMS.txt').write_text(f'{sha(dz)}  {dz.name}\n', encoding='utf-8', newline='\n')
print(json.dumps({'submission_files': sum(1 for p in SUB.rglob('*') if p.is_file()), 'submission_zip_MB': round(zp.stat().st_size / 1e6, 1),
                  'deposit_zip_MB': round(dz.stat().st_size / 1e6, 1)}, ensure_ascii=False))
