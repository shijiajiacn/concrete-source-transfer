from pathlib import Path
R=Path(__file__).resolve().parents[1];O=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs/SCI_CBM_review_R1');F=R/'figures/revision_r1_supp';F.mkdir(exist_ok=True)
p=R/'tools/render_extended_paper_figures.py';s=p.read_text().replace("D=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs/SCI_illustrated')",f'D=Path({str(O)!r})').replace("FD=R/'figures/illustrated'",f'FD=Path({str(F)!r})')
for a,b in [('Source-rank CP (XGB)','OPS CP-XGB'),('Source-rank XGB','OPS CP-XGB'),('Normalized source-rank CP','Normalized OPS CP'),('Normalized source-rank','Normalized OPS'),('Source-rank − pooled','OPS − pooled'),('Random-row CP (XGB)','Random CP-XGB'),('Pooled source-held CP (XGB)','Pooled CP-XGB'),('Source-held CQR','CQR'),('same order as Figure 4','same order as Figure S3')]:s=s.replace(a,b)
ns={'__file__':str(p),'__name__':'r1_supp_figures'};exec(compile(s,str(p),'exec'),ns);ns['main']()
