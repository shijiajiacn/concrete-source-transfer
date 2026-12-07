"""Package the editorial revision and verify its frozen numerical evidence."""
from pathlib import Path
import hashlib,json,re,shutil,zipfile
import pymupdf
from markdown_it import MarkdownIt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH

R=Path(__file__).resolve().parents[1]
D=R/'results/revision_r8'
O=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs/SCI_CBM_review_R8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

manifest=json.loads((O/'revision_manifest.json').read_text())
assert manifest['original_protected_tables_unchanged']
assert not manifest['layout_checks']['overfull_cells']
for name in ['reviewer_R8_response_zh.md','CBM_R8_submission_materials.md']:
    shutil.copyfile(R/'paper'/name,O/name)

qa={'new_training':False,'new_statistical_experiments':False,'documents':[],
    'layout_checks':manifest['layout_checks'],'checks':[]}
images=set()
for stem,figures,tables,refs in [('CBM_R8_manuscript',8,6,32),('CBM_R8_supplement',2,31,3)]:
    text=(O/(stem+'.md')).read_text()
    assert '[[' not in text
    body,bib=text.split('## References',1)
    refnums=set(map(int,re.findall(r'^\[(\d+)\]',bib,re.M)))
    assert refnums==set(range(1,refs+1))
    table_numbers=list(map(int,re.findall(r'^\*\*Table S?(\d+)\.',body,re.M)))
    assert table_numbers==list(range(1,tables+1))
    paths=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',text)
    assert len(paths)==figures and all(Path(p).exists() for p in paths)
    images.update(map(Path,paths))
    pdf=pymupdf.open(O/(stem+'.pdf'))
    for page in pdf:
        assert page.get_text().strip() and '\ufffd' not in page.get_text()
        for box in page.get_text('blocks'):
            assert box[0]>=-1 and box[1]>=-1 and box[2]<=page.rect.width+1 and box[3]<=page.rect.height+1
    doc=Document(O/(stem+'.docx'))
    assert doc.styles['Normal'].paragraph_format.alignment==WD_ALIGN_PARAGRAPH.JUSTIFY
    qa['documents'].append(dict(file=stem,pages=len(pdf),figures=figures,tables=tables,references=refs))

def tables(text):
    tokens=MarkdownIt('commonmark').enable('table').parse(text)
    out=[];rows=None;row=None
    for token in tokens:
        if token.type=='table_open':rows=[]
        elif token.type=='tr_open':row=[]
        elif token.type=='inline' and rows is not None:row.append(token.content)
        elif token.type=='tr_close':rows.append(row)
        elif token.type=='table_close':out.append(rows);rows=None
    return out

old=tables((R/'paper/manuscript_reviewer_r7.md').read_text())
new=tables((R/'paper/manuscript_reviewer_r8.md').read_text())
new=[t for t in new if t[0][0]!='Screening quantity']
assert len(old)==len(new)==7
def normalize(cell,sparse=False):
    cell=re.sub(r'\bTable ([3-5])(?=[ab]?\b)',lambda m:'Table '+str(int(m[1])+1),cell)
    return cell.replace('0.0 [0.0, 0.0]','0.0 [—]') if sparse else cell
for a,b in zip(old,new):
    assert [[normalize(c,sparse=('CQR' in row and row[0]=='50')) for c in row] for row in a]==b
qa['original_main_table_values_preserved']=True
qa['reporting_change']='CQR 50 MPa all-age zero-width failure/noncoverage intervals marked —; observed rates and raw outputs preserved.'
csvs=list((R/'results/revision_r7').rglob('*.csv'))
assert all(sha(p)==sha(D/p.relative_to(R/'results/revision_r7')) for p in csvs)
qa['unchanged_evidence_csv_files']=len(csvs)
for n in range(1,9):
    assert sha(R/f'figures/revision_r7/R7_Fig{n}.pdf')==sha(R/f'figures/revision_r8/R8_Fig{n}.pdf')
qa['eight_numerical_figure_plates_unchanged']=True
qa['protected_processed_data_sha256']={p.name:sha(p) for p in (R/'data/processed').glob('primary_*.parquet')}
prior=json.loads((O.parent/'SCI_CBM_review_R7/delivery_qa.json').read_text())['processed_data_sha256']
assert all(qa['protected_processed_data_sha256'][k]==v for k,v in prior.items())

source=(R/'paper/manuscript_reviewer_r8_template.md').read_text()
qa['word_counts']={name:len(source.split(start)[1].split(stop)[0].split()) for name,start,stop in [
    ('abstract','## Abstract','**Keywords'),('introduction','## 1. Introduction','## 2.'),
    ('discussion','## 4. Discussion','## 5.'),('conclusion','## 5. Conclusions','## Data')]}
assert qa['word_counts']['abstract']==180
readable=(O/'CBM_R8_manuscript.md').read_text()
assert '65.50 to 145.29' in readable and '64.97 to 145.26' not in readable
assert '| 50 | CQR | 0.3 [0.0, 0.8] | 0.0 [—] | 0.0 [—] |' in readable
assert '### 3.6.' in readable and '### 4.4. Scope and limitations' in readable
assert source.splitlines()[0].removeprefix('# ') in (O/'CBM_R8_cover_letter.md').read_text()
hl=(O/'CBM_R8_submission_materials.md').read_text().split('## Highlights')[1].split('## Cover')[0]
assert all(len(l[2:])<=85 for l in hl.splitlines() if l.startswith('- '))
assert len(pymupdf.open(O/'CBM_R8_cover_letter.pdf'))==1
qa['checks']=['Numbered tables and references consecutive','PDF bounds and glyphs checked',
    'Word body paragraphs justified','Frozen main-table estimates and figure plates retained',
    'Screening definition table and Table 4/5/6 cross-references synchronized',
    'Sparse CQR interval reporting synchronized in main and supplementary tables',
    'First page, screening definitions, screening results and full-page montages inspected',
    'Cover-letter title and highlights checked']
(O/'delivery_qa.json').write_text(json.dumps(qa,indent=2,ensure_ascii=False))
(D/'editorial_revision_checks.json').write_text(json.dumps(qa,indent=2,ensure_ascii=False))
(O/'README_修订交付说明.md').write_text('''# R8 科学叙事与编辑初读修订

正文 17 页、8 图、6 表、32 条参考文献；补充材料 20 页、31 表、2 图。
一页投稿附信单独提供 PDF、Word 和 Markdown，作者签名信息待实际填写。

本轮根据 Claude 意见重写标题、摘要、引言、讨论、结论与投稿附信。
摘要 180 词，引言 727 词。主线为来源迁移、校准强度余量及候选配合比筛选。
新增三类筛选指标说明表；其后主文表格和引用顺延。保留两端对齐与三线表。
原始数据、冻结预测、主文已有表格的点估计及 8 张数值图保持不变。
CQR 在 50 MPa 下稀少接受事件的零宽区间用 — 标记，保留观察值及原始输出。

reviewer_R8_response_zh.md 说明哪些意见已落实、哪些判断需纠正、哪些需要新增实证。
本压缩包为增量存档，复算仍依赖工作区内历史数据与冻结预测。Markdown 使用相对图片路径。
''')
(R/'paper/LATEST_REVIEW_REVISION.md').write_text(f'''# Latest completed review revision: R8

Delivery directory: {O}

Request: evaluate Claude's critique with emphasis on scientific writing and editorial screening.
Critique: /home/jt/.codex/attachments/53f125e5-dd14-4090-8d48-d10acf841e85/已粘贴的文本.txt

Title: Calibrating concrete strength lower bounds for mixture screening at unseen sources
Manuscript: 17 pages, 8 figures, 6 tables, 32 references. Supplement: 20 pages, 31 tables, 2 figures.
Abstract: 180 words. Introduction: 727 words. One-page cover letter included.

Reframed the paper around the strength margin needed for source transfer and its trial-candidate consequences.
Highlighted similar-error/different-calibration results; interpreted common-margin curves without an efficiency claim.
Removed speculative physical attribution and unsupported cost/carbon outlook; consolidated scope in Section 4.4.
Added screening outcome definitions as Table 3; prior Tables 3/4/5 become 4/5/6.
Marked tiny-sample CQR zero-width intervals as — while retaining observed rates and raw evidence.

No new training or statistical experiments. Existing main-table estimates, 8 numerical plates and processed data unchanged.
New analytical suggestions are assessed in reviewer_R8_response_zh.md, not claimed completed.
Official CBM policy pages returned 403; no special ML exclusion policy has been asserted.
Public repository access and author declarations require their actual records, as in prior versions.

Sources: paper/manuscript_reviewer_r8_template.md; tools/build_revision_r8.py, typeset_revision_r8.py, package_revision_r8.py.
Earlier R7 and prior deliveries remain intact.
''')
archive=O/'CBM_R8_revision_and_evidence.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in O.iterdir():
        if p.is_file() and p.suffix in ['.pdf','.docx','.md','.json','.png']:
            if p.suffix=='.md':
                s=p.read_text()
                for im in images:s=s.replace(']('+str(im)+')',']('+im.name+')')
                z.writestr(p.name,s)
            else:z.write(p,p.name)
    for p in D.rglob('*'):
        if p.is_file():z.write(p,'evidence/revision_r8/'+str(p.relative_to(D)))
    for pattern in ['*revision_r8*.py']:
        for p in (R/'tools').glob(pattern):z.write(p,'code/'+p.name)
    for p in (R/'paper').glob('*r8*.md'):z.write(p,'code/'+p.name)
    for p in (R/'figures/revision_r8').glob('*.pdf'):z.write(p,'figures_vector/'+p.name)
    z.write(R/'paper/LATEST_REVIEW_REVISION.md','LATEST_REVIEW_REVISION.md')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
(O/'package_sha256.txt').write_text(sha(archive)+'  '+archive.name+'\n')
print(json.dumps(qa,indent=2,ensure_ascii=False))
print('ZIP MB',round(archive.stat().st_size/1e6,1))
