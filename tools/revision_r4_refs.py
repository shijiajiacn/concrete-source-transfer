from pathlib import Path
import json
R=Path(__file__).resolve().parents[1];D=R/'results/revision_r4';refs=json.loads((R/'results/revision_r3/verified_bibliography.json').read_text())
for v in refs.values():v['text']=v['text'].replace('et al..','et al.')
j=json.loads((D/'references/Aldosari2026_crossref.json').read_text());assert not j.get('volume') and not j.get('article-number')
refs['Aldosari2026']['text']=refs['Aldosari2026']['text'].replace('Advance online publication.','Published online 24 September 2026.').replace(' (2026).','')
refs.update({'EN1992':{'text':'British Standards Institution, BS EN 1992-1-1:2023, Eurocode 2: Design of concrete structures—Part 1-1: General rules and rules for buildings, bridges and civil engineering structures, BSI, London, 2023.','url':'https://doi.org/10.3403/30430557'},'EN206':{'text':'British Standards Institution, BS EN 206:2013+A2:2021, Concrete: Specification, performance, production and conformity, BSI, London, 2021.','url':'https://landingpage.bsigroup.com/LandingPage/Standard?UPI=000000000030407978'}})
(D/'verified_bibliography.json').write_text(json.dumps(refs,ensure_ascii=False,indent=2))
(D/'reference_verification_notes.md').write_text('''# R4 reference checks (2026-11-21)

Aldosari2026: Nature search result and Crossref record identify publication on 2026-09-24; Crossref still supplies no volume/issue/article number. Retained an explicit online-publication citation plus DOI, without fabricating pagination. Full Crossref response archived alongside this note.

EN 1992-1-1:2023: official BSI catalogue DOI 10.3403/30430557 and authorized ANSI-hosted BSI preview verify title and edition. The preview does not include the full material-strength clause. The 5%/reference-age explanation remains attributed to JRC's official presentation; the standards are cited for design/conformity scope, not a claimed full-text clause audit. BS EN 206:2013+A2:2021 title and edition checked at BSI.

Barber2021: original-author PDF https://stat.cmu.edu/~ryantibs/papers/jackknife.pdf, Theorems 1 and 4. Jackknife+ bound 1-2alpha; K-fold CV+ includes a finite-sample correction. No 90% or 95% theorem is asserted for the empirical source-fold signed-score adaptation.

All reference hyperlinks in R4 display their actual DOI/URL. Earlier 'Publisher link' labels had real targets, not missing URLs; removing generic labels makes that information visible in PDF. No DOI has been invented for the new study archive.
''')
