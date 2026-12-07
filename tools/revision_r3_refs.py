from pathlib import Path
import re,json
R=Path(__file__).resolve().parents[1];refs=json.loads((R/'results/revision_r2/verified_bibliography.json').read_text());abbr={'Construction and Building Materials':'Constr. Build. Mater.','Cement and Concrete Research':'Cem. Concr. Res.','Scientific Reports':'Sci. Rep.','Journal of the American Statistical Association':'J. Am. Stat. Assoc.','The Annals of Statistics':'Ann. Stat.','Applied Soft Computing':'Appl. Soft Comput.','Expert Systems with Applications':'Expert Syst. Appl.','Journal of the Royal Statistical Society Series B: Statistical Methodology':'J. R. Stat. Soc. B','Journal of Machine Learning Research':'J. Mach. Learn. Res.','Advances in Neural Information Processing Systems':'Adv. Neural Inf. Process. Syst.','Foundations and Trends® in Machine Learning':'Found. Trends Mach. Learn.','Innovative Infrastructure Solutions':'Innov. Infrastruct. Solut.','Information and Inference: A Journal of the IMA':'Inf. Inference'}
def initial(s):
 if re.fullmatch(r'[A-Z.\-]+',s):return s
 return ''.join(w[0]+'.' for w in re.split(r'[\s\-]+',s) if w)
for key,v in refs.items():
 s=v['text'];m=re.match(r'(.*?) \((\d{4})\)\. (.*)',s)
 if m:
  names=m[1].split(', ');aa=[]
  if len(names)%2==0:aa=[initial(names[i+1])+' '+names[i] for i in range(0,len(names),2)]
  elif names[-1]=='et al.':aa=[initial(names[1])+' '+names[0],'et al.']
  else:raise ValueError(names)
  s=', '.join(aa)+'. '+m[3]+' ('+m[2]+').'
 for a,b in abbr.items():s=s.replace(a,b)
 v['text']=s
refs.update({
 'UCIData':{'text':'I.-C. Yeh. Concrete Compressive Strength [dataset]. UCI Machine Learning Repository (1998).','url':'https://doi.org/10.24432/C5PK67'},
 'LiuData2025':{'text':'W. Liu, H. Mo, C.K. Lee. A global dataset of SCM-blended concrete and its properties [dataset], version 2. Mendeley Data (2025).','url':'https://doi.org/10.17632/npwgdyy4np.2'},
 'Sustainable2026':{'text':'Meta Research. SustainableConcrete / BOxCrete [software and data repository], revision 108811e842afcd1782c16eccb55eaf034942f7dd (2026).','url':'https://github.com/facebookresearch/SustainableConcrete/tree/108811e842afcd1782c16eccb55eaf034942f7dd'},
 'Eurocode2025':{'text':'A. Pérez Caldentey. EN 1992: Eurocode 2—Design of concrete structures. The Second Generation Eurocodes: Key Changes and Benefits through Design Examples, online workshop, 3–5 June 2025, reference-age presentation. European Commission Joint Research Centre (2025).','url':'https://eurocodes.jrc.ec.europa.eu/sites/default/files/2025-08/2025_2G-Eurocodes-Workshop_EN1992_Final_website.pdf'}
})
(R/'results/revision_r3/verified_bibliography.json').write_text(json.dumps(refs,ensure_ascii=False,indent=2))
