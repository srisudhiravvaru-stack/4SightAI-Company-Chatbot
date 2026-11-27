import json, re, sys
from pathlib import Path
import pymupdf as fitz
src, out = Path(sys.argv[1]), Path(sys.argv[2])
meta = {
"19720026079.pdf":("Liquid Propellant Rocket Combustion Instability","combustion_fundamentals",1972),
"19740023268.pdf":("Analysis of Combustion Instability in Liquid Propellant Engines With or Without Acoustic Cavities","acoustic_cavities",1974),
"19940018573.pdf":("Development of a Computational Testbed for Numerical Simulation of Combustion Instability","computational_simulation",1994),
"20040085915.pdf":("On Nonlinear Combustion Instability in Liquid Propellant Rocket Motors","nonlinear_instability",2004),
"20150016318.pdf":("Assessing Spontaneous Combustion Instability With Nonlinear Time Series Analysis","time_series_analysis",2015),
"20160008013.pdf":("Advanced Booster Liquid Engine Combustion Stability","engine_stability_testing",2016),
"20170000439.pdf":("Techniques for Liquid Rocket Combustion Spontaneous Stability and Rough Combustion Assessments","stability_assessment",2017)}
MAX, OVERLAP = 4500, 600
def clean(s):
 s=s.replace("\x00"," ")
 s=re.sub(r"[ \t]+"," ",s)
 s=re.sub(r"\n{3,}","\n\n",s)
 return s.strip()
def split(s):
 start=0
 while start<len(s):
  end=min(start+MAX,len(s))
  if end<len(s):
   b=max(s.rfind("\n\n",start,end),s.rfind(". ",start,end),s.rfind(" ",start,end))
   if b>start+MAX//2: end=b+1
  part=s[start:end].strip()
  if part: yield part
  if end>=len(s): break
  start=max(start+1,end-OVERLAP)
docs=[]; report=[]
for fn,(title,cat,year) in meta.items():
 pdf=fitz.open(src/fn); n=0; empty=[]
 for pn,page in enumerate(pdf,1):
  txt=clean(page.get_text("text"))
  if not txt: empty.append(pn); continue
  for part in split(txt):
   docs.append({"title":title,"category":cat,"year":year,"sourceFile":fn,"pageStart":pn,"pageEnd":pn,"chunkIndex":n,"content":part}); n+=1
 report.append({"sourceFile":fn,"title":title,"year":year,"totalPages":len(pdf),"chunksCreated":n,"pagesWithoutSelectableText":empty})
 print(f"{fn}: {len(pdf)} pages; {n} chunks; {len(empty)} pages without selectable text")
 pdf.close()
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(docs,ensure_ascii=False,indent=2),encoding="utf-8")
(out.parent/"nasa_manifest.json").write_text(json.dumps({"documents":report,"totalChunks":len(docs)},ensure_ascii=False,indent=2),encoding="utf-8")
if not docs: raise SystemExit("No text extracted. Scanned PDFs may need OCR.")
print(f"Created {len(docs)} NASA chunks.")