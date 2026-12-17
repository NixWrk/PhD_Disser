from pathlib import Path
import sys
import csv
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pubmed import request,loadxml
import json, hashlib
OUT=HERE/"private"
qs={'design':'(("cardiovascular model"[tiab] OR "circulatory model"[tiab] OR "cardiac model"[tiab] OR "lumped parameter"[tiab]) AND (identifiability[tiab] OR "parameter subset"[tiab] OR "optimal experimental design"[tiab]) AND (pressure[tiab] OR "blood volume"[tiab] OR "time-varying"[tiab]))',
'pericard':'(("total heart volume"[tiab] OR "constant volume pump"[tiab] OR "pericardial volume"[tiab] OR "total cardiac volume"[tiab] OR "total heart motion"[tiab]) AND (CMR[tiab] OR MRI[tiab] OR "magnetic resonance"[tiab] OR "pericardial"[tiab] OR "cardiac cycle"[tiab]))',
'spatial':'(("multi-channel"[tiab] OR "multi-site"[tiab] OR "multichannel"[tiab] OR "electrode position"[tiab] OR "finite element"[tiab] OR "multiple electrodes"[tiab]) AND ("impedance cardiography"[tiab] OR "thoracic impedance"[tiab] OR "bioimpedance cardiography"[tiab]) AND (volume[tiab] OR sensitivity[tiab]))'}
def query(n,q):
 r=json.loads(request("esearch",OUT/(n+"_new.json"),term=q+' AND ("1800/01/01"[dp] : "2026/12/17"[dp])',retmode="json",retmax=9999))["esearchresult"]
 ids=r["idlist"];assert len(ids)==int(r["count"]) and 0<len(ids)<=120
 print(n,len(ids),flush=True)
 for i in range(0,len(ids),120):
  batch=ids[i:i+120]
  raw=request("efetch",OUT/(n+str(i)+".xml"),id=",".join(batch),retmode="xml")
  assert {u for u,t,a in loadxml(raw)}==set(batch)
 return set(ids)

def main():
 OUT.mkdir(exist_ok=True)
 with (HERE.parent/"catalogue.csv").open(encoding="utf-8-sig") as f:
  old={r["identifier"] for r in csv.DictReader(f) if r["source"]=="MED"}
 records=json.loads((HERE/"tissue/private/papers.json").read_bytes())
 extra={k for k,v in records.items() if v["groups"]}
 included={n:query(n,q) for n,q in qs.items()}
 seen=set.union(*included.values())
 with (HERE/"searches.csv").open("w",encoding="utf-8",newline="") as f:
  w=csv.writer(f,lineterminator="\n")
  w.writerow(["topic","PMID","in_previous_catalogue","in_tissue_query","search_sha256","xml_sha256"])
  for k,values in included.items():
   for uid in sorted(values):
    w.writerow([k,uid,int(uid in old),int(uid in extra),hashlib.sha256((OUT/(k+"_new.json")).read_bytes()).hexdigest(),
                 hashlib.sha256((OUT/(k+"0.xml")).read_bytes()).hexdigest()])
 print("related",len(seen),"new",len(seen-old),"overlap",sorted(seen&extra),
       "combined",len(seen|extra),"added",len((seen|extra)-old))

if __name__=="__main__":main()
