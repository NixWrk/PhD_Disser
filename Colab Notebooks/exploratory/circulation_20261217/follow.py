"""Follow the name of the six-pair technique identified in PMID 22900831."""
from pubmed import OUT,request,loadxml
import hashlib,csv,json
from search import LOC,BASE,fetch
import xml.etree.ElementTree as ET
QUERY='("ventricular field recognition"[tiab] OR "hemodynamic cardiac profiler"[tiab] OR "haemodynamic cardiac profiler"[tiab])'
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    data=request("esearch",OUT/"spatial_pubmed.json",term=QUERY+' AND ("1800/01/01"[dp] : "2026/12/17"[dp])',retmode="json",retmax=9999)
    r=json.loads(data)["esearchresult"]
    ids=r["idlist"]
    if not 0<len(ids)==int(r["count"])<80:raise ValueError("coverage")
    v=request("efetch",OUT/"spatial.xml",id=",".join(ids),retmode="xml")
    found={k:bool(a) for k,t,a in loadxml(v)}
    if set(found)!=set(ids):raise ValueError("incomplete")
    with (LOC/"catalogue.csv").open(encoding="utf-8") as s:
        prior={row["identifier"] for row in csv.DictReader(s) if row["source"]=="MED"}
    with (LOC/"spatial.csv").open("w",encoding="utf-8",newline="") as s:
        w=csv.writer(s,lineterminator="\n")
        w.writerow(["pmid","abstract","in_initial_list","query_before_date_filter","sha256_search","sha256_xml"])
        for k in ids:
            w.writerow([k,int(found[k]),int(k in prior),QUERY,hashlib.sha256(data).hexdigest(),hashlib.sha256(v).hexdigest()])
    print("spatial",len(found),"additional",len(set(ids)-prior))
    article=fetch(BASE+"PMC3541084/fullTextXML",OUT/"PMC3541084.xml")
    root=ET.fromstring(article)
    if root.findtext('.//article-id[@pub-id-type="pmid"]')!="22900831":raise ValueError("article ID")
    print("full text",hashlib.sha256(article).hexdigest())
if __name__=="__main__":
    main()
