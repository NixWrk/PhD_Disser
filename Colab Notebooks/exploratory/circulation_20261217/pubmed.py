"""Reproducible external title and abstract screening. No private queries."""
import urllib.parse, urllib.request, json, time, hashlib
import xml.etree.ElementTree as ET
from search import OUT
NBASE="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
EXTRA={
 "ecg":'("lumped parameter"[tiab] OR "circulation model"[tiab] OR "pulse arrival time"[tiab]) AND (ECG[tiab] OR electrocardiogram[tiab] OR "R wave"[tiab])',
 "russian":'("impedance cardiography"[tiab] OR "regional rheography"[tiab] OR "model of blood circulation"[tiab] OR "impedance plethysmography"[tiab]) AND russian[lang]',
 "wall":'("chest wall"[tiab] OR "thoracic muscle"[tiab] OR "thoracic adipose"[tiab] OR "intercostal muscles"[tiab]) AND ("blood volume"[tiab] OR "blood pulsation"[tiab] OR "pulse arrival"[tiab])',
}
PRIMARY=[17613642,30056297,27838682,27531544,34087267,31873068,24901446,19940342,21622820,19429832]
def request(action,target,**kwargs):
    if target.exists():return target.read_bytes()
    url=NBASE+action+".fcgi?"+urllib.parse.urlencode(dict(db="pubmed",**kwargs))
    time.sleep(.48)
    with urllib.request.urlopen(url,timeout=22) as r:b=r.read()
    if action=="efetch":ET.fromstring(b)
    else: json.loads(b)["esearchresult"]["idlist"]
    target.write_bytes(b)
    return b
def text(node):
    return "" if node is None else ' '.join(''.join(node.itertext()).split())
def loadxml(b):
    for art in ET.fromstring(b).findall(".//PubmedArticle"):
        a=art.find(".//Article")
        yield (art.findtext(".//PMID"),text(a.find("ArticleTitle")),
               " ".join(text(t) for t in a.findall("Abstract/AbstractText")))
def collect():
    records=json.loads((OUT/"entries.json").read_bytes())
    main={i['paper']['id'] for i in records.values() if i['paper']['source']=="MED"}
    extra={}
    for k,q in EXTRA.items():
        try:
            r=json.loads(request("esearch",OUT/(k+"_pubmed.json"),term=q+' AND ("1800/01/01"[dp] : "2026/12/17"[dp])',retmode="json",retmax=9999))["esearchresult"]
            assert len(r["idlist"])==int(r["count"])
            extra[k]=r["idlist"]
            print(k,len(extra[k]),flush=True)
        except Exception as e:raise RuntimeError(k) from e
    papers={}
    main.update([str(i) for i in PRIMARY])
    ids=sorted(main|set().union(*extra.values()))
    for i in [None]+list(range(0,len(ids),160)):
        keys=list(map(str,PRIMARY)) if i is None else ids[i:i+160]
        code="efetch" if i is None else "abs_"+hashlib.sha256(",".join(keys).encode()).hexdigest()[:14]
        try:
            rows=request("efetch",OUT/(code+".xml"),id=",".join(keys),retmode="xml")
            decoded=list(loadxml(rows))
            if not set(r[0] for r in decoded)<=set(keys):raise ValueError("ID mismatch")
            papers.update({k:[t,v] for k,t,v in decoded})
            print(i,len(decoded),flush=True)
        except Exception as e:raise RuntimeError(i) from e
    missing=set(ids)-set(papers)
    if missing-{"30422533"}:raise ValueError(("missing PubMed articles",sorted(missing)))
    (OUT/"pubmed.json").write_text(json.dumps(papers,ensure_ascii=False),encoding="utf-8")
    print("PMIDs",len(ids),"received",len(papers),"abstracts",sum(bool(v) for t,v in papers.values()))
if __name__=="__main__":
    collect()
