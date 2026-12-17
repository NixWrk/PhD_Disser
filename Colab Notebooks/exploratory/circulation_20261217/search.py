"""Search Europe PMC by topic. The only network input is a public bibliographic query."""
import hashlib, json, time, urllib.parse, urllib.request, re
from pathlib import Path
import csv
BASE="https://www.ebi.ac.uk/europepmc/webservices/rest/"
LOC=Path(__file__).resolve().parent
OUT=LOC/"private/epmc"
TOPICS={
"loop":'TITLE_ABS:("lumped parameter" OR "zero dimensional" OR "0D" OR "closed loop" OR "Windkessel") AND TITLE_ABS:(cardiovascular OR "systemic circulation" OR "pulmonary circulation" OR "circulatory system") AND TITLE_ABS:(model OR models OR modelling OR modeling OR simulator)',
"pulse":'TITLE_ABS:("blood volume" OR "vascular volume" OR "volumetric pulsatility") AND TITLE_ABS:("cardiac cycle" OR "R-wave" OR "beat-to-beat" OR "pulsatile" OR "systolic" OR "pulse wave") AND TITLE_ABS:("adipose" OR "skeletal muscle" OR "skin" OR "chest wall" OR "pulmonary" OR "myocardial" OR "forearm" OR "subcutaneous")',
"soft":'TITLE_ABS:("blood volume" OR "blood content" OR "fractional blood" OR "blood pulsation") AND TITLE_ABS:("subcutaneous adipose" OR "chest wall" OR "skeletal muscle" OR "skin microcirculation") AND TITLE_ABS:(human OR humans OR participants OR volunteers OR subjects OR patients)',
"source":'TITLE_ABS:("impedance cardiography" OR "impedance cardiogram" OR "thoracic impedance" OR "impedance plethysmography") AND TITLE_ABS:(origin OR mechanism OR model OR sources OR simulation OR "finite element" OR "blood volume changes")',
"inverse":'TITLE_ABS:(cardiovascular OR haemodynamic OR hemodynamic OR circulatory) AND TITLE_ABS:(identifiability OR "parameter estimation" OR "parameter inference") AND TITLE_ABS:("lumped" OR "closed loop" OR "Windkessel" OR "0D" OR "pulse wave")',
"agreement":'TITLE_ABS:("limits of agreement" OR "Bland-Altman") AND TITLE_ABS:("sample size" OR "repeated observations" OR "repeated measurements") AND TITLE:("limits of agreement" OR "Bland-Altman" OR "methods of measurement" OR "sample size")',
"vascular":'TITLE_ABS:("arterial tree" OR "one-dimensional model" OR "1D model" OR "transmission line model") AND TITLE_ABS:("human arterial" OR "pulse wave propagation" OR "arterial network" OR "systemic circulation") AND TITLE_ABS:(validation OR validated OR experimental OR in-vivo OR human)',
"chamber":'TITLE_ABS:("total heart volume" OR "total cardiac volume" OR "pericardial volume" OR "pulmonary blood volume variation") AND TITLE_ABS:("cardiac cycle" OR systole OR "stroke volume" OR "volume variation" OR "R-R")',
}
def fetch(url,p):
    if not p.exists():
        for trial in range(3):
            try:
                with urllib.request.urlopen(url,timeout=22) as r:
                    body=r.read()
                if not body.startswith((b'{',b'<')): raise ValueError("non-data")
                if p.suffix==".json":json.loads(body)
                p.write_bytes(body)
                time.sleep(.28)
                break
            except Exception:
                if trial==2:raise
                time.sleep(2+trial)
    return p.read_bytes()
def search(label,query):
    cur="*"
    count=0
    metadata=[]
    while True:
        params=dict(query=query+' AND FIRST_PDATE:[1800-01-01 TO 2026-12-17]',format="json",
                    pageSize=500,cursorMark=cur,resultType="lite")
        url=BASE+"search?"+urllib.parse.urlencode(params)
        raw=fetch(url,OUT/(label+str(len(metadata))+".json"))
        data=json.loads(raw)
        rows=data["resultList"]["result"]
        metadata.append(hashlib.sha256(raw).hexdigest())
        count+=len(rows)
        yield from rows
        if not rows or count>=data["hitCount"]:break
        assert data["nextCursorMark"]!=cur
        cur=data["nextCursorMark"]
    if count!=data["hitCount"]:raise ValueError("incomplete page")
    print(label,count,data["hitCount"],flush=True)
    stats.append([label,query,data["hitCount"],count,len(metadata),hashlib.sha256("".join(metadata).encode()).hexdigest()])
def key(r):
    if r.get("doi"):return r["doi"].casefold().strip().removeprefix("https://doi.org/")
    return re.sub(r"[\W_]+","",r.get("title","").casefold()) or r["source"]+r["id"]
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    stats.clear()
    entries={}
    for name,q in TOPICS.items():
        for r in search(name,q):
            sig=key(r)
            entries.setdefault(sig,dict(paper=r,queries=[]))["queries"].append(name)
    if len(stats)!=len(TOPICS):raise ValueError("not all searches completed")
    (OUT/"entries.json").write_text(json.dumps(entries,ensure_ascii=False),encoding="utf-8")
    print("unique",len(entries),"queries",len(stats))
    with (LOC/"queries.csv").open("w",encoding="utf-8",newline="") as o:
        w=csv.writer(o,lineterminator="\n")
        w.writerow(["topic","query_before_date_filter","hit_count","retrieved","pages","sha256_of_page_hashes"])
        w.writerows(stats)
stats=[]
if __name__=="__main__":
    main()
