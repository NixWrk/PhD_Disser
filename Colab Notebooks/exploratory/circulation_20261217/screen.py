"""Separate full-text searching, abstract screening and targeted reading."""
import json,re,hashlib
import pandas as pd
from search import LOC, OUT
from pubmed import PRIMARY,EXTRA
P=LOC/"private"
EXTRA_Z="UHVBNS3Z I228HA7I CBPSBW6T EK7SFJCK 4PVK5MGC 6I9IA9GY WMTELGSL X3A5EATI RWJBGX2U EMY3B2JE IAVKIDPZ".split()
RULES={
 "transport":r"lumped.parameter|pulse wave propagation|transmission line|windkessel|closed.loop (?:circulat|cardio)|time.varying elastance",
 "identification":r"identifiab|parameter estimation|parameter inference|personalised model|personalized model",
 "pulse_tissue":r"^(?=.*(?:adipose|skeletal muscle|intercostal|chest wall|skin|forearm))(?=.*(?:pulse volume|blood volume puls|pulsatile|cardiac cycle|pulsation|pulse wave|pulse arrival|beat.to.beat))",
 "pulse_heart":r"(?:total (?:heart|cardiac) volume|fractional myocardial blood volume|atrioventricular plane displacement|pulmonary blood volume variation)",
 "impedance":r"^(?=.*(?:impedance cardiogr|transthoracic impedance|thoracic electrical impedance))(?=.*(?:origin|source|contribut|model|simulation))",
 "timing":r"pre.ejection|pulse arrival time|pulse transit time",
 "agreement":r"limits of agreement|bland.altman"
}
def main():
    library=json.loads((P/"books.json").read_bytes())
    screen=pd.read_csv(P/"search.csv",keep_default_na=False)
    cards=pd.read_csv(next((LOC.parents[2]/"Литературный обзор").glob("03*.csv")))
    assert len(cards)==59 and len(library)==len(screen)==438
    rows=[]
    for r in screen.itertuples():
        if r.tier!=0 and r.key not in EXTRA_Z:continue
        book=library[r.key]
        doi=book.get("DOI","").lower().strip()
        alias=re.search(r"Citation Key(?: Alias)?: ([^\n]+)",book.get("extra",""))
        rows.append(dict(key=r.key,doi=doi,collections=" ".join(map(str,book["collections"])),tier=r.tier,
            pdfs=" ".join(k for k,t,p in book["files"] if t=="application/pdf"),
            citation_alias=alias[1] if alias else "",has_abstract=int(bool(book.get('abstractNote','').strip())),
            has_searchable_attachment=int(r.text+r.cache>0)))
    local=pd.DataFrame(rows)
    local.to_csv(LOC/"library.csv",index=False,lineterminator="\n")
    print("Zotero",len(local),local.doi.replace("",pd.NA).dropna().duplicated().sum(),
        "review linked",len(set(cards.zotero_key)&set(library)))
    text=json.loads((OUT/"pubmed.json").read_bytes())
    records=json.loads((OUT/"entries.json").read_bytes())
    projects={v["paper"]["id"] for v in records.values() if v["paper"]["source"]=="MED"}
    topics={(v["paper"]["source"],v["paper"]["id"]):list(v["queries"]) for v in records.values()}
    if len(topics)!=len(records):raise ValueError("duplicate source ID")
    stats=[]
    for k,q in EXTRA.items():
        raw=(OUT/(k+"_pubmed.json")).read_bytes()
        ids=json.loads(raw)["esearchresult"]["idlist"]
        for uid in ids:topics.setdefault(("MED",uid),[]).append(k)
        stats.append(dict(topic=k,query=q,hits=len(ids),additional=len(set(ids)-projects),
                          sha256=hashlib.sha256(raw).hexdigest()))
        projects.update(ids)
    pd.DataFrame(stats).to_csv(LOC/"supplement.csv",index=False,lineterminator="\n")
    projects.update(map(str,PRIMARY))
    for uid in PRIMARY:topics.setdefault(("MED",str(uid)),[]).append("primary")
    print("PMIDs",len(projects),"not found",projects-set(text))
    assert set(text)<=projects and not (projects-set(text)-{"30422533"})
    labels=[]
    for uid,(title,abstract) in sorted(text.items()):
        s=(title+" "+abstract).casefold()
        labels.append(dict(pmid=uid,abstract=int(bool(abstract)),
              **{name:int(bool(re.search(pat,s))) for name,pat in RULES.items()}))
    q=pd.DataFrame(labels)
    # Record provenance and tags, without redistributing any titles, abstracts or local file paths.
    indexed={r["pmid"]:r for r in labels}
    external=[]
    for (source,uid),terms in sorted(topics.items()):
        record=indexed.get(uid) if source=="MED" else None
        external.append(dict(source=source,identifier=uid,queries=" ".join(terms),
            pubmed_record=int(record is not None),has_abstract=record["abstract"] if record else "",
            tags=" ".join(k for k in RULES if record[k]) if record else ""))
    pd.DataFrame(external).to_csv(LOC/"catalogue.csv",index=False,lineterminator="\n")
    q.to_csv(P/"tags.csv",index=False)
    print(q.drop(columns="pmid").sum().to_dict(),"any",int(q[list(RULES)].any(axis=1).sum()))
    print("exact DOI matches",sum(k in {v.get("DOI","").lower() for v in library.values()} for k in records))
    print("unclassified candidates",len(q[(q.pulse_tissue==1)&(q.impedance==1)]))
    pub=q.drop(columns="pmid").sum().reset_index()
    pub.columns=["tag","rows"]
    pub.to_csv(LOC/"abstracts.csv",index=False,lineterminator="\n")
if __name__=="__main__":
    main()
