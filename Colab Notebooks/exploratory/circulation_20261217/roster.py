"""Audit lead families, distinct from physical sets and experimental windows."""
from pathlib import Path
from collections import Counter
import pandas as pd
ROOT=Path(__file__).resolve().parent
STUDY=ROOT.parent/"study_20261216"
ES=ROOT.parent/"electrode_search_20261215"
def check(ok,label):
    if not ok:raise ValueError(label)
def roster():
    stats=pd.read_csv(STUDY/"volunteers/volunteers.csv").set_index("subject")
    logs=pd.read_csv(STUDY/"volunteers/signals.csv")
    geom=pd.read_csv(ES/"placements/geometry.csv").set_index(["participant","lead"])
    pairs=pd.read_csv(ES/"sessions/pairs.csv",dtype={"record":str})
    check(geom.index.is_unique and len(geom)==30 and len(pairs)==31,"scope")
    check(stats.dynamic_frames.to_dict()=={"U1":12,"U2":15,"U3":0},"CT")
    sessions=[]
    def add(u,date,trial,first,second,quality,pose=""):
        sessions.append(dict(person=u,date=date,record=trial,posture=pose,
                     BEI1=first,BEI2=second,comment=quality))
    # 22 October: the two channel roles were inferred, not confirmed by an independent wiring log.
    for u in ("U1","U3"):
        for n,(arm,side) in enumerate([("A22","B140"),("A22",""),("","B140"),("A22","B140"),
                   ("A22","B100"),("A22","B60"),("A","B60"),("A_rev","B60")],1):
            if n==8 and u=="U3":continue
            add(u,"2026-10-22",f"{n:03}",*( (arm,side) if u=="U1" else (side,arm) ),
                "inferred_switch_windows" if n==4 else "inferred_roles")
    # 5 October: corresponding records in the project inventory and authors' corrections.
    for n,(l,r) in enumerate([("A","B140"),("A","B140"),("A22","B140"),("A14","B140"),
               ("A14?","BV140"),("B140","BV140"),("B120","A"),("B100","A"),
               ("B80","A"),("B60","A"),("B60","BV60")],1):
        add("U2","2026-10-05",f"{n:03}",l,r,
            {1:"quiet_breathing",5:"arm_variant_unconfirmed",6:"no_arm_wiring",
             11:"check_vertical_and_wiring"}.get(n,"check_record_before_fit"))
    def tag(t):
        return t.replace("teps","T").replace("right","R").replace("left","L").replace("arms","A")
    for x in pairs.itertuples():
        add(x.participant,x.date,x.record,tag(x.bei1),tag(x.bei2),"see_session_flags",x.posture)
    add("U2","2026-10-05","018","A","AE5","geometry_unconfirmed")
    ss=pd.DataFrame(sessions).sort_values(["person","date","posture","record"])
    check(ss.groupby(["person","date"]).size().to_dict()==logs.groupby(["subject","date"]).txt.sum().to_dict(),"trials")
    check(not ss.duplicated(["person","date","posture","record"]).any(),"trial labels")
    count=Counter((r.person,k) for r in ss.itertuples() for k in [r.BEI1,r.BEI2] if k)
    # A14? remains an uncertain connection, never pooled with A14 in a fit.
    obs=sorted({k.replace("?","") for _,k in count})
    items=[]
    for person,row in stats.iterrows():
        for lead in obs:
            k=(person,lead)
            sheet=k in geom.index
            cut=sheet and geom.loc[k,"cut"]>0
            warn=person=="U2" and lead in ("R100","R200")
            flag=("cut" if cut else "back_review" if warn else "prior_sheet" if sheet else "check_individual_sheet")
            if lead=="AE5" and person=="U2":flag="AE5_unresolved"
            if person=="U1" and lead.startswith("T") and not cut:flag="CT_only"
            items.append(dict(person=person,lead=lead,records=count[k],conditional=count[person,lead+"?"],
                  static=row.static_version,frames=row.dynamic_frames,in_sheet=int(sheet),status=flag,
                  series_V_single=int(person=="U1" and lead in ("A","T4","R100","R200"))))
    g=pd.DataFrame(items)
    check(len(g)==len(obs)*3 and g.series_V_single.sum()==4 and g.in_sheet.sum()==30,"roster")
    for name,t in (("coverage",g),("records",ss)):
        t.to_csv(ROOT/(name+".csv"),index=False,lineterminator="\n")
    print("trials",len(ss),"labels",len(obs),obs)
    print(g.groupby("person").agg(recorded=("records",lambda a:int((a>0).sum())),on_sheet=("in_sheet","sum")))
    return g,ss
if __name__=="__main__":
    roster()
