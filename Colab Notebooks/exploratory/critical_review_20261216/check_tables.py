"""Audit grid comparisons and channel effects from raw results, without solver imports."""
from collections import Counter, defaultdict
from math import isclose
import numpy as np
from recover import MATERIALS, REFERENCE, SRC, STATES, require, rows, save, read

def passed(a,b,c):
    return min(a,b,c)*max(a,b,c)>0 and max(abs(b-a),abs(c-b),abs(c-a))<abs(c)

def close(x,y):
    return isclose(float(x),float(y),rel_tol=1.e-12,abs_tol=1.e-12)

def check_first(f):
    def item(r,mode):
        b=r["subject"]+"_"+r["leads"].replace("+","_")
        i=b.split("_")[1:].index(r["channel"])
        z,j=f[b,REFERENCE,0,"fresh",mode]
        return z[i],j[i]
    n=m=0
    for r in rows(SRC[0]/"factors_fields.csv"):
        z,j=item(r,r["mode"])
        require(close(z,r["Z_ohm"]) and all(close(v,r[k]) for k,v in zip(MATERIALS[:9],j,strict=True)))
        n+=1
    for r in rows(SRC[0]/"factors_changes.csv"):
        z,j=item(r,"base")
        def step(mode):return (item(r,mode)[0]-z)*1000
        e=r["effect"]
        if e=="central":value=(step("arm_up")-step("arm_down"))/2-sum(j[:3])
        elif e=="both":value=step(e)-step("arm_up")-step("heart_down")
        else:value=step(e)
        require(close(value,r["value_mohm"]),"step "+e)
        m+=1
    require((n,m)==(229,189))

def check_second(f,g):
    grouped=defaultdict(list)
    for r in rows(SRC[1]/"comparison.csv"):
        b=r["subject"]+"_"+r["leads"].replace("+","_")
        i=b.split("_")[1:].index(r["channel"])
        level=int(r["level"])
        typ,par=r["metric"],r["parameter"]
        def pick(l,u):
            tab=f if l==0 else g
            def entry(m):return tab[b,REFERENCE,l,u,m]
            if typ=="J_ohm":return entry("base")[1][i,MATERIALS.index(par)]
            def z(m):return entry(m)[0][i]
            if typ=="Z_ohm":return z(par)
            if par=="both":return 1000*((z(par)-z("arm_up"))-(z("heart_down")-z("base")))
            return 1000*(z(par)-z("base"))
        a,x,c=pick(level-1,"fresh"),pick(level,"inherit"),pick(level,"fresh")
        require(all(close(r[k],v) for k,v in zip(("previous","inherit","fresh","mesh","remap","total"),
                (a,x,c,x-a,c-x,c-a),strict=True)),"II "+b+" "+par)
        if typ=="Z_ohm":
            bad=[int(abs(end-start)>.02+.005*abs(end)) for start,end in [(a,x),(x,c),(a,c)]]
            require(int(r["limit_pass"])==1-max(bad))
            grouped[level,par=="base"].append((b,r["channel"],*bad,abs(x-a),abs(c-x),abs(c-a),abs(c-a)/abs(c)))
        else:require(passed(a,x,c)==(r["unresolved"]=="0"))
        grouped[level,"all"].append(1)
    output=[]
    for level in [1,2]:
        require(len(grouped[level,"all"])==396)
        for flag in [True,False]:
            group=grouped[level,flag]
            fail=[t for t in group if any(t[2:5])]
            output.append(dict(level=level,mode="base" if flag else "changed",n=len(group),failed=len(fail),
               mesh=sum(t[2] for t in group),remap=sum(t[3] for t in group),total=sum(t[4] for t in group),
               max_mesh_ohm=max(t[5] for t in group),max_remap_ohm=max(t[6] for t in group),
               max_total_ohm=max(t[7] for t in group),max_total_pct=max(t[8] for t in group)*100,
               affected=" ".join(sorted(set(x[0]+"/"+x[1] for x in fail)))))
    save("grids.csv",output)

def third(tab):
    # For every physical set, preserve the complete four-grid comparison as the last axis.
    scenarios=sorted({s for b,s,l,v,m in tab if l})
    setups=sorted({b for b,s,l,v,m in tab if l})
    require(len(scenarios)==30 and len(setups)==16)
    data={}
    for b in setups:
        for s in scenarios:
            cols=[]
            for l,v in STATES:
                z,j=tab[b,s,l,v,"base"]
                down=tab[b,s,l,v,"heart_down"][0]
                cols.append(np.column_stack((z,down,(down-z)*1000,j)))
            data[b,s]=np.stack(cols,axis=-1)
    return setups,scenarios,data

def check_third(data):
    src=SRC[2]/"analysis"
    report=read(SRC[2]/"summary.json")["analysis"]
    require(report["complete"] and report["accepted"]==1920)
    metrics=["Z_ohm","Z_down_ohm","heart_step_mohm"]+["J_"+part+"_ohm" for part in MATERIALS]
    def pick(b,s,ch,m):return data[b,s][b.split("_")[1:].index(ch),metrics.index(m)]
    def test(r,vec):
        require(all(close(r[key],val) for key,val in zip(("L1_inherit","L1_fresh","L2_inherit","L2_fresh"),vec,strict=True)),"III input")
        a,x,c=vec[1:]
        require(close(x-a,r["mesh_L2"]) and close(c-x,r["remap_L2"]) and close(c-a,r["total_L2"]),"III differences")
    n=0
    for r in rows(src/"mesh.csv"):
        vec=pick(r["base"],r["shape"]+"_"+r["material"],r["channel"],r["metric"])
        test(r,vec)
        a,x,c=vec[1:]
        if r["metric"] in metrics[:2]:
            ok=all(abs(t-u)<=.02+.005*abs(t) for u,t in [(a,x),(x,c),(a,c)])
        else:ok=passed(a,x,c)
        require(ok==bool(int(r["eligible_L2"])),"raw grid check")
        n+=1
    require(n==12600)
    # Derive the cells by name, independently of design.compare and analysis3.
    def terms(b,ch,m,contrast,part):
        def val(s):return pick(b,s,ch,m)
        if "_add_" in contrast:
            shape,mat=contrast.split("_add_")
            return val(shape+"_"+mat)-val(shape+"_soft")
        if contrast.endswith("_layer_minus_mix"):
            s=contrast.removesuffix("_layer_minus_mix")
            return val(s+"_layer10")-val(s+"_mixed10")
        if "_shape_at_" in contrast:
            shape,mat=contrast.split("_shape_at_")
            return val(shape+"_"+mat)-val("reference_"+mat)
        if contrast.endswith("_core_x_layer"):
            s=contrast.removesuffix("_core_x_layer")
            base,left,right,joint=[val(s+"_"+m0) for m0 in ("soft","core","layer10","both")]
        else:
            shape,mat=contrast.split("_x_")
            start,stop=("mixed10","layer10") if mat=="distribution" else ("soft",mat)
            base,left,right,joint=[val(s+"_"+mat0) for mat0 in (start,stop) for s in ("reference",shape)]
        if part=="first":return left-base
        if part=="second":return right-base
        if part=="joint":return joint-base
        if part=="additive":return (left-base)+(right-base)
        require(part=="interaction",part)
        return (joint-left)-(right-base)
    counts=[]
    values={}
    for name in ("contrasts","pairs"):
        stats=defaultdict(Counter)
        for r in rows(src/(name+".csv")):
            key=(r["contrast"],r["part"],r["metric"])
            if name=="contrasts":
                k=(r["base"],r["channel"],*key)
                require(k not in values)
                vec=terms(*k[:2],k[4],k[2],k[3])
                values[k]=vec
            else:
                vec=values[(r["plus"],r["plus_channel"],*key)]-values[(r["minus"],r["minus_channel"],*key)]
            test(r,vec)
            group="J" if key[-1].startswith("J_") else key[-1]
            counter=stats[group]
            counter["n"]+=1
            if r["status_L2"]=="absent":
                require(not np.any(vec))
                counter["absent"]+=1
                continue
            a,x,c=vec[1:]
            ok=passed(a,x,c)
            require(ok==(r["status_L2"]=="pass"),"III sign and size")
            if not ok:
                counter["failed"]+=1
                counter["hidden"]+=int(a*c>0 and abs(c-a)<abs(c))
            elif int(r["eligible_L2"]):
                counter["eligible"]+=1
                drift=max(abs(x-a),abs(c-x),abs(c-a))/abs(c)
                counter["drift10"]+=int(drift>=.10)
                counter["drift50"]+=int(drift>=.50)
            else:counter["inputs"]+=1
        require(sum(t["n"] for t in stats.values())=={"contrasts":88200,"pairs":188160}[name])
        for group,cnt in stats.items():
            counts.append(dict(scope=name,metric=group,**{k:cnt[k] for k in ("n","absent","failed","hidden","inputs","eligible","drift10","drift50")}))
    save("limits.csv",counts)
    require(sum(int(r["joint_only_warning"]) for r in rows(src/"factorial.csv"))==report["joint_only_warnings"])
