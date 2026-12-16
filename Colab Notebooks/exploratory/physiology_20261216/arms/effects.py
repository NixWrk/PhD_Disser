"""Recompute signed differences with fixed subjects, leads and grids."""
from audit import (np, source, check, read, frozen, identity, ARM, III, BASE, SHAPES,
                   METRICS, GRIDS, Z, H, JH, PARTS)


def assess(x):
    check(x.shape==(4,) and np.isfinite(x).all(), "grid series")
    i,a,b,c = x
    drift = max(abs(b-a),abs(c-b),abs(c-a))
    return dict(pass_L2=int((a*b>0 and b*c>0) and drift<abs(c)),drift=drift,
                flip=int(min(a,b,c)<0<max(a,b,c)),zero=int(0 in (a,b,c)),
                pass_L1=int(i*a>0 and abs(i-a)<abs(a)))


def interactions(a,b,c,d):
    joint = d-a
    additive = (b-a)+(c-a)
    return dict(first=b-a,second=c-a,joint=joint,additive=additive,interaction=joint-additive)


def calculate(data,specs):
    for x in specs:
        a,b = data[x["q00"]],data[x["q10"]]
        values = interactions(a,b,data[x["q01"]],data[x["q11"]]) if x["q11"] else {"change":b-a}
        for part,v in values.items():
            yield (x["name"],part),v


def detailed(channels):
    specs = read(source(ARM/"tables/contrasts.csv","III/specs",
                  "98abb16fdc588ecbdf8a48f576f4a4c49926b1c4f46ced8ac177d73dded096be"))
    computed = {k:dict(calculate(g,specs)) for k,g in channels.items()}
    stamps = {}
    for x in frozen(III,"III","analysis/contrasts.csv"):
        key = x["base"],x["channel"]
        if key not in computed:
            continue
        label = x["contrast"],x["part"]
        i = METRICS.index(x["metric"])
        if i not in (Z,JH,H):
            continue
        z = computed[key][label][i]
        check(np.allclose(z,[float(x[g]) for g in GRIDS],atol=1e-12,rtol=0),"III mismatch")
        flag = assess(z)
        check(flag["pass_L2"]==int(x["eligible_L2"]) and not x["source_flags_L2"],"unexpected QC")
        stamps[key,label,i] = x["reason_L2"]
    check(len(stamps)==11*210*3,"contrast coverage")
    return computed


def dist(j):
    return j[:3].sum(axis=0)+j[9:].sum(axis=0)


def sensitivities(matrix):
    combined = dict(Jext=dist(matrix[3:]),Jjoin=matrix[6],Jsoft=matrix[3:8].sum(axis=0),
                    Jlung=matrix[8],Jbone=matrix[9]+matrix[12],Jfat=matrix[11]+matrix[13])
    return {**{k:1000*v[-1] for k,v in combined.items()},
            **{k+"_pass":assess(v)["pass_L2"] for k,v in combined.items()}}


def package(key, label, matrix):
    z,h,j = matrix[Z],matrix[H],matrix[JH]
    zz,hh,jj = map(assess,(z,h,j))
    # Retain traceable units. Only the finite step is already in milliohms.
    return dict(**identity(key),effect=label,
        Z_I1=1000*z[0],Z_F1=1000*z[1],Z_I2=1000*z[2],Z_F2=1000*z[3],
        Z_drift=1000*zz["drift"],Z_pass_L1=zz["pass_L1"],Z_pass=zz["pass_L2"],
        **sensitivities(matrix),
        Jheart=1000*j[-1],Jheart_drift=1000*jj["drift"],Jheart_pass=jj["pass_L2"],
        H_F1=h[1],H_I2=h[2],H_F2=h[3],H_drift=hh["drift"],H_pass=hh["pass_L2"],
        H_sign_flip=hh["flip"],H_zero=hh["zero"],H_minus_linear=h[-1]+j[-1],
        signs_match=int(np.sign(h[-1])==-np.sign(j[-1])))


def effects(channels):
    all_terms = detailed(channels)
    table, overview, extra = [],[],[]
    for key,terms in all_terms.items():
        group = channels[key]
        b = group[BASE]
        delta = {v:M-b for v,M in group.items() if v!=BASE}
        peak = max(delta,key=lambda v:abs(delta[v][Z,-1]))
        d = delta[peak]
        main = {state+"_mohm":1000*delta[state][Z,-1] for state in
                ("oval_soft","radius_soft","taper_soft","longer_soft","junction_soft",
                 "reference_mixed10","reference_core","reference_layer10","reference_both")}
        overview.append(dict(**identity(key),Z_ohm=b[Z,-1],Z_F2_minus_F1_mohm=1000*(b[Z,-1]-b[Z,1]),
            Jext_ohm=dist(b[3:])[-1],Jjoin_ohm=b[6,-1],Jheart_ohm=b[JH,-1],H_mohm=b[H,-1],
            **main,core_x_layer_mohm=1000*terms["reference_core_x_layer","interaction"][Z,-1],
            radius_x_both_mohm=1000*terms["radius_x_both","interaction"][Z,-1],
            highest=peak,dZ_mohm=1000*d[Z,-1],dZ_drift_mohm=1000*assess(d[Z])["drift"],
            dJext_mohm=1000*dist(d[3:])[-1],dJheart_mohm=1000*d[JH,-1],dH_mohm=d[H,-1],
            maximum_abs_dH_mohm=max(abs(a[H,-1]) for a in delta.values()),
            maximum_abs_dJheart_mohm=max(abs(a[JH,-1])*1000 for a in delta.values()),
            Z_pass=sum(assess(a[Z])["pass_L2"] for a in delta.values()),
            H_pass=sum(assess(a[H])["pass_L2"] for a in delta.values())))
        for (name,part),M in terms.items():
            # Two-state changes and interactions. Keep the 20 non-redundant joint effects.
            if part in ("change","interaction") or (part=="joint" and "_x_" in name
                    and not name.endswith(("core_x_layer","distribution"))):
                table.append(package(key,name+("_joint" if part=="joint" else ""),M))
        for shape in SHAPES[1:]:
            # Inclusion-exclusion for shape x core x layer.
            m = terms[shape+"_core_x_layer","interaction"] - terms["reference_core_x_layer","interaction"]
            table.append(package(key,shape+"_x_core_x_layer",m))
        for state,M in group.items():
            extra.append(dict(**identity(key),state=state,
                 **{name+"_ohm":M[3+i,-1] for i,name in enumerate(PARTS)},
                 **{name+"_qc":assess(M[3+i])["pass_L2"] if M[3+i].any() else ""
                    for i,name in enumerate(PARTS)}))
    check(len(table)==11*(86+20+5),"compact contrasts")
    return overview,table,extra
