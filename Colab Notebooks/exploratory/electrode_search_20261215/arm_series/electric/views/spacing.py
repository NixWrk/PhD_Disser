"""Distances between original marks, projections and actual area centres on L0, L1, L2."""
from itertools import combinations
from inputs_iii import (SUBJECTS, HERE, OUT, FIXED, ad, np, series, room, load_archive,
                        anatomy, electrodes, require, write, encode, sha)
from check_views import table
from refined import read_grid, original_plan, read_shape
from surface import norm


def face_keys(faces):
    """Collision-free code for unordered vertex triplets. 21 bits per vertex."""
    require(faces.ndim==2 and faces.shape[1]==3 and faces.dtype.kind in "iu" and
            faces.min()>=0 and faces.max()<2**21,"index range")
    a,b,c = np.sort(faces.astype(np.int64),axis=1).T
    require(np.all((a<b)&(b<c)),"degenerate triplet")
    return (a<<42)+(b<<21)+c


def face_membership(boundary,pads):
    lookup = face_keys(boundary)
    order = np.argsort(lookup)
    sorted_keys = lookup[order]
    require((np.diff(sorted_keys)>0).all(),"duplicate boundary face")
    result = {}
    for key,(_,nodes,faces,_) in pads.items():
        if faces is None:
            continue
        keys = face_keys(faces)
        loc = np.searchsorted(sorted_keys,keys)
        require(np.all(loc<len(order)) and np.array_equal(keys,sorted_keys[loc]) and
                np.unique(loc).size==len(loc) and np.array_equal(nodes,np.unique(faces)),
                "invalid patch or duplicated face")
        result[key] = order[loc]
    return result


def compare_ids(roots,fid,children,level):
    require(set(roots)==set(children),"arm poles")
    for key,parents in roots.items():
        expected = np.flatnonzero(np.isin(fid,parents))
        require(len(expected)==len(parents)*(4**level) and
                np.array_equal(expected,np.sort(children[key])),"lost or added child face "+key)


def centre(x,item):
    q,nodes,faces,g = item
    if faces is None:
        require(g.shape==(len(nodes),)*2 and np.isfinite(g).all() and (g>=0).all() and
                np.allclose(g,g.T,atol=1e-14,rtol=0) and np.all(g.sum(1)>0),"support matrix")
        sites,weights = x[nodes],g.sum(0)
    else:
        t = x[faces]
        sites = t.mean(1)
        weights = norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]))/2
    answer = np.average(sites,weights=weights,axis=0)
    ad.near(answer,q["centre"],"area centre",1e-9)
    return answer


def pairs(s):
    """Only pole pairs occurring together in a declared task. Alternatives stay separate."""
    used = set()
    for task in series.tasks("base"):
        if task["subject"]==s and not task["hold"]:
            tags = sorted(k+"_"+str(i) for k in task["leads"] for i in range(1,5))
            used.update(combinations(tags,2))
    require(all(not (a.startswith("R100_") and b.startswith("R200_")) for a,b in used),
            "alternative placements")
    return sorted(used)


def for_subject(s,archive,plan):
    m = anatomy(s,archive)
    reg,meta = electrodes(s,0)
    require(meta["mesh_sha"]==m.files["mesh"]["sha"],"mesh L0")
    root = face_membership(m.boundary,reg)
    require(set(root)=={f"A_{k}" for k in range(1,5)},"pole count")
    for side,_,poles in ad.SIDES:
        for i,k in enumerate(poles):
            ref = m.ref[side][("faces_i","faces_v")[i]]
            require(np.array_equal(np.sort(face_keys(ref)),np.sort(face_keys(m.boundary[root[f"A_{k+1}"]]))),
                    "original face set")
    desired = pairs(s)
    spacing = {}
    nfaces = []
    for level in (0,1,2):
        room()
        if level==0:
            x,pads,on = m.x,reg,root
        else:
            g = read_grid(s,level,plan,m)
            x,pads = g["x"],g["records"]
            on = face_membership(g["b"],pads)
            compare_ids(root,g["fid"],on,level)
        nfaces.append(sum(len(a) for a in on.values()))
        require(set(pads)==set(reg),"changed leads")
        support = np.unique(np.concatenate([v[1] for v in pads.values()]))
        for form in FIXED:
            if level==0:
                new = m.combine(form)[0]
            else:
                new = read_shape(s,level,form,g)[0]["x"]
            require(np.array_equal(x[support],new[support]),"support changed")
            del new
        centres = {key:centre(x,item) for key,item in pads.items()}
        for a,b in desired:
            require(not np.intersect1d(pads[a][1],pads[b][1]).size,"conflicting poles")
            raw,model,origin = (float(np.linalg.norm(np.subtract(reg[a][0][key],reg[b][0][key])))
                                for key in ("raw","model","centre"))
            current = float(np.linalg.norm(centres[a]-centres[b]))
            require(abs(current-origin)<1e-9 and current>0,"spacing error")
            if (a,b) in [("A_1","A_2"),("A_3","A_4")]:
                ad.near(raw,100.,"nominal distance")
            if level==0:
                spacing[a,b] = dict(subject=s,lead1=a.split("_")[0],role1=reg[a][0]["role"],
                                    lead2=b.split("_")[0],role2=reg[b][0]["role"],
                                    raw_mm=raw,projected_mm=model,area_centres_mm=current,
                                    levels=3,forms=len(FIXED),max_error_mm=abs(current-origin))
            else:
                row = spacing[a,b]
                row["max_error_mm"] = max(row["max_error_mm"],abs(current-origin))
        if level:
            del g
    return list(spacing.values()),nfaces


def inspect(archive):
    values,metrics = [],{}
    plan = original_plan()
    for s in SUBJECTS:
        rows,nfaces = for_subject(s,archive,plan)
        values.extend(rows)
        metrics[s] = dict(arm_faces=nfaces,pairs=len(rows),max_error_mm=max(r["max_error_mm"] for r in rows),
                          min_distance_mm=min(r["area_centres_mm"] for r in rows))
    return table(values),metrics


if __name__=="__main__":
    room()
    csv_data,checks = inspect(load_archive())
    dest = HERE/"distances.csv"
    write(dest,csv_data)
    write(OUT/"spacing.json",encode(dict(subjects=checks,table=sha(dest),program=sha(HERE/"spacing.py"))))
    print(checks)
