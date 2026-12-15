"""Check exported placements independently by polygon area. No volume mesh is loaded."""
from inputs_iii import (OUT,HERE,PADS,MESH,SUBJECTS,FIXED,ad,np,series,require,pinned,
                        sha,read,loadmat,electrodes)
from refined import original_plan
from surface import norm
from spacing import face_membership, compare_ids, pairs


def polygon(pieces):
    # Every piece is the convex part of one triangle cut out by a disk.
    require(all(len(p)>=3 for p in pieces),"missing polygon")
    t = np.array([[p[0],p[k-1],p[k]] for p in pieces for k in range(2,len(p))],float)
    area = norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]))/2
    require(area.sum()>0,"null area")
    return float(area.sum()),np.average(t.mean(1),weights=area,axis=0)


def one_edge_apart(boundary,ids):
    """Distinguish a mesh-scale gap from separation of independent patches."""
    a,b = boundary[ids]
    if np.intersect1d(a,b).size:
        return False
    near = np.zeros(len(boundary),bool)
    for vertex in a:
        near |= np.any(boundary==vertex,axis=1)
    return bool(np.intersect1d(b,boundary[near]).size)


def boundary(s,level,archive,plan):
    tag = f"{s}_L{level}"
    if level==0:
        ref = archive[0]["inputs"][s]["files"]["mesh.mat"]
        path,stamp = ref["path"],ref["sha256"]
    else:
        info = plan[tag+"_fresh"]
        path,stamp = MESH/tag/"mesh.mat",info["files"]["mesh"]
        require(sha(MESH/tag/"ready.json")==info["grid"] and
                sha(PADS/tag/"ready.json")==info["pads"],"series II markers")
    records,meta = electrodes(s,level)
    require(sha(path)==stamp==meta["mesh_sha"],"boundary source")
    fields = loadmat(path,variable_names=["boundary","face_id"] if level else ["boundary"])
    b = fields["boundary"]-1
    fid = fields["face_id"].ravel()-1 if level else None
    data = pinned(PADS/tag/"geometry.json",meta["geometry_sha"])
    return b,fid,records,data


def verify(archive,audit):
    plan = original_plan()
    tables = ad.table(HERE/"distances.csv")
    contacts = ad.table(HERE/"contacts.csv")
    report = read(OUT/"spacing.json")["subjects"]
    result = {}
    for s in SUBJECTS:
        errors = []
        wanted = pairs(s)
        checks = [r for r in tables if r["subject"]==s]
        require(len(checks)==report[s]["pairs"]==len(wanted),"pair count")
        for level in range(3):
            b,fid,records,data = boundary(s,level,archive,plan)
            mapped = face_membership(b,records)
            if level==0:
                root = mapped
                for shape in FIXED:
                    indices = audit["proof"][s+"_L0_"+shape]["pair"]
                    require(one_edge_apart(b,indices),"nonlocal minimum requires separate review")
            else:
                compare_ids(root,fid,mapped,level)
            require(sum(len(a) for a in mapped.values())==report[s]["arm_faces"][level],"face totals")
            del b,fid
            centres = {}
            for key,(q,nodes,_,_) in records.items():
                entry = data["contacts"][key]
                area,centres[key] = polygon(entry["polygons"])
                code,n = key.split("_")
                role = series.ROLES[int(n)-1]
                require(q["role"]==role,"reference pole")
                rows = [r for r in contacts if (r["subject"],r["level"],r["lead"],r["role"])==
                        (s,str(level),code,role)]
                require(len(rows)==6 and {r["shape"] for r in rows}==set(FIXED) and
                        all(int(r["nodes"])==len(nodes) and int(r["moved"])==0 and
                            abs(area-float(r["area_mm2"]))<1e-8 for r in rows),"polygon rows")
                err = float(norm(centres[key]-entry["centre"]))
                require(err<1e-9 and abs(area-q["area"])<1e-9 and
                        norm(centres[key]-q["centre"])<1e-9,"polygon geometry")
                errors.append(err)
            for (a,b),r in zip(wanted,checks,strict=True):
                first,second = records[a][0],records[b][0]
                require((r["lead1"],r["role1"],r["lead2"],r["role2"])==
                        (a.split("_")[0],first["role"],b.split("_")[0],second["role"]),
                        "spacing ordering")
                require(not np.intersect1d(records[a][1],records[b][1]).size,"common nodes")
                for col,key in [("raw_mm","raw"),("projected_mm","model")]:
                    ad.near(norm(np.subtract(first[key],second[key])),float(r[col]),col,1e-8)
                ad.near(norm(centres[a]-centres[b]),float(r["area_centres_mm"]),"polygon spacing",1e-8)
        result[s] = dict(polygon_checks=len(errors),centre_mm=max(errors),local_minima_L0=len(FIXED))
    return result
