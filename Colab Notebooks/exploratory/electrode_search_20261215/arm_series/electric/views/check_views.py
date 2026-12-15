"""Check all physically distinct surfaces and link reports to the actual imported arrays."""
import csv
import io
import itertools
from inputs_iii import (OUT, HERE, SUBJECTS, SERIES_II, PADS, GEOMETRY, FIXED, ad, np,
                        require, read, sha, write, digest, encode, anatomy, electrodes,
                        room, load_archive, STATUS)
import baseline
import refined as ref
import surface


def independent_distance(a,b):
    """Distance from zero to conv({a_i-b_j}); closest point is on a face for disjoint sets."""
    points = (a[:,None]-b[None,:]).reshape(9,3)
    best = np.linalg.norm(points,axis=1).min()
    for k in (2,3):
        for face in itertools.combinations(points,k):
            basis = (np.array(face[1:])-face[0]).T
            lam = np.linalg.lstsq(basis,-face[0],rcond=None)[0]
            if lam.min()>=-1e-10 and lam.sum()<=1+1e-10:
                best = min(best,np.linalg.norm(face[0]+basis@lam))
    return float(best)


def verify_minimum(test,x,b,active):
    if test["bound_only"]:
        test = surface.surface_test(x,b,active,.45)
    require(not test["bound_only"] and test["pair"] is not None,"minimum unresolved")
    a,c = x[b[test["pair"]]]
    gap = independent_distance(a,c)
    ad.near(gap,test["gap_mm"],"independent gap",1e-9)
    return dict(test,independent_mm=gap)


def changed_check(g,x,which,sig):
    # All modified facets AND all subdivided facets vs the entire current boundary.
    # An unmodified unsplit pair was already checked in the complete L0 reference.
    b = g["b"]
    active = (x!=g["x"]).any(axis=1)[b].any(axis=1)
    divided = np.bincount(g["fid"])[g["fid"]]>1
    test = active|divided
    key = dict(version=SERIES_II,mesh=g["sha"],npz=sig,subject_shape=which,
               faces=digest(test.tobytes()),surface=sha(HERE/"surface.py"),
               algorithm=sha(HERE/"check_views.py"))
    path = OUT/"tests"/(which+"_"+digest(encode(key))[:12]+".json")
    if path.exists():
        saved = read(path)
        require(saved["key"]==key and not saved["scan"]["intersections"],"surface record")
        out = saved["scan"]
    else:
        scan = surface.surface_test(x,b,test)
        out = verify_minimum(scan,x,b,test)
        path.parent.mkdir(parents=True,exist_ok=True)
        write(path,encode(dict(key=key,scan=out)))
    require(out["active"]==int(test.sum()) and out["gap_mm"]>surface.EPS,"changed facets")
    ad.near(independent_distance(*x[b[out["pair"]]]),out["gap_mm"],"saved minimum",1e-9)
    return out,active,path


def row(s,level,shape,scan,active,metrics,top,patterns=None,p1=None,area=None):
    gaps = list(metrics["arm_gap_mm"].values())
    return dict(subject=s,level=level,shape=shape,faces=top["faces"],vertices=top["vertices"],
                moved_faces=int(active.sum()),checked_faces=scan["active"],
                pairs=scan["pairs"],disjoint_ids=scan["no_shared_vertex"],
                common_vertex=scan["common_vertex"],common_edge=scan["common_edge"],
                intersections=scan["intersections"],min_nonincident_mm=scan["gap_mm"],
                independent_gap_mm=scan["independent_mm"],min_arm_L0_mm=min(gaps) if gaps else None,
                nonarm_lower_mm=metrics["non_arm_lower_mm"],patterns=patterns,
                p1_face_error_mm=p1,child_area_error_mm2=area,status=STATUS)


def verify_subject(s,archive,plan):
    logs,patches,materials,proof = [],[],[],{}
    evidence = list(baseline.run(s,archive))
    m = anatomy(s,archive)
    selected = ref.material_ids(m)
    records,meta = electrodes(s,0)
    require(meta["mesh_sha"]==m.files["mesh"]["sha"],"L0 release")
    for shape,(path,data) in zip(FIXED,evidence,strict=True):
        x,edit = m.combine(shape)
        active = (x!=m.x).any(1)[m.boundary].any(1)
        scan = verify_minimum(data["surface"],x,m.boundary,active)
        if shape=="reference":
            require(scan["common_edge"]==data["topology"]["edges"],"edge count")
        logs.append(row(s,0,shape,scan,active,data,data["topology"]))
        patches.extend(ref.contacts(records,m.x,x,m.boundary,s,0,shape))
        proof[f"{s}_L0_{shape}"] = dict(scan=sha(path),pair=scan["pair"],arm_mm=data["arm_gap_mm"])
    for level in (1,2):
        room()
        g = ref.read_grid(s,level,plan,m)
        part = ref.partition(m,g,level)
        ids = np.flatnonzero(selected[g["root"]])
        for shape,(_,base) in zip(FIXED,evidence,strict=True):
            room(1)
            key = g["tag"]+"_"+shape
            raw,report,header = ref.read_shape(s,level,shape,g)
            x,edit = m.combine(shape)
            p1,area = ref.child_coordinates(x,raw["x"],g,part)
            mat = ref.material_check(m,g,raw,report,shape,edit,level,ids)
            materials.append(dict(subject=s,level=level,shape=shape,**mat,status=STATUS))
            rows = ref.contacts(g["records"],g["x"],raw["x"],g["b"],s,level,shape)
            require(len(rows)==report["contacts"] and report["contact_shift_mm"]==0,"contact report")
            patches.extend(rows)
            out,active,path = changed_check(g,raw["x"],key,header["sha"])
            faces = g["b"][active]
            gap = ad.clear_of_disks(g["x"],raw["x"],faces,m.disks)
            if gap is not None:
                ad.near(gap,report["gap_mm"],"contact exclusion")
            else:
                require(report["gap_mm"]=="" and shape=="reference","unexpected stationary surface")
            logs.append(row(s,level,shape,out,active,dict(base,non_arm_lower_mm=gap),
                            part["topology"],part["patterns"],p1,area))
            proof[key] = dict(npz=header["sha"],nodes=header["nodes_sha"],mesh=header["mesh_sha"],
                              marker=sha(GEOMETRY/g["tag"]/(shape+".json")),
                              reference=sha(GEOMETRY/"checks"/g["tag"]/(shape+".json")),
                              scan=sha(path),pair=out["pair"],patterns=part["patterns"],
                              split=part["split"],whole=part["whole"])
            print(key,"ok",len(rows),"p1",p1,"gap",out["gap_mm"],flush=True)
            del raw
        del g,part
    return logs,patches,materials,proof


def table(rows):
    buf = io.StringIO(newline="")
    out = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    for r in rows:
        out.writerow({k:f"{v:.12g}" if isinstance(v,float) else v for k,v in r.items()})
    return buf.getvalue().encode()


def audit():
    room()
    plan,archive = ref.original_plan(),load_archive()
    logs,patches,materials,proof = [],[],[],{}
    for s in SUBJECTS:
        a,b,c,d = verify_subject(s,archive,plan)
        logs.extend(a)
        patches.extend(b)
        materials.extend(c)
        proof.update(d)
    require((len(logs),len(patches),len(materials),len(proof))==(36,648,24,36),"coverage")
    require(not any(r["intersections"] for r in logs) and not any(p["moved"] for p in patches),
            "surface or contacts")
    paths = {}
    for name,rows in [("surfaces",logs),("contacts",patches),("materials",materials)]:
        path = HERE/(name+".csv")
        write(path,table(rows))
        paths[path.name] = sha(path)
    programs = {f:sha(HERE/f) for f in ("surface.py","baseline.py","inputs_iii.py","refined.py","check_views.py")}
    result = dict(series_ii=SERIES_II,root_manifest=ad.MANIFEST,tables=paths,programs=programs,
                  proof=proof,contacts=len(patches),surfaces=len(logs),ok=True)
    write(OUT/"audit.json",encode(result))
    print("verified",len(logs),"surfaces",len(patches),"electrodes",len(materials),"geometry payloads")


if __name__=="__main__":
    audit()
