"""Series II. Prepare checked geometry for the single existing queue. Never invoke MATLAB."""
import argparse
import csv
import io
from inputs import (ex, np, codes, caution, reference, mesh_for, SAVED, OUT, HERE, MESH,
                    require, read, encode, digest, write, sha, loadmat, ZC, STATUS, PINS)
from geometry import build, check_mat, check_sets, indices
from scipy.io import savemat


def matbytes(values, header):
    buf = io.BytesIO()
    savemat(buf,values,oned_as="row")
    return header.ljust(116) + buf.getvalue()[116:]


def readback(d, s, x, pads, support):
    groups = {}
    files = []
    for stem, data in (("pads",pads),("support",support)):
        m = loadmat(d / (stem+".mat"))
        require({k for k in m if not k.startswith("__")} == set(data), "MAT keys")
        for key,v in data.items():
            np.testing.assert_array_equal(m[key],np.atleast_2d(v))
        files.append(m)
    arms, extra = files
    require(arms["zc"].item()==ZC and len(pads)==5, "arm schema")
    require(len(support)==8*(len(codes(s))-1), "support schema")
    for code in codes(s):
        for k in range(1,5):
            key = f"{code}_{k}"
            if code=="A":
                f = indices(arms["face"+str(k)], len(x))
                require(f.ndim==2 and f.shape[1]==3, "arm matrix")
                nodes = np.unique(f)
            else:
                nodes = indices(extra["nodes"+key].ravel(),len(x))
                require(np.all(np.diff(nodes)>0), "repeated or disordered nodes")
                g = extra["mass"+key]
                check_mat(g,nodes,x,np.average(x[nodes], weights=g.sum(1),axis=0))
            groups[key] = set(nodes)
    return check_sets(s,groups)


def prepare(base, level, verify=False):
    s = base["subject"]
    tag = f"{s}_L{level}"
    d = OUT / tag
    m, mesh_sha, marker = mesh_for(base,level)
    pads, support, rows, local, sets = build(base,m,level)
    payload = {
        "pads.mat":matbytes(pads,b"MATLAB 5.0 MAT-file, ES II arm faces"),
        "support.mat":matbytes(support,b"MATLAB 5.0 MAT-file, ES2.3a geometric support"),
        "geometry.json":encode(dict(contacts=local, sets=sets, rows=rows)),
    }
    if level==0:
        require(digest(payload["support.mat"])==SAVED[s],"L0 support bytes")
    flag = {c:caution(s,c) for c in codes(s) if caution(s,c)}
    info = dict(subject=s,level=level,mesh_sha=mesh_sha,pads_sha=digest(payload["pads.mat"]),
                support_sha=digest(payload["support.mat"]),geometry_sha=digest(payload["geometry.json"]),
                mesh_marker_sha=marker,leads=codes(s),roles=ex.ROLES,flags=flag,
                contacts=len(rows),combinations=len(sets),placement=base["info"]["placement"],
                contacts_sha=sha(ex.DATA / f"{s}_contacts.json"),manifest_sha=ex.ARCHIVE,
                parent_sha=base["info"]["mesh_sha"],reference_pads_sha=base["info"]["pads_sha"],
                reference_support_sha=SAVED[s],series_code={p.name:v for p,v in PINS.items()},
                status=STATUS)
    if not verify:
        d.mkdir(exist_ok=True,parents=True)
    ready = d / "ready.json"
    if verify or ready.exists():
        require(ready.read_bytes()==encode(info), tag+" marker changed")
    for name, content in payload.items():
        dest = d/name
        if not verify and not ready.exists():
            write(dest,content)
        require(sha(dest)==digest(content),name+" SHA")
    require(readback(d,s,m["nodes_mm"],pads,support)==sets, "MAT combinations")
    if level:
        require(sha(MESH/tag/"ready.json")==marker and sha(MESH/tag/"mesh.mat")==mesh_sha,
                "upstream changed")
    if not verify:
        write(ready, encode(info))
    require(read(ready)==info, "marker readback")
    print(tag,"checked",len(rows),"pads",len(sets),"sets",
          "max |dS| %.3g mm2"%max(abs(v["delta_area_mm2"]) for v in rows),
          "max |dc| %.3g mm"%max(v["centre_change_mm"] for v in rows),flush=True)
    return rows


def summary(rows):
    require(len(rows)==108 and len({(r["subject"],r["level"],r["lead"],r["role"]) for r in rows})==108,
            "incomplete summary")
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k:f"{v:.12g}" if isinstance(v,float) else v for k,v in r.items()})
    write(HERE/"contacts.csv",out.getvalue().encode())
    out = io.StringIO(newline="")
    writer = csv.writer(out,lineterminator="\n")
    writer.writerow(["subject","level","lead","role","side","input_to_raw_mm",
                     "input_to_centroid_mm","input_to_centroid_change_mm","status"])
    for s in SAVED:
        filename = f"{s}_arm_transfer.json"
        manifest = ex.pinned(ex.DATA/"manifest_CT.json",ex.ARCHIVE)
        arm = ex.pinned(ex.DATA/filename,manifest["products"][filename])["items"]
        for level in (0,1,2):
            folder = OUT/f"{s}_L{level}"
            data = ex.pinned(folder/"geometry.json",read(folder/"ready.json")["geometry_sha"])
            for k,q in enumerate(arm,1):
                patch = data["contacts"][f"A_{k}"]
                p = np.array(q["input"])
                raw, centre = [np.linalg.norm(p-patch[j]) for j in ("raw","centre")]
                writer.writerow([s,level,"A",q["role"],q["side"],f"{raw:.12g}",f"{centre:.12g}",
                                 f'{centre-q["initial_to_centroid_mm"]:.12g}',STATUS])
    write(HERE/"arms.csv",out.getvalue().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject",choices=tuple(SAVED))
    parser.add_argument("--level",type=int,choices=(0,1,2))
    parser.add_argument("--verify",action="store_true",help="Require previously prepared files")
    parser.add_argument("--summary",action="store_true",help="Require all levels and write anonymous CSV")
    args = parser.parse_args()
    require(not args.summary or (args.level is None and not args.subject), "summary requires both subjects")
    rows = []
    for s in ([args.subject] if args.subject else SAVED):
        base = reference(s)
        for level in ([args.level] if args.level is not None else (0,1,2)):
            if level and not (MESH / f"{s}_L{level}/ready.json").is_file():
                require(args.level is None and not args.verify and not args.summary, f"missing {s} L{level}")
                print(s,level,"not yet available",flush=True)
                continue
            rows.extend(prepare(base,level,args.verify))
        del base
    if args.summary:
        summary(rows)


if __name__=="__main__":
    main()
