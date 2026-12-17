"""Вторая конфигурация У3, проба 007. Пассивные электроды разомкнуты по отдельности."""
from pack6 import (HOME, Boundary, proposals, grid_info, loadmat, assemble, g,
                   check, kernel, np, digest, sha, encode, physical, ROLES)
from size.protocol6 import read

def extend(active, ports, bottom):
    check(len(bottom)==4 and ports.shape==(8,4), "passive layout")
    out=active.copy()
    n=len(out["terminal"])
    check(n==8,"active electrodes")
    out["terminal"]=np.r_[out["terminal"],9:13]
    out["area_mm2"]=np.r_[out["area_mm2"],[a for _,_,a,_,_ in bottom]]
    for i,(ids,m,*_) in enumerate(bottom,n+1):
        out[f"nodes{i}"]=ids
        out[f"mass{i}"]=m
    return out, np.vstack([ports,np.zeros((4,4),int)])

def build(level):
    person="U3"
    loc,grid=grid_info(person,"all",level)
    original=read(HOME/"contacts3/private/pads.json")
    check(original["mesh_sha"]==grid["spec"]["root"],"subject")
    trial,=[v for v in original["trials"] if v["record"]=="007"]
    desc,=[d for d in physical()[0] if d["person"]==person and d["record_id"].endswith("/007")]
    ps=proposals(person)
    bottom=[q for q in ps["A22"] if q not in ps["A"]]
    groups=original["groups"]["A22"]["groups"]
    check([q for q in ps["A22"] if q in ps["A"]]==ps["A"] and len(bottom)==4,"lower pads")
    check([q["pole"] for q in bottom]==list(ROLES),"passive polarity")
    names=trial["passive_v4_assumption"]
    check(len(set(names))==len(names)==4, "passive identifiers")
    for p in bottom:
        name,=set(names).intersection(groups[p["pole"]])
        check(name in groups[p["pole"]] and name.endswith("_bottom") and
              p["faces"]==original["pads"][name]["boundary_face_ids_1"],"passive identity")
    boundary=Boundary(loadmat(loc/"mesh.mat",variable_names=["nodes_mm","boundary","face_id"]))
    pair={"B60":ps["B60"],"A":ps["A"]}
    active={k:[boundary.project(p) for p in v] for k,v in pair.items()}
    data,ports,leads=assemble(desc,ps,active,boundary.surface)
    main=read(loc/"pads/report.json")["sets"][desc["set_id"]]
    check(sha(main["path"])==main["sha"],"pair")
    before=loadmat(main["path"])
    for k,v in data.items():check(np.array_equal(before[k],np.atleast_2d(v)),"active control")
    output,ports=extend(data,ports,[boundary.project(p) for p in bottom])
    kernel.check_ports(leads,ports)
    kernel.check_pads(output,boundary.surface,len(ports))
    key=digest(dict(original=main["sha"],bottom=bottom,program=sha(__file__)))
    dest=loc/"pads"/(key+".mat")
    if not dest.is_file():g.matfile(dest,output)
    after=loadmat(dest)
    for k,v in output.items():check(np.array_equal(after[k],np.atleast_2d(v)),"readback")
    kernel.check_pads(after,boundary.surface,len(ports))
    item=dict(main,ports=ports.tolist(),path=str(dest),sha=sha(dest),passive=4,
              parent_set=desc["set_id"],source=main["sha"],program=sha(__file__))
    (loc/"pads/passive.json").write_bytes(encode(item))
    print(person,level,desc["set_id"],item["passive"],"passive")

if __name__=="__main__":
    for level in (1,2):build(level)
