"""VI. Геометрические интегралы базисных функций. Никаких ρ, токов и решений поля."""
from refine6 import HOME, OUT, src, g, np, loadmat, check, sha, pinned, read, encode, digest, centres
import sys
import gc
import inspect
from scipy.sparse import csc_matrix
from tempfile import TemporaryDirectory
from arms import stiffness
from size import kernel
from remap6 import remap
from size.protocol6 import ANCHORS
from pathlib import Path

def folder(person,group,level):
    return OUT / f"{person}_{group}_L{level}"

def grid_info(person,group,level):
    loc=folder(person,group,level)
    grid=read(loc/"ready.json")
    spec=grid["spec"]
    check((spec["person"],spec["level"],spec["group"])==(person,level,group),"grid identity")
    check(spec["centres"]==digest({k:v.tolist() for k,v in centres(person,group).items()}),"changed contact list")
    check(grid["quality"]["passed"] and grid["surface"]["passed"] and grid["root_surface"]["passed"],"surface")
    check(sha(loc/"mesh.mat")==grid["sha"],"mesh file")
    return loc,grid

def properties(person,group,level):
    loc,grid=grid_info(person,group,level)
    _,old,_,proof,_=src.static(person)
    check(grid["spec"]["root"]==proof["mesh"],"parent")
    zone_sha=None
    if person!="U3":
        root=src.d.two.base
        jobs=pinned(root.WORK/"zones.local.json",root.ZONES)["jobs"]
        job,=[k for k in jobs if k["subject"]==person]
        check(job["mesh_sha"]==proof["mesh"] and sha(job["zones"])==job["zones_sha"],"zones")
        zone_sha=job["zones_sha"]
    target=loc/"parts.mat"
    marker=loc/"parts.json"
    ident=dict(mesh_sha=grid["sha"],parent_sha=proof["mesh"],subject=person,
               level=level,nodes=grid["nodes"],variant="fresh",zone_sha=zone_sha,
               source=proof["fractions"],builder=sha(__file__),stiffness=sha(inspect.getsourcefile(stiffness)),
               remap_program=sha(inspect.getsourcefile(remap)))
    if marker.is_file():
        rec=read(marker)
        check(all(rec[k]==v for k,v in ident.items()) and rec["parts_sha"]==sha(target),"parts receipt")
        return rec
    check(not g.room(loc),"resource limit")
    mesh=loadmat(loc/"mesh.mat",variable_names=["nodes_mm","elems","parent","changed","frac"])
    x=mesh["nodes_mm"]
    e=mesh["elems"]-1
    parent=mesh["parent"].ravel()-1
    # При делении тетраэдра повторно интегрируется область с контролем неизменённых ячеек.
    supports={}
    keys={}
    for anchor in ANCHORS:
        if not anchor.startswith(person+"_"):continue
        d,r=kernel.geometry(anchor)
        check(r["info"]["static"]["mesh"]==proof["mesh"] and
              sha(d/"region.mat")==r["region_sha"],"support")
        record=remap(dict(ident,mesh=str(loc/"mesh.mat")),anchor)
        keys[anchor]=digest(record["identity"])
        supports[anchor]=sha(loc/anchor/keys[anchor]/"remap.json")
    f=loadmat(old/"fractions_q4096.mat",variable_names=["fractions"])["fractions"][parent]
    f[mesh["changed"].ravel()-1]=mesh["frac"]
    zone=(np.zeros(len(e),np.uint8) if person=="U3" else
          loadmat(job["zones"],variable_names=["zone"])["zone"].ravel()[parent])
    check(np.all(np.isin(zone,range(5))) and np.all(f[np.isin(zone,[1,2,3]),0]==1),"arm labels")
    check(np.all(f>=0) and np.all(f.sum(axis=1)==1),"material partition")
    del mesh
    v=g.volumes(x,e)
    matrices={}
    volumes=[]
    y=(x-x.mean(0))*.001
    def audit(mat,ml):
        check(mat.shape==(len(x),len(x)) and np.isfinite(mat.data).all(),"P1 shape")
        check(np.max(abs((mat-mat.T).data),initial=0)<1.e-10,"P1 symmetry")
        check(np.max(abs(mat@np.ones(len(x))))<1.e-10,"P1 constant")
        np.testing.assert_allclose(y.T@(mat@y)*1.e6,np.eye(3)*ml,atol=2.e-6,rtol=1.e-9)
    for k in range(1,10):
        w=f[:,max(k-5,0)]
        ids=w>0
        if k<=5:
            ids &= zone==(k if k<5 else 0)
        if not ids.any():
            check(person=="U3" and k<=4,"unexpected empty region")
            mat=csc_matrix((len(x),len(x)),dtype=float)
        else:
            mat=stiffness(x,e[ids],w[ids])
        ml=float(v[ids]@w[ids]/1000)
        audit(mat,ml)
        volumes.append(ml)
        matrices[f"k{k}"]=mat
        print(person,level,k,round(ml,5),flush=True)
    np.testing.assert_allclose(sum(volumes),v.sum()/1000,rtol=1.e-10)
    with TemporaryDirectory(dir=loc) as tmp:
        tmpfile=Path(tmp)/"parts.mat"
        g.matfile(tmpfile,matrices)
        del matrices
        back=loadmat(tmpfile)
        for k,ml in enumerate(volumes,1):audit(back[f"k{k}"],ml)
        g.publish(tmpfile,target)
    receipt=dict(ident,mesh=str(loc/"mesh.mat"),parts=str(target),parts_sha=sha(target),
                 ready=True,supports=supports,keys=keys,volume_ml=volumes)
    marker.write_bytes(encode(receipt))
    return receipt

if __name__=="__main__":
    for arg in sys.argv[1:]:
        p,group,lev=arg.split(":")
        properties(p,group,int(lev))
        gc.collect()
