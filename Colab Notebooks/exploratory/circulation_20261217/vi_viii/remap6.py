"""Пересчитать доли в изменившихся тетраэдрах. Электрических решений нет."""
from refine6 import HOME, OUT, src, g, np, loadmat, check, sha, pinned, read, encode, digest
from pathlib import Path
from size import kernel
from geometry6 import Size, d, nib, POINTS, STEPS

def support(grid, anchor):
    base,record=kernel.geometry(anchor)
    region=loadmat(base/"region.mat")
    m=loadmat(grid["mesh"],variable_names=["parent","changed","nodes_mm","elems","frac"])
    indices=np.flatnonzero(np.isin(m["parent"].ravel(),region["parent"].ravel()))
    return base,record,region,m,indices

def mapping(reg,mesh,pick):
    parents=reg["parent"].ravel()
    ids=mesh["parent"].ravel()[pick]
    unique,counts=np.unique(ids,return_counts=True)
    check(np.array_equal(unique,np.sort(parents)),"parent coverage")
    order=np.argsort(parents)
    old=order[np.searchsorted(unique,ids)]
    check(np.array_equal(parents[old],ids),"child index")
    elem=mesh["elems"][pick]
    x=mesh["nodes_mm"]
    xyz=x[elem-1]
    vol=np.linalg.det(xyz[:,1:]-xyz[:,:1])/6000
    check(vol.min()>0,"child orientation")
    np.testing.assert_allclose(np.bincount(old,vol),reg["volume"].ravel(),rtol=1.e-10,atol=1.e-10)
    moving=counts[np.searchsorted(unique,ids)]>1
    check(np.array_equal(elem[~moving],reg["elem"][old[~moving]]),"unmodified cells")
    v=x[reg["elem"][old[moving]]-1]
    bary=(xyz[moving]-v[:,:1])@np.linalg.inv(v[:,1:]-v[:,:1])
    check(np.min(bary,initial=0)>-1.e-7 and np.max(bary.sum(2),initial=0)<1.0000001,"cell containment")
    changed=mesh["changed"].ravel()-1
    _,ii,jj=np.intersect1d(pick,changed,return_indices=True)
    check(np.array_equal(ii,np.flatnonzero(moving)) and
          not np.any(mesh["frac"][~np.isin(changed,pick),3]),"changed support")
    fractions=reg["original"][old].copy()
    fractions[ii]=mesh["frac"][jj]
    check((fractions>=0).all() and (fractions.sum(1)==1).all(),"composition")
    return old,moving,xyz,vol,fractions

class Local(Size):
    def __init__(self,anchor,grid,path,record,reg,mesh,pick,geometry):
        super().__init__(anchor)
        check(record["key"]==self.key,"reference version")
        self.oldids,moving,xyz,self.vol,self.old=geometry
        self.xyz=d.array(xyz)
        self.fixed=~moving
        self.path=path
        self.path.mkdir(exist_ok=True,parents=True)
        self.mesh=mesh
        self.pick=pick

    def build(self):
        # Независимая проверка атласа на всех локальных ячейках, включая неизменённые.
        self.weights=d.sobol()
        self.lib=d.binding()
        st=self.static
        n=len(self.xyz)
        self.lookup=np.empty((n,4096),np.uint8)
        counts=np.zeros((n,2,2,6),np.int32)
        coords=d.array(nib.affines.apply_affine(np.linalg.inv(st["affine"]),self.xyz))
        d.invoke(self.lib.atlas,coords,self.weights,d.array(st["labels"],np.uint8),
                 d.array(st["nearest"],np.uint8),d.array(st["labels"].shape,np.int32),
                 self.lookup,counts)
        counts[:,1]+=counts[:,0]
        counts[:,:,:,0]+=counts[:,:,:,5]
        np.testing.assert_array_equal(counts[:,1,0,:5],self.old*4096)
        self.base=counts[:,:,:,:5].astype(float)/np.array(POINTS)[None,:,None,None]
        self.base[:,:,0,0]+=self.base[:,:,0,3]
        self.base[:,:,:,3]=0.
        check(np.all(self.base>=0) and np.all(self.base.sum(3)==1),"new atlas")
        self.support=d.mat(self.path/"region.mat",elem=self.mesh["elems"][self.pick],
                 volume=self.vol,original=self.old,parent=self.mesh["parent"].ravel()[self.pick],
                 child=self.pick+1)

def remap(grid,anchor):
    base,rec,reg,mesh,pick=support(grid,anchor)
    geometry=mapping(reg,mesh,pick)
    old,moving,xyz,vol,f=geometry
    identity=dict(anchor=anchor,mesh=grid["mesh_sha"],program=sha(__file__),key=rec["key"],
                  baseline=rec["region_sha"],geometry=sha(base/"geometry.json"))
    path=Path(grid["mesh"]).parent/anchor/digest(identity)
    receipt=path/"remap.json"
    if receipt.exists():
        r=read(receipt)
        check(r["identity"]==identity and r["region_sha"]==sha(Path(r["folder"])/"region.mat"),"remap stamp")
        return r
    path.mkdir(exist_ok=True,parents=True)
    if not moving.any():
        prev=next(iter(rec["grids"].values()))
        reference=loadmat(prev["mesh"],variable_names=["nodes_mm"])["nodes_mm"]
        kernel.compatible(reg,mesh,reference,len(mesh["nodes_mm"]))
        folder=base
        steps=rec["steps"]
        regional=rec["region_sha"]
    else:
        folder=path
        model=Local(anchor,grid,path,rec,reg,mesh,pick,geometry)
        model.build()
        steps=[model.evaluate(k) for k in STEPS]
        regional=model.support
        for a,b in zip(rec["steps"],steps,strict=True):
            check(not b["reasons"] and a["step_ml"]==b["step_ml"],"local rejection")
            for r,t in zip(a["integrations"],b["integrations"],strict=True):
                check(r["points"]==t["points"] and sha(base/r["file"])==r["sha"],"quadrature")
                new=loadmat(path/t["file"])["counts"]
                ori=loadmat(base/r["file"])["counts"]
                np.testing.assert_array_equal(new[~moving],ori[old[~moving]])
    err=[]
    for q in POINTS:
        _,issues=kernel.describe(steps,q)
        check(not issues,"bad geometry")
        j=POINTS.index(q)
        err.extend(abs(a["integrations"][j]["ml"]-b["integrations"][j]["ml"])
                   for a,b in zip(rec["steps"],steps,strict=True))
    r=dict(identity=identity,parents=len(reg["elem"]),split=len(np.unique(old[moving])),
           children=int(moving.sum()),cells=len(pick),max_difference_ml=max(err),region_sha=regional,
           folder=str(folder),steps=steps)
    receipt.write_bytes(encode(r))
    print(anchor,r["split"],r["children"],r["max_difference_ml"],flush=True)
    return r

def validate(record,grid,info,anchor):
    a=info["identity"]
    check(a["anchor"]==anchor and a["mesh"]==grid["mesh_sha"] and a["program"]==sha(__file__)
          and a["key"]==record["key"] and a["baseline"]==record["region_sha"],"remap origin")
    f=Path(grid["mesh"]).parent/anchor/digest(a)/"remap.json"
    check(sha(f)==grid["supports"][anchor],"remap receipt")
    kernel.file_info(Path(info["folder"])/"region.mat",info["region_sha"])
    check([x["step_ml"] for x in info["steps"]]==list(STEPS),"remapped steps")
    return Path(info["folder"]),dict(record,steps=info["steps"],region_sha=info["region_sha"])
