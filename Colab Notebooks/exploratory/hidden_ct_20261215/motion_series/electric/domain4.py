"""Private forward experiment on verified RR-specific packets and series II grids."""
from pathlib import Path
import sys
import os
import ctypes as ct
from functools import cached_property, lru_cache

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
MO=HERE.parent
ES=MO.parents[1]/"electrode_search_20261215"
PRIVATE=HERE/"private"
sys.path[:0]=[str(MO),str(ES/"refinement")]
from inputs_iv import RR, queue as q, np, nib, ph, placements, sha, check
import prepare as prep
import models as m
import series_two as two
from scipy import sparse
from scipy.io import loadmat, savemat
from scipy.stats import qmc
from scipy.spatial import ConvexHull
from queue_ctl import read,write,encode,digest

PREP="2b353d43a828958d23bf27dcc76227ef7c1a8cc12c81cbc555c447b14dd2369d"
II="19e5e2004db3dc5699ba857f61cc6a4f28ca1febcc852b1f9f7c2605e9283d36"
RHO=two.base.properties("base")
FULL=m.FULL
DLL=PRIVATE/"occupancy.dll"
DYNAMIC=[0,1,4]
COEFF=1/RHO[7]-1/np.array([RHO[4],RHO[5],RHO[8]])
POINTS=(1024,4096)
np.seterr(invalid="raise",over="raise",divide="raise")

def array(x,dtype=np.float64):
    return np.ascontiguousarray(x,dtype=dtype)

def record(path,id_,version):
    a=read(path/id_/"accepted.json")
    check(a["version"]==version and a["id"]==id_ and digest(encode(a["payload"]))==a["sha256"],"invalid record")
    return a["payload"]

def mat(path,**values):
    # Deterministic header, durable local input before a request can refer to it.
    import io
    buf=io.BytesIO()
    savemat(buf,values,do_compression=True)
    buf.seek(0)
    buf.write(b"MATLAB 5.0 MAT-file. IV. Hidden-reference forward experiment.".ljust(116))
    write(path,buf.getvalue())
    return sha(path)

def sobol():
    cuts=np.sort(qmc.Sobol(3,scramble=True,seed=20261008).random_base2(12),axis=1)
    return array(np.diff(np.c_[np.zeros(len(cuts)),cuts,np.ones(len(cuts))],axis=1))

def binding():
    lib=ct.CDLL(str(DLL))
    for f,k in ((lib.atlas,7),(lib.sample,7)):
        f.argtypes=[ct.c_int]+[ct.c_void_p]*k
        f.restype=None
    return lib

def invoke(f,*args):
    check(len(args)==7 and all(a.flags.c_contiguous for a in args),"array order")
    n=len(args[0])
    check(0<n<400000 and args[0].shape==(n,4,3) and args[1].shape==(4096,4),"shape")
    f(n,*(a.ctypes.data for a in args))

def get_mesh(info,box,old,zone):
    # Preserve the row order within each tetrahedron and verify identical support
    # on both grids before sharing quadrature across mesh levels.
    d=loadmat(info["files"]["mesh"]["path"])
    x,e=d["nodes_mm"],d["elems"]-1
    parent=d["parent"].ravel()-1
    changed=d["changed"].ravel()-1
    f=old[parent]
    f[changed]=d["frac"]
    mask=np.flatnonzero(f[:,3]>0)
    selected=[]
    lo,hi,directions,caps=box
    for a in range(0,len(e),80000):
        xyz=x[e[a:a+80000]]
        keep=((xyz.min(1)<=hi)&(xyz.max(1)>=lo)).all(1)
        loc=np.flatnonzero(keep)
        if len(loc):
            proj=xyz[loc]@directions.T
            selected.append(a+loc[(proj.min(1)<=caps).all(1)])
    ix=np.union1d(np.concatenate(selected),mask)
    check(not zone[parent[ix]].any(),"arm zones in cardiac region")
    ix=ix[np.argsort(parent[ix],kind="stable")]
    print("support",info["level"],len(ix),len(np.intersect1d(ix,changed)),flush=True)
    return x[e[ix]],f[ix],e[ix],parent[ix]

def gradient(xyz,t):
    b=xyz[:,1:]-xyz[:,:1]
    vol=np.linalg.det(b)/6000
    check(vol.min()>0,"nonpositive volume")
    nodes,idx=np.unique(t,return_inverse=True)
    g=np.linalg.inv(b)*1000*np.sqrt(vol[:,None,None]*1e-6)
    g=np.concatenate([-g.sum(2,keepdims=True),g],axis=2)
    G=sparse.csr_matrix((g.ravel(),np.repeat(idx.reshape(-1,4),3,axis=0).ravel(),
                         np.arange(0,g.size+1,4)),shape=(3*len(t),len(nodes)))
    return nodes+1,G.tocsc(),vol

def identity(item):
    if item["form"]=="native":
        return ("native",item["source"],*np.round(np.ravel(item["source_lps_to_static_lps"]),12))
    return (item["form"],*np.round(item["center_mm"],12),*np.round(np.ravel(item["Q_mm_inv2"]),16))

def packet(rr,pct,k):
    return f"r{rr}_{pct}_{k}"

class Domain:
    def __init__(self):
        self.prep=prep.Preparation()
        check(self.prep.version==PREP and sha(self.prep.out/"plan.json")==PREP,"geometry version")
        self.cycles={}
        self.proof={}
        for job in self.prep.plan["tasks"]:
            if job.get("hold"):continue
            item=record(self.prep.out,job["id"],PREP)
            self.prep.accept(job,item)
            if job["kind"]=="geometry":self.cycles[job["rr"]]=item
            self.proof[job["id"]]=digest(encode(item))
        src,meta=two.load_inputs()
        prev=two.base.pinned(two.RUNS/II/"plan.json",II)
        check(prev["inputs"]==meta and prev["rho"]["base"]==RHO,"series II linkage")
        self.levels={l:src[f"U1_L{l}_fresh"] for l in (1,2)}
        self.meta={l:meta[f"U1_L{l}_fresh"] for l in (1,2)}
        self.aliases={}
        self.items={}
        known={}
        # Prioritise all real masks. Deduplicate identical anchor states only within one RR.
        for k in [FULL]+[x for x in self.prep.plan["models"] if x!=FULL]:
            for rr,cycle in self.cycles.items():
                for p in RR[rr]:
                    item=cycle["phases"][str(p)]["states"][k]
                    name=packet(rr,p,k)
                    key=(rr,identity(item))
                    if key not in known:
                        known[key]=name
                        self.items[name]=(rr,p,item)
                    self.aliases[name]=known[key]
        check(len(self.aliases)==1080 and len(self.items)>=12,"design")
        self.key=digest(encode(dict(geometry=self.proof,grids=self.meta,rho=RHO,cpp=sha(HERE/"occupancy.cpp"),
                                    code=sha(Path(__file__)),lib=sha(DLL))))
        self.path=PRIVATE/"domain"/self.key

    @lru_cache(maxsize=3)
    def mask(self,index):
        stamp,phase,_=self.prep.times[index]
        path=self.prep.files["H"+str(index)]
        return array(ph.load_mask(path,nib.load(path).affine,phase),np.uint8)

    @lru_cache(maxsize=12)
    def hull(self,index):
        # Linear extrema occur at hull vertices. Use the exact voxel half widths.
        a=np.argwhere(self.mask(index))
        return a[ConvexHull(a).vertices]

    def transform(self,rr,item):
        return np.array(item["source_lps_to_static_lps"])@self.cycles[rr]["cropped_affine"]

    @cached_property
    def box(self):
        bounds=[]
        dirs=np.indices((5,5,5)).reshape(3,-1).T-2
        dirs=dirs[np.any(dirs,axis=1)].astype(float)
        extrema=[]
        for rr,p,item in self.items.values():
            if item["form"]=="native":
                T=self.transform(rr,item)
                xyz=nib.affines.apply_affine(T,self.hull(item["source"]))
                hl=.5*np.abs(T[:3,:3]).sum(1)
                extrema.append((xyz@dirs.T).max(0)+.5*np.abs(dirs@T[:3,:3]).sum(1))
                bounds.append([xyz.min(0)-hl,xyz.max(0)+hl])
            else:
                hl=np.sqrt(np.diag(np.linalg.inv(item["Q_mm_inv2"])))
                extrema.append(dirs@item["center_mm"]+np.sqrt(np.sum((dirs@np.linalg.inv(item["Q_mm_inv2"]))*dirs,axis=1)))
                bounds.append([item["center_mm"]-hl,item["center_mm"]+hl])
        return (np.min(np.array(bounds)[:,0],0)-1e-6,np.max(np.array(bounds)[:,1],0)+1e-6,
                dirs,np.max(extrema,0)+1e-6)

    def build(self):
        self.path.mkdir(exist_ok=True,parents=True)
        self.lib=binding()
        zone_info=two.base.pinned(two.base.WORK/"zones.local.json",two.base.ZONES)
        job,=[s for s in zone_info["jobs"] if s["subject"]=="U1"]
        for k in ("frac","zones"):check(two.base.sha(job[k])==job[k+"_sha"],k)
        f=loadmat(job["frac"],variable_names=["fractions"])["fractions"]
        z=loadmat(job["zones"],variable_names=["zone"])["zone"].ravel()
        meshes=[get_mesh(s,self.box,f,z) for s in self.levels.values()]
        for a,b in zip(*meshes,strict=True):np.testing.assert_array_equal(a,b)
        pts,self.old,t,_=meshes[0]
        self.xyz=array(pts)
        nodes,G,self.vol=gradient(pts,t)
        m.close(self.vol@self.old[:,3],578.42276376191,1e-6)
        self.weights=sobol()
        st=self.prep.static
        n=len(pts)
        self.lookup=np.empty((n,4096),np.uint8)
        self.count=np.zeros((n,2,2,6),np.int32)
        coords=array(nib.affines.apply_affine(np.linalg.inv(st["affine"]),pts))
        invoke(self.lib.atlas,coords,self.weights,array(st["labels"],np.uint8),array(st["nearest"],np.uint8),
               array(st["labels"].shape,np.int32),self.lookup,self.count)
        self.count[:,1]+=self.count[:,0]
        check((self.count.sum(3)==np.array(POINTS)[None,:,None]).all(),"incomplete quadrature")
        for a in self.count.transpose(2,0,1,3):a[:,:,0]+=a[:,:,5]
        np.testing.assert_array_equal(self.count[:,1,0,:5],self.old*4096)
        self.base=self.count[:,:,:,:5].astype(float)/np.array(POINTS)[None,:,None,None]
        self.base[:,:,0,0]+=self.base[:,:,0,3]
        self.base[:,:,:,3]=0.
        check(np.all(self.base.sum(3)==1),"filled partition")
        self.support=mat(self.path/"support.mat",nodes=nodes,G=G,volume=self.vol,original=self.old)
        print("verified shared support",n,len(nodes),self.key,flush=True)

    def evaluate(self,name):
        rr,p,item=self.items[name]
        if item["form"]=="native":
            mask=self.mask(item["source"])
            d=array(mask.shape,np.int32)
            x=nib.affines.apply_affine(np.linalg.inv(self.transform(rr,item)),self.xyz)
        else:
            mask=np.zeros(1,np.uint8)
            d=np.zeros(3,np.int32)
            x=(self.xyz-item["center_mm"])@np.linalg.cholesky(item["Q_mm_inv2"])
        out=np.zeros((len(x),2,11))
        invoke(self.lib.sample,array(x),self.weights,mask,d,self.lookup,self.xyz,out)
        out[:,1]+=out[:,0]
        counts=out[:,:,:6].reshape(len(x),2,2,3)
        check(np.array_equal(counts[:,:,0].sum(2),counts[:,:,1].sum(2)),"different heart per rule")
        conflicts=out[:,1,6:8]
        meta=dict(name=name,rr=rr,phase=p,H=item["volume_ml"],center=item["center_mm"],
                  blocked=(conflicts.sum(0).astype(int)).tolist())
        if np.any(conflicts):
            check(FULL not in name,"measured shape intersects bone or leaves torso")
            return meta,None
        counts=counts/np.array(POINTS)[None,:,None,None]
        h=counts[:,:,0].sum(2)
        H=self.vol@h
        centroid=np.einsum("i,ijk->jk",self.vol,out[:,:,8:])/(H*np.array(POINTS))[:,None]
        check(np.max(abs(H-item["volume_ml"]))<2 and np.max(abs(centroid-item["center_mm"]))<.5,
              "quadrature error >2 ml or 0.5 mm")
        remain=self.base[:,:,:,DYNAMIC]-counts
        check(remain.min()>=0 and np.all(remain.sum(3)+self.base[:,:,:,2]+h[:,:,None]==1),"partition")
        dsigma=(self.old[:,None,None,DYNAMIC]-remain)@COEFF
        # The subtraction above includes possible quadrature differences of bone at 1024.
        dsigma+=(self.old[:,2]-self.base[:,:,:,2].transpose(1,2,0)).transpose(2,0,1)*(1/RHO[7]-1/RHO[6])
        actual=remain@np.reciprocal(np.array(RHO)[[4,5,8]])+self.base[:,:,:,2]/RHO[6]+h[:,:,None]/RHO[7]
        m.close(dsigma,actual-(self.old@np.reciprocal(np.array(RHO)[4:]))[:,None,None],1.e-13)
        meta.update(volumes=H.tolist(),centroids=centroid.tolist(),
                    tissue_ml=np.einsum("i,ijkw->jkw",self.vol,remain).tolist())
        return meta,dict(dsigma=dsigma.reshape(len(x),4),heart=h)

    def generate(self,pilot=False):
        self.build()
        names=list(self.items)[:12 if pilot else None]
        info={}
        import time
        start=time.monotonic()
        for i,name in enumerate(names):
            dst=self.path/(name+".mat")
            receipt=dst.with_suffix(".json")
            if receipt.exists():
                row=read(receipt)
                check(row["name"]==name and (not row.get("sha") or sha(dst)==row["sha"]),"stale packet")
            else:
                row,values=self.evaluate(name)
                if values is not None:row["sha"]=mat(dst,**values)
                write(receipt,encode(row))
            info[name]=row
            if (i+1)%25==0 or i<12:
                print(i+1,len(names),name,row["blocked"],round(time.monotonic()-start,1),flush=True)
        result=dict(key=self.key,proof=self.proof,support=self.support,items=info,
                    aliases={k:v for k,v in self.aliases.items() if v in info})
        write(self.path/("pilot.json" if pilot else "all.json"),encode(result))
        print("total",len(info),"conflicts",sum("sha" not in v for v in info.values()),flush=True)

if __name__=="__main__":
    check(len(sys.argv)==2 and sys.argv[1] in ("pilot","all"),"mode")
    with q.lock(PRIVATE/"domain"):
        Domain().generate(sys.argv[1]=="pilot")
