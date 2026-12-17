"""VI. Матрицы площадок и проверка полюсов на обновлённой границе, без решения поля."""
from materials6 import HOME, OUT, grid_info, g, np, loadmat, kernel, sha, check, encode, digest
from refine6 import proposals
from design import physical, rows, save
from pathlib import Path
import sys
import gc
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pads import disk, ZC, AREA, MASS

ROLES=("I+","V+","V-","I-")

def shape(leads,patches):
    terminal=[]
    for i,k in enumerate(leads):
        pol=[v["pole"] for v in patches[k]]
        expected={"A14":[1,4,4,1],"A22":[2,2,2,2]}.get(k,[1,1,1,1])
        check([pol.count(p) for p in ROLES]==expected and set(pol)==set(ROLES),"contacts per terminal")
        terminal.extend(4*i+1+ROLES.index(p) for p in pol)
    port=np.kron(np.eye(len(leads),dtype=int),np.array([[1,0],[0,1],[0,-1],[-1,0]]))
    return np.array(terminal),kernel.check_ports(leads,port)

def whole(x,tri):
    ids,index=np.unique(tri,return_inverse=True)
    index=index.reshape(-1,3)
    p,q,r=x[tri].transpose(1,0,2)
    a=np.linalg.norm(np.cross(q-p,r-p),axis=1)/2
    check(len(a)>0 and min(a)>0,"whole face")
    m=coo_matrix(((a[:,None,None]*MASS).ravel(),
        (np.repeat(index,3,axis=1).ravel(),np.tile(index,(1,3)).ravel())),shape=(len(ids),len(ids))).tocsc()
    check(connected_components(m,directed=False)[0]==1,"disconnected surface")
    return ids,m.toarray()

class Boundary:
    def __init__(self,m):
        self.x=m["nodes_mm"]
        self.b=m["boundary"].astype(int)-1
        self.fid=m["face_id"].ravel().astype(int)
        self.surface=np.unique(self.b)+1
        tri=self.x[self.b]
        bary=tri.mean(axis=1)
        self.tree=cKDTree(bary)
        self.rmax=float(np.linalg.norm(tri-bary[:,None,:],axis=2).max())

    def project(self,p):
        check(p["qc"]=="pass","unreviewed contact")
        x=self.x
        if "faces" in p:
            check("radius" not in p and len(p["faces"])>0,"ambiguous support")
            hits=np.isin(self.fid,p["faces"])
            check(set(self.fid[hits])==set(p["faces"]),"face lineage")
            ids,w=whole(x,self.b[hits])
        else:
            ids,w,_,_=disk(x,self.b,self.tree,self.rmax,np.array(p["xyz"]),radius=p["radius"])
        area=float(w.sum())
        centre=x[ids].T@w.sum(1)/area
        err=float(np.linalg.norm(centre-p["centre"]))
        delta=abs(area-p["area"])
        check(abs(area/AREA-1)<.1 and delta<1.e-4 and err<1.e-5,"contact shape")
        return ids+1,w*(1.e-6/ZC),area,delta,err

def assemble(desc,patches,prepared,surface):
    leads=desc["leads"].split("+")
    record=desc["record_id"] or None
    kernel.check_session(desc["person"],leads,record)
    terminal,ports=shape(leads,patches)
    data={"terminal":terminal,"zc":ZC}
    areas=[]
    for k,item in enumerate([v for lead in leads for v in prepared[lead]],1):
        ids,w,a,_,_=item
        data[f"nodes{k}"]=ids
        data[f"mass{k}"]=w
        areas.append(a)
    data["area_mm2"]=np.array(areas)
    kernel.check_pads(data,surface,len(ports))
    return data,ports,leads

def build(person,group,level):
    loc,grid=grid_info(person,group,level)
    out=loc/"pads"
    out.mkdir(exist_ok=True)
    boundary=Boundary(loadmat(loc/"mesh.mat",variable_names=["nodes_mm","boundary","face_id"]))
    proposals_all=proposals(person)
    candidates={k:v for k,v in proposals_all.items() if k in grid["leads"]}
    cache={}
    prepared={}
    checks={}
    for k,v in candidates.items():
        try:
            values=[]
            for patch in v:
                key=digest(patch)
                if key not in cache:cache[key]=boundary.project(patch)
                values.append(cache[key])
            prepared[k]=values
            checks[k]=dict(count=len(values),area_error=max(t[3] for t in values),
                           transfer_error=max(t[4] for t in values))
        except (ValueError,RuntimeError,AssertionError) as err:
            checks[k]=dict(error=str(err))
    report={}
    for desc in physical()[0]:
        if desc["person"]!=person:continue
        code=desc["set_id"]
        leads=desc["leads"].split("+")
        if desc["role"]=="pair_pending":
            report[code]={"error":"wiring"};continue
        if not set(leads)<=prepared.keys():
            report[code]={"error":"support_missing" if set(leads)<=candidates.keys() else "unavailable"}
            continue
        try:
            data,ports,leads=assemble(desc,candidates,prepared,boundary.surface)
            key=digest(dict(leads=leads,contacts=[candidates[k] for k in leads],mesh=grid["sha"],program=sha(__file__)))
            f=out/(key+".mat")
            if not f.exists():
                g.matfile(f,data)
            saved=loadmat(f)
            for name,v in data.items():check(np.array_equal(saved[name],np.atleast_2d(v)),"readback")
            kernel.check_pads(saved,boundary.surface,len(ports))
            report[code]=dict(subject=person,level=level,mesh_sha=grid["sha"],leads=leads,
                record_id=desc["record_id"] or None,ports=ports.tolist(),path=str(f),sha=sha(f),
                device="Scorpion",frequency=100000,verified=True,shown=False,approved=False)
        except (ValueError,RuntimeError,AssertionError) as err:
            report[code]={"error":str(err)}
    result=dict(sha=grid["sha"],contacts=digest(candidates),program=sha(__file__),
                checked=checks,sets=report)
    (out/"report.json").write_bytes(encode(result))
    print(person,group,level,len(prepared),"leads",sum("error" not in r for r in report.values()),
          "sets", {k:r["error"] for k,r in checks.items() if "error" in r},flush=True)
    return result

if __name__=="__main__":
    for arg in sys.argv[1:]:
        p,group,lev=arg.split(":")
        build(p,group,int(lev))
        gc.collect()
