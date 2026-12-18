"""Измерение качества тетраэдров под площадками и вокруг них."""
import mesh as g
from mesh import p,m,b,np,check,read,sha,ROOT
from itertools import combinations
import csv,sys,gc
from scipy.spatial import cKDTree


def inspect(person,loc,level,leads):
    path=loc/"mesh.mat"
    check(sha(path)==read(loc/"ready.json")["sha"],"grid")
    q=m.loadmat(path,variable_names=["nodes_mm","elems","boundary","face_id"])
    geom=b.pack6.Boundary(q)
    x=geom.x
    elems=q["elems"]-1
    props=b.pack6.proposals(person)
    touches={}
    rows=[]
    for lead in leads:
        for i,desc in enumerate(props[lead]):
            ids,mass,area,da,dc=geom.project(desc)
            ids-=1
            cen=x[ids].T@mass.sum(1)/mass.sum()
            if "faces" in desc:
                faces=np.flatnonzero(np.isin(geom.fid,desc["faces"]))
            else:
                center=np.array(desc["xyz"])
                radius=desc["radius"]
                _,_,_,polys=b.pack6.disk(x,geom.b,geom.tree,geom.rmax,center,radius=radius)
                # Центр тяжести вершин каждого выпуклого многоугольника лежит внутри своей грани.
                candidates=np.array(geom.tree.query_ball_point(center,radius+geom.rmax))
                tri=x[geom.b[candidates]]
                o=tri[:,0];u=tri[:,1]-o;v=tri[:,2]-o
                M=np.linalg.inv(np.stack([u,v,np.cross(u,v)],axis=2))
                faces=[]
                for pt in (z.mean(0) for z in polys):
                    a,h,d=np.einsum("ijk,ik->ij",M,pt-o).T
                    ok=(a>=-1.e-8)&(h>=-1.e-8)&(a+h<=1+1.e-8)&(np.abs(d)<1.e-6)
                    check(ok.any(),"intersection")
                    scores=np.where(ok,np.minimum(np.minimum(a,h),1-a-h),-np.inf)
                    faces.append(candidates[np.argmax(scores)])
                check(len(faces)==len(set(faces)),"repeated face")
            check(np.array_equal(np.unique(geom.b[faces]),ids),"support")
            touches[len(rows)]=(ids,geom.b[faces])
            rows.append(dict(person=person,level=level,lead=lead,pole=desc["pole"],patch=i+1,
                 nodes=len(ids),faces=len(faces),area_mm2=area,area_error_mm2=da,centre_error_mm=dc,
                 target_to_centre_mm=np.linalg.norm(cen-desc["xyz"])))
    use=np.zeros(len(x),bool)
    for ids,_ in touches.values():use[ids]=True
    pool=elems[use[elems].any(axis=1)]
    for i,(ids,faces) in touches.items():
        local=pool[np.isin(pool,ids).any(axis=1)]
        fset={tuple(f) for f in np.sort(faces,axis=1)}
        inside=[]
        for j in combinations(range(4),3):
            block=np.sort(local[:,list(j)],axis=1)
            inside.extend(k for k,t in enumerate(block) if tuple(t) in fset)
        check(len(inside)==len(faces),"tetrahedra")
        pos=x[local]
        longest=np.max([np.linalg.norm(pos[:,k]-pos[:,j],axis=1) for k,j in combinations(range(4),2)],axis=0)
        cond=np.linalg.cond(pos[:,1:]-pos[:,:1])
        ratio=m.g.refine_screened.__globals__["mean_ratio"](pos)
        sel=np.unique(inside)
        rows[i].update(neighbours=len(local),under=len(sel),h_all_mm=np.median(longest),
            h_under_mm=np.median(longest[sel]),h_max_mm=longest[sel].max(),
            quality_min=ratio[sel].min(),condition_max=cond[sel].max())
        check(ratio.min()>=.01 and cond.max()<=10000,"quality")
    return rows


def run(key):
    data=[]
    for level in [1,2]:
        if key in ("U1","U3"):
            who=key;loc=m.OUT/f"{who}_all_L{level}"
            leads=sorted(k for k in m.centres(who,"all") if k[0] in "BLR" and k in read(loc/"pads/report.json")["checked"]
                         and "error" not in read(loc/"pads/report.json")["checked"][k])
        else:
            who=g.FAM[key][0];loc=g.path(key,level);leads=g.targets(key)
        data+=inspect(who,loc,level,leads);gc.collect()
    output=ROOT/("surface_"+key+".csv")
    with output.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,list(data[0]),lineterminator="\n");writer.writeheader();writer.writerows(data)
    print(key,len(data),flush=True)

if __name__=="__main__":
    for key in sys.argv[1:]:run(key)
