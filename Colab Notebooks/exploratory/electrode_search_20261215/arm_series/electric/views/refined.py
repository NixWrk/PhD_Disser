"""Check the frozen plane triangulations and the 24 geometry payloads, independently of their producer."""
from inputs_iii import (np, ES, GEOMETRY, MESH, PADS, SUBJECTS, SERIES_II, FIXED, ad, read,
                        require, sha, pinned, loadmat, series, room, electrodes, SIDES)
from surface import topology, boxes, norm
from shapely.geometry import Polygon
from shapely.ops import unary_union
from surface_check import upper
from trimesh.triangles import closest_point


def batches(n,size=50000):
    for i in range(0,n,size):
        yield slice(i,i+size)


def original_plan():
    info = pinned(ES/"refinement/private/runs"/SERIES_II/"plan.json",SERIES_II)
    require(info["device"]=="Scorpion" and info["frequency"]==100000
            and info["kind"]=="refinement_L1_L2","series II")
    return info["inputs"]


def read_grid(s,level,plan,m):
    tag = f"{s}_L{level}"
    d = MESH/tag
    h = read(d/"ready.json")
    records,meta = electrodes(s,level)
    sheet = PADS/f"{s}_L1_L2.png"
    for variant in ("fresh","inherit"):
        p = plan[tag+"_"+variant]
        require(p["grid"]==meta["mesh_marker_sha"]==sha(d/"ready.json") and
                p["pads"]==sha(PADS/tag/"ready.json") and p["sheet"]==sha(sheet)
                and p["files"]["mesh"]==h["sha"]==meta["mesh_sha"]
                and p["files"]["pads"]==meta["pads_sha"]
                and p["files"]["support"]==meta["support_sha"],"version II grid and electrodes")
    require(h["subject"]==s and h["level"]==level and
            h["parent_sha"]==m.files["mesh"]["sha"] and h["sha"]==sha(d/"mesh.mat"),"mesh SHA")
    g = loadmat(d/"mesh.mat",variable_names=["nodes_mm","elems","boundary","face_id",
                                            "parent","immediate_parent"])
    x,e,b = g["nodes_mm"],g["elems"]-1,g["boundary"]-1
    root,prev,fid = [g[k].ravel()-1 for k in ("parent","immediate_parent","face_id")]
    require(np.array_equal(x[:len(m.x)],m.x) and x.dtype==np.float64 and
            len(root)==len(prev)==len(e)==h["elements"] and len(x)==h["nodes"]
            and e.min()>=0 and e.max()<len(x) and root.min()==0 and root.max()==len(m.e)-1,
            "grid indices")
    return dict(tag=tag,sha=h["sha"],x=x,e=e,b=b,root=root,prev=prev,fid=fid,records=records)


def check_partition(uv,parents,q):
    """Integer barycentric lattice of a refined parent. Verify every distinct triangulation."""
    u,v = uv[:,:,0],uv[:,:,1]
    require(np.all((u>=0)&(v>=0)&(u+v<=q)),"outside parent triangle")
    det = ((u[:,1]-u[:,0])*(v[:,2]-v[:,0])-(v[:,1]-v[:,0])*(u[:,2]-u[:,0]))
    require((det>0).all(),"reversed child face")
    _,inverse,count = np.unique(parents,return_inverse=True,return_counts=True)
    require(np.all(np.bincount(inverse,weights=det)==q*q),"parent area")
    # Canonical triangle keys are independent of vertex permutation and child order.
    base = (q+1)**2
    triples = np.sort((q+1)*u+v,axis=1)
    keys = (triples[:,0]*base+triples[:,1])*base+triples[:,2]
    order = np.lexsort((keys,inverse))
    pos = np.arange(len(keys))-np.repeat(np.cumsum(count)-count,count)
    patterns = np.full((len(count),q*q),-1,dtype=np.int64)
    patterns[inverse[order],pos] = keys[order]
    unique = np.unique(patterns,axis=0)
    expected = Polygon([(0,0),(q,0),(0,q)])
    for pattern in unique:
        k = pattern[pattern>=0]
        tri = np.column_stack((k//(base*base),k//base%base,k%base))
        tiles = [Polygon(np.column_stack((r//(q+1),r%(q+1)))) for r in tri]
        union = unary_union(tiles)
        require(union.equals(expected) and sum(t.area for t in tiles)==union.area,"gap or overlap")
    return len(unique)


def partition(m,g,level):
    x,b,fid = g["x"],g["b"],g["fid"]
    require(len(fid)==len(b) and fid.min()==0 and fid.max()==len(m.boundary)-1,"face_id")
    counts = np.bincount(fid)
    require(np.all(counts>0),"missing parent")
    divided = counts[fid]>1
    a = m.boundary[fid[~divided]]
    t = b[~divided]
    require(np.logical_or.reduce([np.all(np.roll(t,i,axis=1)==a,axis=1)
                                  for i in range(3)]).all(),"unrefined face")
    parent = m.boundary[fid[divided]]
    children = b[divided]
    p = m.x[parent]
    d,e = p[:,1]-p[:,0],p[:,2]-p[:,0]
    basis = np.stack((d,e,np.cross(d,e)),axis=2)
    uv = np.linalg.solve(basis,(x[children]-p[:,:1]).transpose(0,2,1))[:,:2].transpose(0,2,1)
    q = 2**level
    grid = np.rint(uv*q).astype(np.int64)
    require(np.max(np.abs(uv*q-grid))<1e-8,"not dyadic subdivision")
    patterns = check_partition(grid,fid[divided],q)
    weights = np.concatenate((q-grid.sum(2,keepdims=True),grid),axis=2)/q
    require(norm(weights@p-x[children]).max()<1e-9,"surface interpolation")
    topo = topology(x,b)
    return dict(parent=parent,child=children,w=weights,topology=topo,patterns=patterns,
                split=int((counts>1).sum()),whole=int((counts==1).sum()))


def read_shape(s,level,shape,g):
    require(s in SUBJECTS and level in (1,2) and shape in FIXED,"excluded identifiers")
    d = GEOMETRY/f"{s}_L{level}"
    npz,marker,mat = [d/(shape+ext) for ext in (".npz",".json",".mat")]
    header = read(marker)
    require(header["subject"]==s and header["level"]==level and header["shape"]==shape
            and header["mesh_sha"]==g["sha"] and header["series_ii"]==SERIES_II
            and header["root_manifest"]==ad.MANIFEST and header["ok"] is True
            and sha(npz)==header["sha"] and sha(mat)==header["nodes_sha"],"geometry metadata")
    raw = ad.unpack(npz)
    require(set(raw)=={"x","ids","zones","bone","fat","bone_inherit","fat_inherit"},"NPZ schema")
    x = raw["x"]
    coords = loadmat(mat,variable_names=["nodes_mm"])["nodes_mm"]
    require(x.dtype==coords.dtype==np.float64 and x.shape==coords.shape==g["x"].shape
            and np.isfinite(x).all() and x.tobytes()==coords.tobytes(),"MAT / NPZ coordinates")
    report = read(GEOMETRY/"checks"/g["tag"]/(shape+".json"))
    require((report["subject"],report["level"],report["shape"])==(s,level,shape),"audit identity")
    return raw,report,header


def child_coordinates(a,x,g,partition):
    require(np.array_equal(x[:len(a)],a),"altered L0 coordinates")
    pa = a[partition["parent"]]
    ch = x[partition["child"]]
    maximum = float(norm(ch-partition["w"]@pa).max())
    require(maximum<1e-9,"non-affine surface displacement")
    normal = lambda t: np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    pn,cn = normal(pa),normal(ch)
    require((np.einsum("ni,ni->n",pn,cn)>0).all(),"child orientation")
    err = np.abs(norm(cn)-norm(pn)*np.linalg.det(partition["w"]))/2
    require(err.max()<1e-9,"child area")
    return maximum,float(err.max())


def material_ids(m):
    selected = np.isin(m.z,(1,2,3))
    for side,_,_ in SIDES:
        for shape in FIXED:
            with np.load(ad.ROOT/m.subject/side/(shape+"_change.npz"),allow_pickle=False) as edit:
                selected[edit["changed"]] = True
    require(np.all(m.f[selected,0]==1),"non-soft material in edited region")
    return selected


def material_check(m,g,raw,report,shape,edit,level,ids):
    x = raw["x"]
    ad.unique(raw["ids"],len(g["e"]))
    root = g["root"][ids]
    zones = raw["zones"]
    require(np.array_equal(raw["ids"],ids) and np.array_equal(zones,m.z[root]),"ids/zones")
    moved = (x!=g["x"]).any(axis=1)
    require((not moved.any())==(shape=="reference"),"shape displacement")
    selected = np.zeros(len(g["e"]),dtype=bool)
    selected[ids] = True
    for part in batches(len(g["e"]),100000):
        require(not (moved[g["e"][part]].any(1)&~selected[part]).any(),"unaccounted change")
    distal = np.isin(zones,(1,2,3))
    vol = np.empty(len(ids))
    for sel in batches(len(ids)):
        a,b,c,d = x[g["e"][ids[sel]]].transpose(1,0,2)
        vol[sel] = np.einsum("ij,ij->i",np.cross(b-a,c-a),d-a)/6000
    require(np.isfinite(vol).all() and vol.min()>0,"nonpositive volume")
    if level==2:
        path = GEOMETRY/f"{m.subject}_L1"/(shape+".npz")
        require(sha(path)==read(path.with_suffix(".json"))["sha"],"previous NPZ")
        with np.load(path,allow_pickle=False) as prev:
            previous_ids = prev["ids"]
            ip = g["prev"][ids]
            index = np.searchsorted(previous_ids,ip)
            require((index<len(previous_ids)).all() and
                    np.array_equal(previous_ids[index],ip),"previous parent")
            for name in ("bone","fat"):
                require(np.array_equal(raw[name+"_inherit"],prev[name][index]),"inherited L1 mask")
    out = dict(cells=len(ids),moved_nodes=int(moved.sum()),distal_ml=float(vol[distal].sum()))
    errors = []
    for side,sign,_ in SIDES:
        ref = m.ref[side]["ids"]
        sub = np.isin(root,ref)
        loc = np.searchsorted(ref,root[sub])
        for suffix in ("","_inherit"):
            b,f = (raw[name+suffix] for name in ("bone","fat"))
            require(b.shape==f.shape==ids.shape and not b[~distal].any()
                    and not f[~distal].any(),"edited outside distal masks")
            ad.check_masks(b[sub],f[sub],vol[sub])
            for name,part in (("bone",b),("fat",f)):
                if level==1 and suffix:
                    require(np.array_equal(part[sub],edit[side][name][loc]),"inherited L0 mask")
                target = edit[side][name]*edit[side]["volume_ml"]
                sums = np.bincount(loc,weights=part[sub]*vol[sub],minlength=len(ref))
                errors.append(float(np.max(abs(target-sums))))
        require(np.all(sign*x[g["e"][ids[sub],0],0]>0),"wrong arm side")
    for field in ("bone","fat","bone_inherit","fat_inherit"):
        out[field+"_ml"] = float(vol @ raw[field])
    for name in ("distal_ml","bone_ml","fat_ml","bone_inherit_ml","fat_inherit_ml"):
        ad.near(out[name],report[name],name,1e-7)
    require(max(errors)<1e-9 and report["ids"]==len(ids) and report["distal"]==int(distal.sum()),
            "material mismatch")
    out["tissue_error_ml"] = max(errors)
    return out


def contacts(records,old,x,b,s,level,shape):
    """Independent nearest point search on triangular faces, full area and actual P1 support."""
    room(1)
    tri = x[b]
    lo,hi = boxes(tri)
    result = []
    groups = {}
    for key,(q,nodes,faces,g) in records.items():
        code,k = key.split("_")
        role = series.ROLES[int(k)-1]
        point,p = np.array(q["raw"]),np.array(q["model"])
        require(nodes.min()>=0 and nodes.max()<len(x) and np.array_equal(old[nodes],x[nodes]),
                "support moved "+key)
        if faces is None:
            weights = g.sum(1)
            area = float(weights.sum()*1e4)
            centroid = np.average(x[nodes],weights=weights,axis=0)
            require(abs(area-np.pi*2.5**2)<1e-4,"disk area")
        else:
            t = x[faces]
            weights = norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]))/2
            area = float(weights.sum())
            centroid = np.average(t.mean(1),weights=weights,axis=0)
            on = closest_point(t,np.tile(p,(len(t),1)))
            require(norm(on-p).min()<1e-6 and np.all(weights>0),"projected centre off A")
        ad.near(area,q["area"],"area")
        ad.near(centroid,q["centre"],"area centre")
        r = q["dm"]+1e-6
        take = ((lo[:,0]<=point[0]+r)&(hi[:,0]>=point[0]-r)&
                (lo[:,1]<=point[1]+r)&(hi[:,1]>=point[1]-r)&
                (lo[:,2]<=point[2]+r)&(hi[:,2]>=point[2]-r))
        target = tri[take]
        require(len(target)>0,"no local surface")
        near = closest_point(target,np.tile(point,(len(target),1)))
        dist = norm(near-point)
        err = float(norm(near[dist.argmin()]-p))
        require(err<1e-6 and abs(dist.min()-q["dm"])<1e-7,"closest point "+key)
        gap = None
        if code[0] in "AR":
            j = 2 if code=="A" else 1
            u = 3-j
            hit = ((lo[:,0]<=p[0]+1e-7)&(hi[:,0]>=p[0]-1e-7)&
                   (lo[:,u]<=p[u]+1e-7)&(hi[:,u]>=p[u]-1e-7))
            gap = next(upper(tri[hit],[p],j))
            ad.near(gap,.45580695 if s=="U2" and key in ("R100_4","R200_3") else 0.,
                    "directional gap",1e-7)
        transfer = float(norm(centroid-point))
        ad.near(transfer,q["transfer"],"transfer")
        groups[key] = set(nodes)
        result.append(dict(subject=s,level=level,shape=shape,lead=code,role=role,
                           nodes=len(nodes),moved=0,area_mm2=area,area_error_mm2=abs(area-q["area"]),
                           centre_error_mm=float(norm(centroid-q["centre"])),projection_error_mm=err,
                           transfer_mm=transfer,gap_mm=gap,
                           flag="posterior_contour" if code.startswith("R") else "",
                           disputed_U2=int(s=="U2" and code.startswith("R"))))
    for task in series.tasks("base"):
        if task["subject"]!=s or task["hold"]:
            continue
        used = set()
        for code in task["leads"]:
            for k in range(1,5):
                group = groups[f"{code}_{k}"]
                require(used.isdisjoint(group),"common electrode nodes")
                used.update(group)
    return result
