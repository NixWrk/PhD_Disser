"""Check the geometry represented by the two MAT files. No field or material assembly."""
from inputs import np, require, ex, ZC, AREA, disk, codes, caution, STATUS
from contacts import area_centre
from surface_check import upper
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def close(v, target, atol=1e-8):
    np.testing.assert_allclose(v, target, atol=atol, rtol=0)


def indices(a, n):
    require(a.dtype.kind in "iu" and a.size and a.min() >= 1 and a.max() <= n, "MAT indices")
    return a.astype(np.int64) - 1


def areas(tri):
    a = np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]), axis=1)/2
    require(np.all(a > 0) and np.isfinite(a).all(), "degenerate face")
    return a


def nearest(x, b, tree, rmax, point, bound):
    """Minimum over triangles, including all three edges; no use of vertex snapping."""
    tri = x[b[tree.query_ball_point(point, bound+rmax+1.e-7)]]
    require(len(tri), "no projection")
    a, d, e = tri[:,0], tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]
    n = np.cross(d,e)
    dot = lambda u,v: np.einsum("...i,...i->...", u, v)
    v = dot(np.cross(point-a,e),n)/dot(n,n)
    w = dot(np.cross(d,point-a),n)/dot(n,n)
    foot = a + v[:,None]*d + w[:,None]*e
    edge = np.roll(tri, -1, axis=1)-tri
    t = np.clip(dot(point-tri,edge)/dot(edge,edge), 0, 1)
    pool = np.vstack([foot[(v>=0)&(w>=0)&(v+w<=1)], (tri+t[:,:,None]*edge).reshape(-1,3)])
    return pool[np.argmin(np.linalg.norm(pool-point, axis=1))]


def arm_ids(b0, base_pad):
    """Match the actual oriented L0 faces, not a set of nodes that could include other faces."""
    mask = np.isin(b0[:,0], base_pad[:,0])
    rows = np.flatnonzero(mask)
    lookup = {tuple(b0[j]):j for j in rows}
    require(len(lookup) == len(rows), "duplicated face")
    ids = np.array([lookup.get(tuple(f), -1) for f in base_pad])
    require(len(ids) and min(ids)>=0 and len(set(ids))==len(ids), "invalid reference arm faces")
    return ids


def arm_patch(x, b, fid, x0, b0, ids, level):
    rows = np.flatnonzero(np.isin(fid, ids))
    tri = x[b[rows]]
    ar = areas(tri)
    parent = np.searchsorted(np.sort(ids), fid[rows])
    tri0 = x0[b0[np.sort(ids)]]
    a0 = areas(tri0)
    # Check every selected parent separately. No finite-area gap or double use is allowed.
    close(np.bincount(parent, weights=ar, minlength=len(ids)), a0, 1e-9)
    require(min(np.bincount(parent)) >= 4**level, "unrefined arm triangle")
    require(len(np.unique(np.sort(b[rows],axis=1),axis=0)) == len(rows), "repeated arm faces")
    nodes = np.unique(b[rows])
    # Sharing a single vertex is insufficient. Verify edge-connected, hole-free arm patches.
    faces = b[rows]
    pairs = np.stack((faces, np.roll(faces,1,axis=1)),axis=2).reshape(-1,2)
    edges, ix, count = np.unique(np.sort(pairs,axis=1),axis=0,return_inverse=True,return_counts=True)
    incidence = coo_matrix((np.ones(ix.size),(ix.ravel(),np.repeat(np.arange(len(rows)),3)))).tocsr()
    require(count.max()<=2 and len(nodes)-len(edges)+len(rows)==1 and
            connected_components(incidence.T@incidence,directed=False)[0]==1, "arm topology")
    _, degree = np.unique(edges[count==1],return_counts=True)
    require(len(degree) and np.all(degree==2), "arm perimeter")
    return b[rows]+1, nodes, ar.sum(), np.average(tri.mean(axis=1),weights=ar,axis=0), tri, rows


def pullback(x, faces, fid, x0, b0, nodes, old):
    """P1 coarse basis evaluated at patch nodes. Independently validate the face ancestry."""
    tri = x0[b0[fid]]
    a, d, e = tri[:,0], tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]
    n = np.cross(d,e)
    n /= np.linalg.norm(n,axis=1)[:,None]
    basis = np.stack((d,e,n),axis=2)
    uvh = np.linalg.solve(basis, (x[faces]-a[:,None,:]).transpose(0,2,1))
    close(uvh[:,2],0,1e-8)
    weights = np.stack((1-uvh[:,0]-uvh[:,1],uvh[:,0],uvh[:,1]),axis=2)
    require(np.min(weights)>-1e-8, "wrong face_id")
    p = np.zeros((len(nodes), len(old)))
    row = np.searchsorted(nodes, faces)
    col = np.searchsorted(old, b0[fid])
    missing = (col == len(old)) | (old[col.clip(max=len(old)-1)] != b0[fid])
    close(weights.transpose(0,2,1)[missing], 0, 1e-8)
    col[missing] = 0
    i,j,k = np.nonzero(weights>1e-10)
    p[row[i,j], col[i,k]] = weights[i,j,k]
    close(p.sum(axis=1),1)
    close(p @ x0[old], x[nodes], 1e-7)
    return p


def check_mat(g, nodes, x, centre):
    require(g.shape == (len(nodes),)*2 and np.isfinite(g).all(), "mass shape or NaN")
    close(g, g.T, 1e-14)
    require(np.linalg.eigvalsh((g+g.T)/2).min() >= -1e-14, "indefinite mass")
    weights = g.sum(axis=1)
    require(np.all(weights > 0) and abs(weights.sum()*ZC*1e6-AREA)<1e-4, "mass area")
    close(np.average(x[nodes],weights=weights,axis=0),centre)
    block = np.block([[g, -weights[:,None]],[-weights[None,:], np.array([[weights.sum()]])]])
    require(np.linalg.norm(block.sum(axis=1))<1e-10, "partition of unity")


def check_sets(s, supports):
    require(set(supports) == {f"{code}_{k}" for code in codes(s) for k in range(1,5)}, "lead set")
    result = []
    for case in ex.tasks("base"):
        if case["subject"] != s or case["hold"]:
            continue
        leads = case["leads"]
        require(("A" not in leads[1:] and not {"R100","R200"} <= set(leads)), "physical set")
        used = set()
        for code in leads:
            for k in range(1,5):
                group = supports[f"{code}_{k}"]
                require(len(group) and used.isdisjoint(group), "common nodes " + case["id"])
                used.update(group)
        result.append(dict(leads=leads, nodes=len(used), flag=case["flag"]))
    require(len(result) == {"U1":11, "U2":20}[s], "physical set count")
    return result


def build(base, m, level):
    s, ref = base["subject"], base["ref"]
    x0 = base["mesh"]["nodes_mm"]
    b0 = indices(base["mesh"]["boundary"],len(x0))
    x = m["nodes_mm"]
    b = indices(m["boundary"],len(x))
    fid = indices(m["face_id"].ravel(),len(b0)) if level else np.arange(len(b))
    require(len(fid) == len(b) and np.all(np.bincount(fid,minlength=len(b0))), "incomplete face_id")
    bary = x[b].mean(axis=1)
    tree = cKDTree(bary)
    rmax = max(np.linalg.norm(x[f]-c[:,None,:],axis=2).max()
               for f,c in zip(np.array_split(b,16),np.array_split(bary,16)))
    pads = {"zc":np.array([[ZC]])}
    support, groups, rows, local = {}, {}, [], {}
    for code in codes(s):
        for k,q in enumerate(ref["leads"][code],1):
            key = f"{code}_{k}"
            raw = np.array(q["raw"])
            model = np.array(q["model"])
            projected = nearest(x,b,tree,rmax,raw,q["dm"])
            projection_error = np.linalg.norm(projected-model)
            require(projection_error < 1e-7, key+" projection")
            close(np.linalg.norm(raw-model),q["dm"])
            gap = None
            if code[0] in "AR":
                axis = 2 if code=="A" else 1
                axes = [j for j in range(3) if j!=axis]
                mask = np.all(abs(bary[:,axes]-model[axes]) <= rmax+1e-7,axis=1)
                gap = next(upper(x[b[mask]],[model],axis))
                flagged = s=="U2" and key in ("R100_4","R200_3")
                close(gap, 0.45580695 if flagged else 0., 1e-7)
            mass_error = None
            if code=="A":
                tag = "face"+str(k)
                face0 = indices(base["pads"][tag],len(x0))
                ids = arm_ids(b0, face0)
                faces,nodes,area,centre,polys,ix = arm_patch(x,b,fid,x0,b0,ids,level)
                pads[tag] = faces.astype(np.int32)
                if not level:
                    np.testing.assert_array_equal(faces, base["pads"][tag])
                    close(polys, q["polygons"])
                old = np.unique(face0)
                pullback(x,b[ix],fid[ix],x0,b0,nodes,old)
                arm_input = base["arm"]["items"][k-1]
                close(np.linalg.norm(centre-arm_input["input"]), arm_input["initial_to_centroid_mm"])
                close(centre,arm_input["centre"])
            else:
                nodes,mat,centre,polys = disk(x,b,tree,rmax,model,radius=q["radius_mm"])
                area = mat.sum()
                g = mat * 1e-6 / ZC
                check_mat(g,nodes,x,centre)
                support["nodes"+key] = (nodes+1).astype(base["support"]["nodes"+key].dtype)
                support["mass"+key] = g
                old = indices(base["support"]["nodes"+key].ravel(),len(x0))
                original = base["support"]["mass"+key]
                if not level:
                    np.testing.assert_array_equal(nodes, old)
                    close(g, original, 1e-13)
                candidate = np.array(tree.query_ball_point(model,q["radius_mm"]+rmax))
                ix = candidate[np.isin(b[candidate],nodes).all(axis=1)]
                p = pullback(x,b[ix],fid[ix],x0,b0,nodes,old)
                mass_error = float(np.max(np.abs(p.T@g@p-original)))
                require(mass_error<1e-12, key+" L0 mass")
            groups[key] = set(nodes)
            ar2, c2 = area_centre(polys)
            close(area, ar2)
            close(centre, c2)
            offset = np.linalg.norm(model-centre)
            transfer = np.linalg.norm(raw-centre)
            require(abs(area/AREA-1)<.1 and offset<.75, key+" footprint")
            close([area,offset,transfer],[q["area"],q["offset"],q["transfer"]])
            close(centre,q["centre"])
            require(len(old)==q["nodes"] and (not level or len(nodes)>len(old)), key+" refinement")
            local[key] = dict(raw=raw.tolist(), model=model.tolist(), projected=projected.tolist(),
                              centre=centre.tolist(), polygons=[z.tolist() for z in polys])
            rows.append(dict(subject=s,level=level,lead=code,role=q["role"],nodes=len(nodes),
                             polygons=len(polys),area_mm2=float(area),delta_area_mm2=float(area-q["area"]),
                             raw_projection_mm=q["dm"],projection_error_mm=float(projection_error),
                             offset_mm=float(offset),transfer_mm=float(transfer),
                             centre_change_mm=float(np.linalg.norm(centre-q["centre"])),
                             transfer_change_mm=float(transfer-q["transfer"]),gap_mm=gap,
                             mass_error=mass_error,flag=caution(s,code),status=STATUS))
    return pads,support,rows,local,check_sets(s,groups)
