"""Geometry only. Complete AABB search, separating axes and feature distances in mm."""
import numpy as np
from rtree.index import Index, Property

EPS = 1e-8
BATCH = 24000


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def dot(a,b):
    return np.einsum("...i,...i->...",a,b)


def norm(a):
    return np.sqrt(dot(a,a))


def unit(v):
    size = norm(v)
    return v / np.where(size>1e-14,size,1.)[...,None]


def topology(x,b):
    """Two opposite uses per edge and one closed fan at each surface vertex."""
    check(b.dtype.kind in "iu" and b.ndim==2 and b.shape[1]==3
          and b.min()>=0 and b.max()<len(x) and np.isfinite(x).all(),"boundary data")
    ids = np.unique(b)
    check(len(np.unique(x[ids],axis=0))==len(ids),"coincident boundary nodes")
    v = b.ravel().astype(np.int64)
    w = np.roll(b,-1,axis=1).ravel()
    check((v!=w).all() and len(v)%2==0,"collapsed edge or open surface")
    key = np.minimum(v,w)*len(x)+np.maximum(v,w)
    order = np.argsort(key).reshape(-1,2)
    a,c = order.T
    check((key[a]==key[c]).all() and np.all(np.diff(key[a])>0) and
          (v[a]==w[c]).all(),"boundary not oriented or not two faces per edge")
    # Cross the current half-edge and take the next half-edge at that vertex.
    other = np.empty_like(v)
    other[a],other[c] = c,a
    successor = other//3*3+(other%3+1)%3
    check(np.array_equal(v[successor],v),"broken vertex fan")
    _,first,degree = np.unique(v,return_index=True,return_counts=True)
    loc = first.copy()
    for i in range(1,int(degree.max())+1):
        active = degree>=i
        loc[active] = successor[loc[active]]
        check(np.array_equal(loc[active]==first[active],degree[active]==i),"multiple fans at vertex")
    return dict(faces=len(b),vertices=len(ids),edges=len(a),chi=len(ids)-len(a)+len(b))


def separated(a,b,threshold):
    """A positive projection gap on ANY axis proves disjointness. Includes coplanar pairs.

    Arrays contain pairs of triangles, or a segment and triangle. Translate per pair
    before dot products. Axes need not be unit to reject, but distances do.
    """
    base = a[:,:1]
    a,b = a-base,b-base
    e,f = np.roll(a,-1,axis=1)-a,np.roll(b,-1,axis=1)-b
    n,m = np.cross(e[:,0],e[:,1]),np.cross(f[:,0],f[:,1])
    bound = np.zeros(len(a))
    idx = np.arange(len(a))
    def consider(v):
        nonlocal idx
        if not len(idx):
            return
        axis = unit(v)
        pa = dot(a[idx],axis[:,None,:])
        pb = dot(b[idx],axis[:,None,:])
        gap = np.maximum(pa.min(1)-pb.max(1),pb.min(1)-pa.max(1))
        bound[idx] = np.maximum(bound[idx],gap)
        idx = idx[bound[idx]<=threshold]
    consider(n)
    consider(m[idx])
    for i in range(3):
        consider(np.cross(m[idx],f[idx,i]))
    if a.shape[1]==3:
        for i in range(3):
            consider(np.cross(n[idx],e[idx,i]))
    for i in range(1 if a.shape[1]==2 else 3):
        for j in range(3):
            consider(np.cross(e[idx,i],f[idx,j]))
    if a.shape[1]==2:
        consider(np.cross(m[idx],e[idx,0]))
    check(np.isfinite(bound).all() and (bound>EPS).all(),
          "triangle intersection or unresolved separation within 1e-8 mm")
    return bound


def feature_distance(a,b):
    """Minimum distance of already separated triangles: vertex/face and edge/edge."""
    best = np.full(len(a),np.inf)
    for t,p in ((a,b),(b,a)):
        d,e = t[:,1]-t[:,0],t[:,2]-t[:,0]
        n = np.cross(d,e)
        d2 = dot(n,n)
        for k in range(3):
            r = p[:,k]-t[:,0]
            v,w = dot(np.cross(r,e),n),dot(np.cross(d,r),n)
            ok = (v>=0)&(w>=0)&(v+w<=d2)
            best = np.minimum(best,np.where(ok,dot(r,n)**2/d2,np.inf))
            f = t[:,(k+1)%3]-t[:,k]
            z = p-t[:,k:k+1]
            u = np.clip(dot(z,f[:,None])/dot(f,f)[:,None],0,1)
            dist = z-u[:,:,None]*f[:,None]
            best = np.minimum(best,dot(dist,dist).min(1))
    for k in range(3):
        d = a[:,(k+1)%3]-a[:,k]
        for j in range(3):
            e = b[:,(j+1)%3]-b[:,j]
            r = b[:,j]-a[:,k]
            n = np.cross(d,e)
            d2 = dot(n,n)
            v,w = dot(np.cross(r,e),n),dot(np.cross(r,d),n)
            ok = (d2>0)&(v>=0)&(w>=0)&(v<=d2)&(w<=d2)
            best[ok] = np.minimum(best[ok],dot(r[ok],n[ok])**2/d2[ok])
    check(np.isfinite(best).all(),"distance")
    return np.sqrt(best)


def incident(a,b,match):
    """Only the registered edge or vertex may be shared."""
    ma,mb = match.any(2),match.any(1)
    count = ma.sum(1)
    check(np.all(count<=2),"coincident triangles")
    sel = count==2
    if sel.any():
        q = a[sel][ma[sel]].reshape(-1,2,3)
        edge = unit(q[:,1]-q[:,0])
        u = unit(np.cross(edge,a[sel][~ma[sel]]-q[:,0]))
        v = unit(np.cross(edge,b[sel][~mb[sel]]-q[:,0]))
        check(np.all(norm(u-v)>1e-9),"folded adjacent faces")
    sel = count==1
    if sel.any():
        p = a[sel][ma[sel]]
        f = a[sel][~ma[sel]].reshape(-1,2,3)-p[:,None]
        g = b[sel][~mb[sel]].reshape(-1,2,3)-p[:,None]
        # Fast strict separation by a plane through p. If inconclusive, any
        # further common ray must end on at least one of the opposite edges.
        v = unit(unit(f).sum(1)-unit(g).sum(1))
        unsure = (dot(f,v[:,None]).min(1)<=EPS)|(dot(g,v[:,None]).max(1)>=-EPS)
        if unsure.any():
            f,g = f[unsure],g[unsure]
            z = np.zeros_like(f[:,:1])
            separated(f,np.concatenate((z,g),axis=1),EPS)
            separated(g,np.concatenate((z,f),axis=1),EPS)
    return count


def boxes(tri):
    return tri.min(1),tri.max(1)


def box_pairs(lo,hi,active,reach):
    """Report each unordered candidate exactly once, including all stationary neighbours."""
    tree = Index((np.arange(len(lo)),lo,hi),properties=Property(dimension=3))
    check(len(tree)==len(lo),"incomplete spatial index")
    try:
        queries = np.flatnonzero(active)
        for offset in range(0,len(queries),1500):
            ids = queries[offset:offset+1500]
            search = np.column_stack((lo[ids]-reach-EPS,hi[ids]+reach+EPS))
            hits = [list(tree.intersection(q)) for q in search]
            i = np.repeat(ids,[len(z) for z in hits])
            j = np.concatenate(hits).astype(int,copy=False)
            keep = (i<j)|~active[j]
            i,j = i[keep],j[keep]
            for t in range(0,len(i),BATCH):
                yield i[t:t+BATCH],j[t:t+BATCH]
    finally:
        tree.close()


def surface_test(x,b,active=None,reach=.08):
    """For the reference test all pairs. Thereafter one member must have changed."""
    if active is None:
        active = np.ones(len(b),bool)
    ids = np.flatnonzero(active)
    check(len(ids)>0 and active.dtype==bool and active.shape==(len(b),),"active faces")
    tri = x[b]
    area = norm(np.cross(tri[ids,1]-tri[ids,0],tri[ids,2]-tri[ids,0]))/2
    check(np.isfinite(area).all() and min(area)>1e-10,"degenerate surface")
    lo,hi = boxes(tri)
    histogram = np.zeros(3,dtype=np.int64)
    best = np.inf
    minimum_pair = None
    for i,j in box_pairs(lo,hi,active,reach):
        a,c = tri[i],tri[j]
        same = b[i,:,None]==b[j,None,:]
        count = incident(a,c,same)
        histogram += np.bincount(count,minlength=3)
        r = np.flatnonzero(count==0)
        if len(r):
            limit = min(reach,best)+EPS
            lower = separated(a[r],c[r],limit)
            near = r[lower<=limit]
            if len(near):
                dist = feature_distance(a[near],c[near])
                k = dist.argmin()
                if dist[k]<best:
                    best = float(dist[k])
                    minimum_pair = [int(i[near[k]]),int(j[near[k]])]
    check(best>EPS,"zero face separation")
    check(histogram[2]*2>=3*len(ids),"incomplete neighbour search")
    return dict(active=len(ids),pairs=int(histogram.sum()),no_shared_vertex=int(histogram[0]),
                common_vertex=int(histogram[1]),common_edge=int(histogram[2]),
                min_area_mm2=float(area.min()),gap_mm=min(reach,best),bound_only=bool(best>reach),
                pair=minimum_pair if best<=reach else None,intersections=0)


def patch_gap(tri,patch):
    """Exact distance to an arm pad. AABB bounds prune only provably more distant pairs."""
    lo,hi = boxes(tri)
    l,h = boxes(patch)
    best = np.inf
    for i,(p,q) in enumerate(zip(l,h)):
        d = norm(np.maximum(0,np.maximum(lo-q,p-hi)))
        idx = np.flatnonzero(d<best+EPS)
        if not len(idx):
            continue
        if not np.isfinite(best):
            order = np.argsort(d)
            best = np.min(norm(tri[order[:10],0]-patch[i,0]))
            idx = np.flatnonzero(d<=best+EPS)
        a,c = tri[idx],np.broadcast_to(patch[i],(len(idx),3,3))
        separated(a,c,EPS)
        best = min(best,feature_distance(a,c).min())
    check(best>EPS and np.isfinite(best),"changed triangle on arm pad")
    return float(best)
