"""Geometry in observation space. No estimates of tissue changes."""
from itertools import combinations
import math
from inputs import np, require, COLUMNS

S, F, L, H = 1, 2, 3, 4
TOL = 1e-11
AXES = tuple(combinations(range(1,5),2))


def axes(x, relative=False):
    """mOhm or ppm per 0.001 in ln(rho), positive derivative convention."""
    return x[:,1:5] * (1000/x[:,0,None] if relative else 1.)


def unit(x):
    norm = np.linalg.norm(x)
    require(norm>0, "zero direction")
    return x/norm


def angle(a,b):
    # Less cancellation than acos near parallel directions.
    x,y = unit(a),unit(b)
    return math.degrees(2*math.atan2(np.linalg.norm(x-y),np.linalg.norm(x+y)))


def angle_row(x):
    return {COLUMNS[i]+COLUMNS[j]+"_deg":angle(x[:,i-1], x[:,j-1]) for i,j in AXES}


def residual(h,n):
    """Norm of the heart column outside the free nuisance subspace."""
    u,s,_ = np.linalg.svd(n,full_matrices=True)
    rank = np.count_nonzero(s > s[0]*TOL) if s.size else 0
    return np.linalg.norm(u[:,rank:].T @ h)


def screen(x):
    """L1 fresh, L2 inherited, L2 fresh. Screen both steps and their sum."""
    if len(x)==1:
        return None
    a,b,c = x
    zchecks = [np.abs(t[:,0]-u[:,0])<=.02+.005*np.abs(t[:,0]) for u,t in ((a,b),(b,c),(a,c))]
    span = np.ptp(x[:,:,1:5],axis=0)
    stable = np.min(x[:,:,1:5],axis=0)>0
    stable |= np.max(x[:,:,1:5],axis=0)<0
    return (bool(np.all(zchecks)), bool(np.all(stable & (span<abs(c[:,1:5])))))


def normal_matrix(x):
    """Check signs, angles, rank and absolute scale independently."""
    s,f,l,h = x.T
    result = angle_row(x)
    for code,n in (("SF",x[:,:2]),("SL",x[:,[0,2]]),("linkedL",np.c_[s+f,l]),
                   ("SFL",x[:,:3])):
        spectrum = np.linalg.svd(n,compute_uv=False)
        if n.shape[1]<=n.shape[0]:
            result[code+"_smin"] = spectrum[-1]
            result[code+"_condition"] = spectrum[0]/spectrum[-1] if spectrum[-1]>spectrum[0]*TOL else ""
        else:
            result[code+"_smin"] = result[code+"_condition"] = ""
        result["outside_"+code] = residual(h,n)
    result["rank_SFL"] = np.linalg.matrix_rank(x[:,:3],rtol=TOL)
    if len(h)==2:
        for i,j in AXES:
            key = COLUMNS[i]+COLUMNS[j]+"_orientation"
            result[key] = int(np.sign(np.linalg.det(x[:,[i-1,j-1]])))
    else:
        for i,j in AXES:
            result[COLUMNS[i]+COLUMNS[j]+"_orientation"] = ""
    return result


def distance(matrix, euclidean=False):
    """Maximise w.H with w.N <= 0. Only directional tests on existing columns.

    For channelwise error use the vertices of each orthant on the L1 sphere.
    For Euclidean error project H on each possible face of the polar cone.
    """
    n,h = matrix[:,:-1],matrix[:,-1]
    d = len(h)
    require(1<=d<=3 and np.isfinite(matrix).all(), "dimension")
    n = np.asarray([unit(a) for a in n.T if np.linalg.norm(a)>0]).reshape(-1,d)
    best = 0.
    if euclidean:
        for rank in range(d):
            for face in combinations(n,rank):
                if not face:
                    z = h
                else:
                    _,s,vt = np.linalg.svd(face,full_matrices=True)
                    if s[-1]<TOL:
                        continue
                    w = vt[rank:]
                    z = w.T @ (w@h)
                if np.linalg.norm(z)<=TOL:
                    continue
                z=unit(z)
                if (n@z<=TOL).all():
                    best=max(best,z@h)
    else:
        normals = np.vstack((n,np.eye(d)))
        for face in combinations(normals,d-1):
            if d==1:
                z = np.ones(1)
            elif d==2:
                z = np.array([face[0][1],-face[0][0]])
            else:
                z = np.cross(*face)
            if np.linalg.norm(z)<=TOL:
                continue
            z = z/np.sum(abs(z))
            for w in (z,-z):
                if (n@w<=TOL).all():
                    best=max(best,w@h)
    return float(best)


def witness(matrices):
    """One fixed separating linear functional for a family of positive two-channel matrices."""
    x = np.asarray(matrices)
    require(x.ndim==3 and x.shape[1]==2 and x.shape[2]>=2 and np.min(x)>0, "positive pair")
    candidates = []
    for pos in (0,1):
        a,b = x[:,pos],x[:,1-pos]
        k = np.max(a[:,:-1]/b[:,:-1])
        q = np.min(a[:,-1]/b[:,-1])
        # Exact worst case over unknown per-channel multiplicative errors in both hypotheses.
        margin = np.min((a[:,-1]-k*b[:,-1])/(1+k))
        critical = (math.sqrt(q/k)-1)/(math.sqrt(q/k)+1)
        candidates.append((margin,pos,k,q,critical))
    m,pos,k,q,e = max(candidates)
    return dict(pos=pos,k=k,heart_ratio_min=q,margin=max(m,0.),
                error_limit=max(m,0.)/2,gain_limit_pct=100*max(e,0.))


def diagnostics(g):
    output = []
    tested = screen(g.data)
    for relative in (False,True):
        states = np.array([axes(q,relative) for q in g.data])
        x = states[-1]
        local = normal_matrix(x)
        row = dict(g.key, unit="ppm" if relative else "mOhm",
                   Z_screen="" if tested is None else int(tested[0]),
                   J_screen="" if tested is None else int(tested[1]), **local)
        row["cone_L2"] = distance(x,True)
        row["cone_max"] = distance(x)
        row["two_sided_limit"] = row["cone_max"]/2
        # The smallest singular value must exceed each observed perturbation for the rank check.
        family = slice(0,len(g.names))
        row["rank_margin"] = ""
        row["max_angle_change_deg"] = ""
        if len(states)>1:
            steps = [states[i]-states[j] for i,j in combinations(range(len(states)),2)]
            delta = max(np.linalg.norm(d[:,family],ord=2) for d in steps)
            row["rank_margin"] = local["SF_smin"]-delta
            angles = np.array([list(angle_row(y).values()) for y in states])
            row["max_angle_change_deg"] = max(np.ptp(angles,axis=0))
        output.append(row)
    return output


def families(groups):
    by_key = {}
    for g in groups:
        if len(g.names)!=2:
            continue
        for key in (g.base,"both_"+"_".join(g.names)):
            by_key.setdefault(key,[]).append(g)
    results = []
    for key,items in sorted(by_key.items()):
        if key.startswith("both_") and len({g.subject for g in items})!=2:
            continue
        for relative in (False,True):
            x = np.array([axes(m,relative) for g in items for m in g.data])
            fit = witness(x)
            first = items[0].names[fit.pop("pos")]
            angles = np.array([list(angle_row(y).values()) for y in x])
            labels = list(angle_row(x[0]))
            vals = {name+"_"+mode: fn(angles[:,i]) for i,name in enumerate(labels)
                    for mode,fn in (("min",min),("max",max))}
            results.append(dict(series=items[0].source,setup=key,unit="ppm" if relative else "mOhm",
                                states=len(x),positive_channel=first if fit["margin"] else "",
                                **fit,**vals))
    return results


def stability(groups):
    """Report exactly which matrices survive the empirical norm perturbation check."""
    keys = sorted({q.base for q in groups if len(q.names)==2})
    out = []
    for key in keys:
        cases = [g for g in groups if g.base==key]
        for relative in (False,True):
            x = np.array([[axes(q,relative) for q in g.data] for g in cases])
            require(x.shape[1:]==(3,2,4), "mesh grids")
            for code,cols in (("SF",(0,1)),("SL",(0,2)),("FL",(1,2)),("SH",(0,3)),
                              ("FH",(1,3)),("LH",(2,3)),("linkedL",None)):
                z = x[:,:,:,cols] if cols else np.stack((x[:,:,:,0]+x[:,:,:,1],x[:,:,:,2]),axis=-1)
                drift = np.max([np.linalg.norm(z[:,i]-z[:,j],ord=2,axis=(1,2))
                                for i,j in combinations(range(3),2)], axis=0)
                spectrum = np.linalg.svd(z[:,-1],compute_uv=False)
                smin = spectrum[:,1]
                det = np.linalg.det(z)
                out.append(dict(series=cases[0].source,setup=key,unit="ppm" if relative else "mOhm",
                                columns=code,cases=len(cases),pass_count=int((smin>drift).sum()),
                                orientation_changes=int((np.min(det,axis=1)*np.max(det,axis=1)<=0).sum()),
                                min_sigma=min(smin),max_drift=max(drift),
                                max_drift_over_sigma=max(drift/smin),
                                max_condition=max(spectrum[:,0]/smin)))
    return out


def detailed(groups):
    """Separate the distal arms and junction without changing any tissue coefficient."""
    rows = []
    for size in ("R100","R200"):
        for owner in ("U1","U2","both"):
            cases = [g for g in groups if g.names==("T4",size) and owner in ("both",g.subject)]
            for relative in (False,True):
                for split in ("uniform","regional","local"):
                    all_x, exact = [], []
                    for g in cases:
                        for m, parts in zip(g.data,g.details,strict=True):
                            if split=="uniform":
                                soft = [m[:,1]]
                            elif split=="regional":
                                soft = [parts[:,:3].sum(axis=1),parts[:,3],parts[:,4]]
                            else:
                                soft = list(parts[:,:5].T)
                            f = (1000/m[:,0]) if relative else np.ones(2)
                            all_x.append(np.column_stack([*soft,m[:,2],m[:,3],m[:,4]])*f[:,None])
                            exact.append(-parts[:,-1]*f)
                    x = np.stack(all_x)
                    fit = witness(x)
                    require(fit.pop("pos")==0,"unexpected orientation")
                    k = fit["k"]
                    exact = np.array(exact)
                    label = {"uniform":["S"], "regional":["arms","junction","rest"],
                             "local":["near_I","near_V","distal","junction","rest"]}[split]+["F","L"]
                    idx = np.unravel_index(np.argmax(x[:,0,:-1]/x[:,1,:-1]),x[:,0,:-1].shape)
                    rows.append(dict(owner=owner,rear=size,partition=split,unit="ppm" if relative else "mOhm",
                                     states=len(x),limiting_direction=label[idx[1]],**fit,
                                     finite_margin=min((exact[:,0]-k*exact[:,1])/(1+k)),
                                     max_step_mismatch=np.max(abs(exact-x[:,:,-1]))))
    return rows


def pad_controls(first):
    """Actual L0 subgroups vs hiding the same physical channel or replacing the pads."""
    index = {(g.subject,g.names):g for g in first}
    rows = []
    for g in first:
        for i,k in enumerate(g.names):
            subset = g.names[:i]+g.names[i+1:]
            if not subset:
                continue
            small = index[g.subject,subset]
            delta = np.delete(g.last,i,axis=0)-small.last
            rows.append(dict(g.key,hidden=k,physical_remaining="+".join(subset),
                             max_Z_ohm=max(abs(delta[:,0])),
                             max_JH_ohm=max(abs(delta[:,H])),
                             max_JH_pct=100*max(abs(delta[:,H]/small.last[:,H])),
                             max_Jtissue_ohm=abs(delta[:,1:]).max()))
    return rows
