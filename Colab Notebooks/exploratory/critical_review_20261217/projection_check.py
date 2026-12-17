"""Independent check of V in observation space for one, two or three leads.

For a fixed change h, y - a*h must lie in the image of the nuisance box
plus a cube of radius tau. This zonotope is full dimensional for tau > 0.
Every facet normal is orthogonal to d-1 independent generating directions.
Consequently 1, all perpendiculars or all pairwise cross products suffice
for d = 1, 2 or 3. No solver or estimates from series V enter this calculation.
"""
from functools import lru_cache

from source import STAGES, check, verify, np, pd


@lru_cache(maxsize=1)
def stages():
    frame = pd.read_csv(verify(STAGES,"b38a58788f2b09db139a3393251c168841e53ca103c8af5039286993ffeb1e31"))
    result = {r.stage:r.columns.split() for r in frame.itertuples()}
    result.update({"only_"+k:["V",k] for k in "A J S L F x y z rx ry rz D".split()})
    check(len(result)==26 and all(v[0]=="V" for v in result.values()),"column names")
    return result


def normals(g):
    d = len(g)
    directions = np.column_stack((g,np.eye(d))).T
    if d == 1:
        return np.ones((1,1))
    if d == 2:
        n = directions[:,::-1]*[1.,-1.]
    elif d == 3:
        i,j = np.triu_indices(len(directions),1)
        n = np.cross(directions[i],directions[j])
    else:
        raise ValueError("one to three leads")
    # Keep near-parallel pairs. Redundant valid inequalities do not change the result.
    size = abs(n).sum(axis=1)
    return n[size>0]/size[size>0,None]


class Facets:
    def __init__(self, mat, box):
        x = np.asarray(mat,dtype=float)
        limits = np.asarray(box,dtype=float)
        check(x.ndim==2 and limits.shape==(x.shape[1],2) and len(limits)>0,"dimensions")
        check(np.isfinite(x).all() and np.isfinite(limits).all() and
              (limits[:,0] <= limits[:,1]).all(),"bounds")
        self.lower,self.upper = limits[0]
        self.shift = x[:,1:] @ limits[1:].mean(axis=1)
        scaled = x * ((limits[:,1]-limits[:,0])/2)
        g = scaled[:,1:]
        self.n = normals(g)
        self.a = self.n @ x[:,0]
        self.support = abs(self.n @ g).sum(axis=1)
        self.rank = int(np.linalg.matrix_rank(scaled))
        self.nuisance = int(np.linalg.matrix_rank(g)) if g.size else 0

    def project(self,obs,tau):
        check(tau>0 and np.isfinite(tau),"positive tolerance")
        y = np.asarray(obs,dtype=float)
        check(y.shape==self.shift.shape and np.isfinite(y).all(),"observation")
        b = self.n @ (y-self.shift)
        r = self.support+tau
        zero = self.a==0
        if (abs(b[zero])>r[zero]+1.e-10).any():
            return None
        a = self.a[~zero]
        c = b[~zero]*np.sign(a)
        lo = max(self.lower,np.max((c-r[~zero])/abs(a),initial=-np.inf))
        hi = min(self.upper,np.min((c+r[~zero])/abs(a),initial=np.inf))
        if lo>hi+1.e-9:
            return None
        return float(lo),float(hi)

    def need(self,obs,h):
        if not self.lower<=h<=self.upper:
            return float("inf")
        b = self.n @ (np.asarray(obs)-self.shift)
        return float(max(0.,max(abs(b-self.a*h)-self.support)))


def build(doc,setup,keep,stage):
    channels = doc["setups"][setup]["channels"]
    groups = [g.split("+") for g in stages()[stage]]
    coeff = [[sum(channels[k]["J"][col] for col in g) for g in groups] for k in keep]
    box = [[max(doc["box"][col][0] for col in g),
            min(doc["box"][col][1] for col in g)] for g in groups]
    return Facets(coeff,box)


def check_group(df,doc,truth,uniform=None):
    """Compare statuses and both endpoints, including empty sets and the no-lead control."""
    cache, signals, diagnostics = {}, {}, []
    max_error=0.
    check(not df.duplicated(["setup","rr","start","stop","keep","stage"]).any(),"duplicates")
    for setup,value in doc["setups"].items():
        for lead,channel in value["channels"].items():
            for obs in channel["observations"]:
                ix=(obs["rr"],obs["start"],obs["stop"])
                signals[setup,lead,ix]=obs["y"]
    for row in df.itertuples(index=False):
        tick=(row.rr,row.start,row.stop)
        keep=tuple(row.keep.split("+")) if row.keep!="prior" else ()
        h=truth[tick]
        if keep:
            key=row.setup,row.keep,row.stage
            data=doc["setups"][row.setup]["channels"]
            if key not in cache:
                cache[key]=build(doc,row.setup,keep,row.stage)
            f=cache[key]
            y=[signals[row.setup,c,tick] for c in keep]
            tau=uniform if uniform is not None else data[keep[0]]["tau"]
            check(uniform is not None or all(data[c]["tau"]==tau for c in keep),"unequal tolerances")
            pred=f.project(y,tau)
            need=f.need(y,h)
            check((need<=tau+1.e-9)==(pred is not None and pred[0]-1.e-7<=h<=pred[1]+1.e-7),
                  "fixed-H residual")
            if row.keep==row.setup[3:].replace("_","+"):
                diagnostics.append(dict(setup=row.setup,rr=row.rr,start=row.start,stop=row.stop,
                                        stage=row.stage,rank=f.rank,other=f.nuisance,
                                        need_H=need,need_zero=f.need(y,0.),tolerance=tau))
        else:
            pred=tuple(doc["box"]["V"])
        if row.status=="numerical":
            continue
        check((pred is None and row.status=="empty") or (pred is not None and row.status=="ok"),
              ("infeasibility",row.setup,tick,row.stage,row.keep,pred))
        if pred is not None:
            err=max(abs(row.low_H-pred[0]),abs(row.high_H-pred[1]))
            check(err<1.e-6,("endpoints",row.setup,tick,row.stage,row.keep,err))
            max_error=max(max_error,err)
            check((pred[0]-1.e-7<=h<=pred[1]+1.e-7)==(row.hit_H==True),"hit")
    return diagnostics,dict(tests=len(df),accepted=int((df.status=="ok").sum()),
                            refused=int((df.status=="empty").sum()),
                            numerical=int((df.status=="numerical").sum()),max_delta_ml=max_error)
