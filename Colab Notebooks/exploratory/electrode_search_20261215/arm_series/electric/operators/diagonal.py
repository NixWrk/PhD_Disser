"""Check saved corrections using opposite face areas, independently of stiffness()."""
import basis as b
from basis import np, require, REGIONS


def nodal_energy(x, cells):
    # For barycentric basis N_j, the diagonal is |face_j|^2/(9*volume).
    # All lengths below are millimetres. Convert the result to metres.
    result = np.empty(cells.shape)
    for start in range(0, len(cells), 30000):
        ix = slice(start, start+30000)
        t = x[cells[ix]]
        v = np.linalg.det(t[:,1:]-t[:,:1])/6
        require(np.all(v > 0), "orientation")
        for j in range(4):
            a,c,d = [k for k in range(4) if k != j]
            cross = np.cross(t[:,c]-t[:,a], t[:,d]-t[:,a])
            result[ix,j] = np.einsum("ni,ni->n", cross, cross) / (36000*v)
    return result


def compare(x, cells, zones, old, new, material, bone, fat, corrections):
    """Test every nodal diagonal, including zero and unchanged components."""
    require(material in b.MATERIALS and len(corrections) == 11, "diagonal input")
    active = np.isin(zones, (1,2,3))
    require(not np.any((bone > 0) & (fat > 0)) and not np.any((bone+fat)[~active]), "mask support")
    rod = bone if material in ("core", "both") else np.zeros(len(cells))
    layer = fat if material in ("layer10", "both") else np.zeros(len(cells))
    if material == "mixed10":
        layer[active] = .10
    remainder = new*(1.-rod-layer)[:,None] - old
    worst = 0.
    for i, d in enumerate(corrections):
        require(d.shape == (len(x),len(x)), "diagonal size")
        if i < 5:
            use = zones == REGIONS[i]
            w = remainder[use]
        elif i < 9:
            require(d.nnz == 0, "change in original non-soft part")
            continue
        else:
            amount = rod if i == 9 else layer
            use = amount > 0
            w = new[use]*amount[use,None]
        expected = np.bincount(cells[use].ravel(), weights=w.ravel(), minlength=len(x))
        err = float(np.max(np.abs(d.diagonal()-expected)))
        require(err < b.LIMIT, "wrong local diagonal at part " + str(i+1))
        worst = max(worst, err)
    return worst


def gram_blocks(x, e):
    """Independent element formula for selected full entry-by-entry checks only."""
    a = np.empty((len(e),4,4))
    for start in range(0,len(e),25000):
        ix = slice(start,start+25000)
        p = x[e[ix]]
        edge = (p[:,1:]-p[:,:1])*.001
        inv = np.linalg.inv(edge)
        g = np.concatenate((-inv.sum(2,keepdims=True), inv), axis=2)
        a[ix] = (g.transpose(0,2,1) @ g) * (np.linalg.det(edge)/6)[:,None,None]
    return a


def full_error(x, e, zones, old, new, material, bone, fat, corrections):
    """Compare every coefficient at the old mixed control and the combined junction edit."""
    from scipy.sparse import coo_matrix
    from recipes import weights
    require(material in ("mixed10", "both"), "complete check selection")
    z = np.zeros(len(e))
    initial = weights(zones, z, z)
    if material == "mixed10":
        bone, fat = z, np.isin(zones, (1,2,3))*.1
    final = weights(zones, bone, fat)
    worst = 0.
    for i,d in enumerate(corrections):
        hit = (initial[:,i] != 0) | (final[:,i] != 0)
        if not hit.any():
            require(not d.nnz, "outside sparse pattern")
            continue
        block = new[hit]*final[hit,i,None,None] - old[hit]*initial[hit,i,None,None]
        rows = np.repeat(e[hit],4,axis=1)
        cols = np.tile(e[hit],(1,4))
        ref = coo_matrix((block.ravel(),(rows.ravel(),cols.ravel())),
                         shape=(len(x),len(x))).tocsc()
        err = float(np.max(np.abs((ref - d).data), initial=0))
        require(err < b.LIMIT, "entry mismatch part " + str(i+1))
        worst = max(worst, err)
    return worst
