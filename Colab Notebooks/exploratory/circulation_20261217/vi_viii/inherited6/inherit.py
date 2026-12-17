"""ЭС3.3. Перенос долей на один уровень. Только девять геометрических интегралов."""
import argparse
import gc
import importlib.util
import inspect
from pathlib import Path
from time import perf_counter, process_time

if __package__:
    from .source6 import check, p, source, target, codes, PRIVATE, PARTS, READY
else:
    from source6 import check, p, source, target, codes, PRIVATE, PARTS, READY

from materials6 import g, src, stiffness, kernel, np, loadmat
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
import psutil

BLOCK = 50000
ANCHORS = ("U1_R1", "U1_R2")


def tools2():
    # Сохранённые независимые проверки серии II, без вызова подготовки её сеток.
    path = Path(g.__file__).with_name("parts.py")
    check(p.sha(path) == "ff97720dc407baf418e499e03d2060664b06fe924d0e42e9538ec9228e779e3b",
          "series_II_audit")
    spec = importlib.util.spec_from_file_location("parts_checks_II", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    return audit


def memory():
    peak = psutil.Process().memory_info().peak_wset
    check(peak < 5_000_000_000, "memory_limit")
    return round(peak/1.e6)


def chunks(n):
    for start in range(0, n, BLOCK):
        yield slice(start, min(start+BLOCK, n))


def maximum(values):
    return float(np.max(np.abs(values), initial=0.))


def volumes(x, e):
    out = np.empty(len(e))
    for sl in chunks(len(e)):
        out[sl] = g.volumes(x, e[sl])
    check(np.all(np.isfinite(out)) and out.min() > 0, "oriented_cells")
    return out


def embedding(x0, e0, x, e, parent):
    """Каждый новый узел получает одну строку P, общую для всех смежных родителей."""
    n = len(x0)
    check(x.shape[1:] == x0.shape[1:] == (3,) and np.array_equal(x[:n], x0)
          and np.isfinite(x).all(), "parent_vertices")
    check(parent.shape == (len(e),) and parent.dtype.kind in "iu" and
          0 <= parent.min() <= parent.max() < len(e0) and
          np.all(np.bincount(parent, minlength=len(e0)) > 0), "coverage")
    for cells, count in ((e, len(x)), (e0, n)):
        check(cells.shape[1:] == (4,) and cells.dtype.kind in "iu" and
              0 <= cells.min() <= cells.max() < count, "node_index")
    first = np.full(len(x), len(e0), np.int32)
    for sl in chunks(len(e)):
        np.minimum.at(first, e[sl], parent[sl, None])
    check((first < len(e0)).all(), "orphan_node")
    nodes = np.zeros((len(x), 4), dtype=np.int32)
    values = np.zeros((len(x), 4))
    nodes[:n, 0] = np.arange(n)
    nodes[n:] = e0[first[n:]]
    values[:n, 0] = 1.
    for sl in chunks(len(x)-n):
        idx = slice(sl.start+n, sl.stop+n)
        v = x0[nodes[idx]]
        a = (v[:, 1:]-v[:, :1]).transpose(0, 2, 1)
        w = np.linalg.solve(a, (x[idx]-v[:, 0])[:, :, None])[:, :, 0]
        values[idx, 1:] = w
        values[idx, 0] = 1.-w.sum(1)
    check(values.min() >= -1.e-9 and values.max() <= 1.+1.e-9, "outside_parent")
    values[abs(values) < 1.e-10] = 0.
    values /= values.sum(1)[:, None]
    check(values.min() >= 0, "negative_weight")
    # Ненулевые опорные вершины должны принадлежать каждому указанному родителю.
    for sl in chunks(len(e)):
        coarse = e0[parent[sl]]
        sub = e[sl]
        for j in range(4):
            support = nodes[sub, j]
            active = values[sub, j] != 0
            found = (support == coarse[:, :1])
            for k in (1, 2, 3):
                found |= support == coarse[:, k:k+1]
            check(not (active & ~found).any(), "inconsistent_parent")
    mat = csr_matrix((values.ravel(), nodes.ravel(), np.arange(0, 4*len(x)+1, 4, dtype=np.int32)),
                     shape=(len(x), n))
    mat.eliminate_zeros()
    mat.sort_indices()
    err = maximum(mat @ x0 - x)
    check(err < 1.e-8 and maximum(mat @ np.ones(n)-1) < 1.e-12, "node_reconstruction")
    counts = np.bincount(np.diff(mat.indptr)[n:], minlength=5)
    return mat, dict(node_error_mm=err, new_nodes=len(x)-n, support_counts=counts.tolist())


def read_mesh(info, f0):
    kernel.file_info(info["mesh"], info["mesh_sha"])
    kernel.file_info(info["parts"], info["parts_sha"])
    m = loadmat(info["mesh"], variable_names=["nodes_mm", "elems", "parent", "immediate_parent",
                                              "face_id", "immediate_face", "changed", "frac"])
    root = m["parent"].ravel()-1
    check(root.min() >= 0 and root.max() < len(f0), "root_bounds")
    f = f0[root]
    ids = m.pop("changed").ravel()-1
    check(ids.min() >= 0 and ids.max() < len(f) and np.all(np.diff(ids) > 0), "changed_order")
    f[ids] = m.pop("frac")
    check((f >= 0).all() and (f.sum(1) == 1).all(), "composition")
    return m, f


def heart(level, info, mesh, inherited, fresh):
    proof = {}
    check(np.array_equal(inherited[:, 3], fresh[:, 3]), "global_heart")
    for anchor in ANCHORS:
        folder, record, _ = kernel.resolve(anchor, level, info)
        region = kernel.file_info(folder / "region.mat", record["region_sha"])
        reg = loadmat(region["path"])
        root = reg["parent"].ravel()
        ids = np.flatnonzero(np.isin(mesh["parent"].ravel(), root))
        ids = ids[np.argsort(mesh["parent"].ravel()[ids])]
        order = np.argsort(root)
        check(len(ids) == len(root) and np.array_equal(mesh["parent"].ravel()[ids], root[order])
              and np.array_equal(mesh["elems"][ids], reg["elem"][order])
              and np.array_equal(reg["original"][order], inherited[ids])
              and np.array_equal(inherited[ids], fresh[ids])
              and np.count_nonzero(inherited[ids, 3]) == np.count_nonzero(inherited[:, 3]),
              "region_heart")
        prior = next(iter(record["grids"].values()))
        kernel.file_info(prior["mesh"], prior["mesh_sha"])
        xref = loadmat(prior["mesh"], variable_names=["nodes_mm"])["nodes_mm"]
        used = np.unique(reg["elem"])-1
        check(np.array_equal(xref[used], mesh["nodes_mm"][used]), "heart_nodes")
        steps = {}
        for q in p.POINTS:
            _, reasons = kernel.describe(record["steps"], q)
            check(not reasons, "step6")
            steps[q] = []
            for row in record["steps"]:
                item, = [v for v in row["integrations"] if v["points"] == q]
                kernel.file_info(folder / item["file"], item["sha"])
                steps[q].append(item["sha"])
        proof[anchor] = dict(cells=len(ids), geometry=record["key"], region=record["region_sha"],
                             steps=steps)
    return proof


def inputs(level):
    _, root, _, proof, _ = src.static("U1")
    meta, info = source(level)
    check(info["parent_sha"] == proof["mesh"] and info["source"] == proof["fractions"]
          and p.sha(inspect.getsourcefile(stiffness)) == info["stiffness"], "source6")
    base = src.d.two.base
    jobs = p.pinned(base.WORK / "zones.local.json", base.ZONES)["jobs"]
    job, = [row for row in jobs if row["subject"] == "U1"]
    check(job["mesh_sha"] == proof["mesh"] and
          p.sha(job["zones"]) == job["zones_sha"] == info["zone_sha"], "arm_zones")
    z0 = loadmat(job["zones"], variable_names=["zone"])["zone"].ravel()
    f0 = loadmat(root / "fractions_q4096.mat", variable_names=["fractions"])["fractions"]
    if level == 2:
        _, previous = source(1)
        check(meta["spec"]["previous"] == previous["mesh_sha"] and
              all(previous[k] == info[k] for k in ("parent_sha", "source", "zone_sha")), "previous")
        old, before = read_mesh(previous, f0)
        zprev = z0[old["parent"].ravel()-1]
    else:
        previous = None
        old = loadmat(root / "mesh.mat", variable_names=["nodes_mm", "elems"])
        before, zprev = f0, z0
    mesh, fresh = read_mesh(info, f0)
    parent = mesh["immediate_parent"].ravel()-1
    face = mesh["immediate_face"].ravel()-1
    check(parent.min() >= 0 and parent.max() < len(before) and face.min() >= 0, "index")
    if previous:
        check(np.array_equal(old["parent"].ravel()[parent], mesh["parent"].ravel()) and
              np.array_equal(old["face_id"].ravel()[face], mesh["face_id"].ravel()), "chain")
    else:
        check(np.array_equal(mesh["parent"], mesh["immediate_parent"]) and
              np.array_equal(mesh["face_id"], mesh["immediate_face"]), "L0_lineage")
    del f0
    x0, e0 = old["nodes_mm"], old["elems"]-1
    x, e = mesh["nodes_mm"], mesh["elems"]-1
    zone = zprev[parent]
    check(np.array_equal(zone, z0[mesh["parent"].ravel()-1]), "zone_lineage")
    inherited = before[parent]
    cardiac = heart(level, info, mesh, inherited, fresh)
    del mesh, old
    print("verified source and heart", level, memory(), flush=True)
    split = np.zeros(len(parent), bool)
    for sl in chunks(len(e)):
        split[sl] = (e[sl] != e0[parent[sl]]).any(1)
    differs = (fresh != inherited).any(1)
    check(not (differs & ~split).any(), "unsplit_fractions")
    v0, v = volumes(x0, e0), volumes(x, e)
    rel = g.check_volumes(x0, e0, v, parent)
    P, report = embedding(x0, e0, x, e, parent)
    print("embedding", level, report, memory(), flush=True)
    tools = tools2()
    original = tools.inventory(v0, before, zprev)
    transferred = tools.inventory(v, inherited, zone)
    actual = tools.inventory(v, fresh, zone)
    check(maximum(original-transferred) < 1.e-6 and
          maximum(actual-info["volume_ml"]) < 1.e-6, "volume_ml")
    if previous:
        check(maximum(original-previous["volume_ml"]) < 1.e-6, "previous_volume_ml")
    delta = (fresh[differs]-inherited[differs])
    report.update(nodes=len(x), cells=len(e), prior_nodes=len(x0), prior_cells=len(e0),
                  child_cells=int(split.sum()), split_parents=int(np.unique(parent[split]).size),
                  changed=int(differs.sum()), by_tissue=(delta != 0).sum(0).tolist(),
                  max_change=maximum(delta), max_volume_rel=rel,
                  half_l1_ml=float(v[differs] @ abs(delta).sum(1)/2000),
                  prior_ml=original.tolist(), transferred_ml=transferred.tolist(), fresh_ml=actual.tolist(),
                  volume_error_ml=maximum(original-transferred), heart=cardiac)
    print("changed", report["changed"], report["by_tissue"], report["half_l1_ml"], flush=True)
    return report, info, previous, (x0, e0, before, zprev), (x, e, inherited, zone), fresh, P


def weights(k, f, zone):
    a = f[:, max(k-5, 0)]
    return a * (zone == (k if k < 5 else 0)) if k <= 5 else a


def assemble(x, e, w):
    keep = w != 0
    check(keep.any(), "empty_part")
    return stiffness(x, e[keep], w[keep])


def build(level):
    start, cpu = perf_counter(), process_time()
    root = target(level)
    root.mkdir(exist_ok=True, parents=True)
    check(psutil.virtual_memory().available > 5_000_000_000, "free_memory")
    report, info, prior, coarse, fine, fresh, P = inputs(level)
    x0, e0, before, zprev = coarse
    x, e, inherited, zone = fine
    matrices = {}
    errors = []
    for k in range(1, 10):
        name = f"k{k}"
        w = weights(k, inherited, zone)
        diff = weights(k, fresh, zone) - w
        old = loadmat(info["parts"], variable_names=[name])[name].tocsc()
        # Интегрирование с нуля на неизменной сетке. Разность сверяем независимо
        # с вкладом только тех ячеек, где повторное интегрирование меняет доли.
        new = assemble(x, e, w)
        change = old-new
        if diff.any():
            change = change-assemble(x, e, diff)
        correction = maximum(change.data)
        check(correction < 1.e-10, "fresh_minus_inherited")
        if k == 8:
            check(not (old != new).nnz, "heart_matrix")
        del change, old, w, diff
        if prior:
            reference = loadmat(prior["parts"], variable_names=[name])[name].tocsc()
        else:
            reference = assemble(x0, e0, weights(k, before, zprev))
        reduced = P.T @ (new @ P)
        err = maximum((reduced-reference).data)
        check(err < 1.e-10, "galerkin")
        errors.append(dict(part=k, galerkin=err, correction=correction))
        del reference, reduced
        matrices[name] = new
        print("L", level, name, err, correction, memory(), flush=True)
    path = root / "parts.mat"
    tmp = root / "parts.pending.mat"
    g.matfile(tmp, matrices)
    del matrices, new, fine, fresh, P, coarse, e0, e, inherited, zone, zprev, before
    gc.collect()
    report["operator"] = tools2().audit(tmp, x, np.array(report["transferred_ml"]))
    report["errors"] = errors
    g.publish(tmp, path)
    stamp = dict(level=level, codes=codes(), mesh_sha=info["mesh_sha"], parts_sha=p.sha(path),
                 original_sha=info["parts_sha"], reference=PARTS[level], grid=READY[level],
                 parent=PARTS[1] if level == 2 else info["parent_sha"], status=p.STATUS,
                 variant="immediate_parent", regions=report["heart"], report=report)
    g.queue.write(root / "receipt.json", p.encode(dict(payload=stamp, sha=p.digest(stamp))))
    print("ready", level, stamp["parts_sha"], round(perf_counter()-start, 2), "s",
          round(process_time()-cpu, 2), "CPU s", memory(), "MB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", nargs="+", type=int, choices=[1, 2])
    with g.queue.lock(PRIVATE), threadpool_limits(limits=1):
        for level in parser.parse_args().level:
            build(level)
            gc.collect()
