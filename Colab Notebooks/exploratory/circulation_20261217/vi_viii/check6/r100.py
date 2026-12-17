"""ЭС3. Только чтение готовых матриц, геометрии и ответов У1. Новых решений поля нет."""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

import json
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.io import loadmat
from scipy.linalg import eigvalsh
from scipy.spatial import cKDTree
from scipy.stats import qmc
from audit_inputs import POLES, load_entry
from evidence import (EXP, HERE, PILOTS, RHO, RUNS, STATUS, VI, Evidence, csv_out, digest,
                      historical, read, require, sha)
from postcheck import complete, inspect, scope_check

ZONES = "4a60ae132ee5bdf3fdd1abfbb0be5b0df72c44313ea1ae2a17461580e46cecee"
EPS = 1e-10
K = PILOTS[0]
ES = EXP / "electrode_search_20261215"


def contact_mass(left, right, eps=EPS):
    """Относительная оценка квадратичных форм для одной площадки, включая края диска."""
    for m in (left, right):
        require(m.shape == left.shape and np.max(abs(m - m.T)) < 1e-12
                and np.isfinite(m).all(), "симметрия площадки")
    a = (left + left.T) * .5
    delta = right - left
    delta = (delta + delta.T) * .5
    require(0 < eps < 1 and np.linalg.eigvalsh(a)[0] > 0, "определённость площадки")
    error = float(np.max(abs(eigvalsh(delta, a))))
    require(error < eps and all(np.linalg.eigvalsh(eps*a + s*delta)[0] > 0 for s in (-1, 1)),
            "различная контактная масса")
    return error


def contacts(old, new, x, y):
    p, q = load_entry(old["support"]), load_entry(new["pads"])
    require(load_entry(old["pads"])["zc"].item() == q["zc"].item() == .01
            and np.array_equal(q["terminal"].ravel(), np.arange(1, 9)), "параметр и выводы")
    blocks = []
    left, right = [], []
    for i in range(8):
        lead, pole = ("T4" if i < 4 else "R100"), POLES[i % 4]
        code = f"{lead}_{i%4+1}"
        a = p["nodes" + code].ravel() - 1
        b = q["nodes" + str(i+1)].ravel() - 1
        require(np.array_equal(x[a], y[b]), "порядок узлов на площадке")
        left.append(a)
        right.append(b)
        m, n = p["mass" + code], q["mass" + str(i+1)]
        blocks.append(dict(lead=lead, pole=pole, nodes=len(a), changed_ids=int(np.sum(a != b)),
                           mass_error_s=float(np.max(abs(n-m))), relative=contact_mass(m, n)))
    return blocks, left, right


def columns(parts, x, ids):
    """Только уже записанные столбцы девяти интегралов. Строки упорядочены по координатам."""
    for j in range(1, 10):
        key = f"k{j}"
        m = loadmat(parts["path"], variable_names=[key], spmatrix=False)[key]
        require(m.shape == (len(x), len(x)), "размер матрицы")
        a = m[:, ids].tocoo()
        xyz = x[a.row]
        order = np.lexsort(np.vstack((xyz.T, a.col)))
        yield xyz[order], a.col[order], a.data[order]


def compare_columns(a, b):
    out = []
    for j, (u, w) in enumerate(zip(a, b, strict=True), 1):
        require(np.array_equal(u[0], w[0]) and np.array_equal(u[1], w[1]), "соседи площадок")
        delta = float(np.max(abs(u[2]-w[2]), initial=0))
        require(delta < 1e-12, "интегралы в узлах площадок")
        out.append(dict(region=j, entries=len(u[2]), max_diff_m=delta))
    return out


def volume(x):
    a, b, c, d = x.transpose(1, 0, 2)
    v = np.einsum("ij,ij->i", b-a, np.cross(c-a, d-a)) / 6000.
    require(np.all(v > 0), "ориентация")
    return v


def nesting(x, y, points):
    """Вложенность разных L2 невозможна, если вторая не сохраняет хотя бы одну вершину первой."""
    distance = cKDTree(y).query(x, workers=1)[0]
    missing = distance > 1e-8
    r = np.min([np.linalg.norm(x[missing]-p, axis=1) for p in points], axis=0)
    return dict(missing=int(missing.sum()), within_15mm=int(np.sum(r <= 15)),
                min_mm=float(np.min(distance[missing])) if missing.any() else None,
                max_mm=float(np.max(distance[missing])) if missing.any() else None)


def neighbourhood(job, points):
    """В обеих сериях берём все дочерние элементы одной и той же выборки L0."""
    root = loadmat(job["mesh"], variable_names=["nodes_mm", "elems"])
    x, e = root["nodes_mm"], root["elems"] - 1
    d2 = []
    for i in range(0, len(e), 50000):
        centers = x[e[i:i+50000]].mean(axis=1)
        d2.append(np.min([np.einsum("ij,ij->i", centers-t, centers-t) for t in points], axis=0))
    dist = np.sqrt(np.concatenate(d2))
    pick = np.flatnonzero(dist <= 15)
    f = loadmat(job["frac"], variable_names=["fractions"])["fractions"][pick]
    return x, pick, dist[pick], f, volume(x[e[pick]])


def children(files, x, ids, root):
    x0, pick, _, initial, v0 = root
    require(np.array_equal(x[:len(x0)], x0), "сдвиг L0")
    path = files["mesh"]["path"]
    parents = loadmat(path, variable_names=["parent"])["parent"].ravel() - 1
    require(np.all(parents[1:] >= parents[:-1]), "порядок родителей")
    start = np.searchsorted(parents, pick)
    stop = np.searchsorted(parents, pick, side="right")
    require(np.all(start < stop), "покрытие родителей")
    idx = np.repeat(np.arange(len(pick)), stop-start)
    pos = start[idx] + np.arange(len(idx)) - (np.cumsum(stop-start)-(stop-start))[idx]
    require(np.array_equal(parents[pos], pick[idx]), "происхождение ячеек")
    e = loadmat(path, variable_names=["elems"])["elems"][pos] - 1
    v = volume(x[e])
    require(np.max(abs(np.bincount(idx, v)-v0)) < 1e-10, "сохранение объёма L0")
    changes = loadmat(path, variable_names=["changed"])["changed"].ravel() - 1
    require(np.all(np.diff(changes) > 0), "индексы пересчёта долей")
    where = np.searchsorted(changes, pos)
    keep = (where < len(changes)) & (changes[np.minimum(where, len(changes)-1)] == pos)
    f = initial[idx]
    f[keep] = loadmat(path, variable_names=["frac"])["frac"][where[keep]]
    require(np.min(f) >= 0 and np.all(f.sum(1) == 1) and np.all(f*4096 == np.rint(f*4096)),
            "доли тканей L2")
    sums = np.column_stack([np.bincount(idx, v*f[:, j]) for j in range(5)])
    direct = np.any(np.isin(e, ids), axis=1)
    used, ix = np.unique(e.ravel(), return_inverse=True)
    return dict(coords=x[used], elem=ix.reshape(-1, 4), parents=idx, frac=f, direct=direct, sums=sums)


def key_rows(e):
    data = np.ascontiguousarray(np.sort(e, axis=1))
    return data.view(np.dtype((np.void, data.dtype.itemsize * 4))).ravel()


def canonical_order(tets):
    indices = np.lexsort((tets[:, :, 2], tets[:, :, 1], tets[:, :, 0]), axis=1)
    return np.take_along_axis(tets, indices[:, :, None], axis=1)


def resample(first, second, masks):
    """Геометрическая проверка порядка вершин на сохранённых бинарных масках."""
    cuts = np.sort(qmc.Sobol(3, scramble=True, seed=20261008).random_base2(12), axis=1)
    w = np.diff(np.column_stack([np.zeros(len(cuts)), cuts, np.ones(len(cuts))]), axis=1)
    base = masks["fat"]
    transform = np.linalg.inv(base.affine) @ np.diag([-1., -1., 1., 1.])
    require(all(np.array_equal(v.affine, base.affine) and v.shape == base.shape for v in masks.values()),
            "сетка масок")
    xyz = np.vstack([first, second])
    vox = nib.affines.apply_affine(transform, xyz)
    ijk = np.floor(w @ vox + .5).astype(np.int32)
    valid = np.all((ijk >= 0) & (ijk < base.shape), axis=2)
    used = ijk[valid]
    lo, hi = used.min(0), used.max(0) + 1
    bounds = tuple(slice(a, b) for a, b in zip(lo, hi))
    labels = np.zeros(hi-lo, dtype=np.uint8)
    for tissue, k in (("fat", 4), ("heart", 3), ("bone", 2), ("lung", 1)):
        labels[np.asarray(masks[tissue].dataobj[bounds]) == 1] = k
    values = np.zeros(valid.shape, np.uint8)
    values[valid] = labels[tuple((used-lo).T)]
    return np.stack([(values == j).mean(1) for j in range(5)], axis=1)


def compare_cells(a, b, distances, masks):
    """Совпадение по физическим координатам всех вершин, без округления и привязки к ID."""
    n = len(a["coords"])
    _, ix = np.unique(np.vstack([a["coords"], b["coords"]]), axis=0, return_inverse=True)
    left, right = [mapping[obj["elem"]] for obj, mapping in ((a, ix[:n]), (b, ix[n:]))]
    require(len(np.unique(key_rows(left))) == len(left) and len(np.unique(key_rows(right))) == len(right),
            "повтор ячейки")
    _, i, j = np.intersect1d(key_rows(left), key_rows(right), return_indices=True)
    require(np.array_equal(a["parents"][i], b["parents"][j]), "родитель общей ячейки")
    require(np.array_equal(a["direct"][i], b["direct"][j]) and
            np.sum(a["direct"][i]) == np.sum(a["direct"]) == np.sum(b["direct"]),
            "окрестность контакта")
    reordered = np.any(left[i] != right[j], axis=1)
    ir, jr = i[reordered], j[reordered]
    ta, tb = a["coords"][a["elem"][ir]], b["coords"][b["elem"][jr]]
    require(np.array_equal(canonical_order(ta), canonical_order(tb)), "набор вершин")
    require(np.array_equal(resample(ta, tb, masks), np.vstack([a["frac"][ir], b["frac"][jr]])),
            "воспроизведение долей")
    # Одинаковый геометрический порядок, только для контроля квадратуры. Исходные элементы не изменяем.
    ca, cb = np.split(resample(canonical_order(ta), canonical_order(tb), masks), 2)
    require(np.array_equal(ca, cb), "доли при одном порядке")
    rows = []
    for lo, hi in ((0, 5), (5, 10), (10, 15)):
        region = (distances <= hi) & ((distances > lo) | (lo == 0))
        both = region[a["parents"][i]]
        u, v = i[both], j[both]
        delta = b["sums"][region] - a["sums"][region]
        diff = np.any(a["frac"][u] != b["frac"][v], axis=1)
        touch = a["direct"][u]
        order = np.any(left[u] != right[v], axis=1)
        delta_f = abs(b["frac"][v] - a["frac"][u])
        sigma = 1 / np.array(RHO[4:])
        gap = (b["frac"][v]-a["frac"][u]) @ sigma
        rows.append(dict(from_mm=lo, to_mm=hi, parents=int(region.sum()),
                         cells_V=int(region[a["parents"]].sum()), cells_VI=int(region[b["parents"]].sum()),
                         shared=len(u), order_changed=int(order.sum()),
                         same_order_fractions_changed=int((~order & diff).sum()),
                         ordered_replay_matches=int(order.sum()),
                         max_count_gap=int(np.max(delta_f, initial=0)*4096),
                         max_sigma_ratio=float(np.max(abs(gap)/(a["frac"][u]@sigma), initial=0)),
                         fractions_changed=int(diff.sum()), touch=int(touch.sum()),
                         touch_changed=int((touch & diff).sum()),
                         parents_changed_1e10_ml=int((np.max(abs(delta), axis=1) > 1e-10).sum()),
                         sum_abs_by_parent_half_ml=float(abs(delta).sum()/2),
                         max_abs_by_parent_ml=float(np.max(abs(delta), initial=0)),
                         delta_soft_ml=float(delta[:, 0].sum()), delta_lung_ml=float(delta[:, 1].sum()),
                         delta_bone_ml=float(delta[:, 2].sum()), delta_heart_ml=float(delta[:, 3].sum()),
                         delta_fat_ml=float(delta[:, 4].sum())))
    return rows


def transfer(old, direct):
    diff = []
    for h, row in zip((0, -12, -6, 6, 12), [old] + [
            next(x for x in old["rows"] if x["name"] == f"V_{i}") for i in (2, 3, 4, 5)], strict=True):
        a = np.array(row["T"])
        b = np.array(next(x for x in direct["rows"] if x["step_ml"] == h)["T"])
        delta = b-a
        eig = np.linalg.eigvalsh((delta+delta.T)/2)
        bound = EPS/(1-EPS) * np.sqrt(a[2, 2]*a[3, 3])
        diff.append(dict(step_ml=h, d_ii_ohm=float(delta[2, 2]), d_vv_ohm=float(delta[3, 3]),
                         d_vi_ohm=float(delta[3, 2]), eig_min_ohm=float(eig[0]), eig_max_ohm=float(eig[-1]),
                         contact_only_limit_ohm=float(bound)))
    return diff


def main():
    ev = Evidence()
    r, steps = ev.expected(K)
    _, inp, answer = historical("U1_T4_R100", 1, "nearest", r)
    old, new = inp["files"], r["files"]
    require(sha(ES / "series/contact_set.m") == inp["contact_code"]
            and sha(EXP / "hidden_ct_20261215/inverse_series/electric/one5.m") == inp["driver"],
            "версия граничных условий V")
    job, = [j for j in read(EXP.parent / ".notebook-runs" / ES.name / "paired/zones.local.json",
                           ZONES)["jobs"] if j["subject"] == "U1"]
    for k in ("mesh", "frac", "zones"):
        require(sha(Path(job[k])) == job[k+"_sha"], "версия L0")
    for f in (old, new):
        for k in ("mesh", "parts"):
            require(sha(Path(f[k]["path"])) == f[k]["sha"], "версия L2")
    old_meta, new_meta = [read(Path(f["mesh"]["path"]).parent / "ready.json") for f in (old, new)]
    require(old_meta["parent_sha"] == job["mesh_sha"] == new_meta["spec"]["root"], "родитель L0")
    for key in ("seed", "priority", "order", "points", "quadrature_is_nested"):
        require(old_meta["integration"][key] == new_meta["integration"][key], "порядок интегрирования")
    ma = read(Path(old["parts"]["path"]).with_suffix(".json"))
    mb = read(Path(new["parts"]["path"]).with_suffix(".json"))
    require(ma["sha"] == old["parts"]["sha"] and mb["parts_sha"] == new["parts"]["sha"]
            and ma["fraction_source"] == mb["source"] == job["frac_sha"]
            and ma["zone"] == mb["zone_sha"] == job["zones_sha"] and ma["variant"] == mb["variant"] == "fresh"
            and ma["paired_kernel"] == sha(ES / "paired/operators.py")
            and mb["stiffness"] == sha(ES / "paired/arms.py"), "базовые доли и матрицы")
    x, y = [loadmat(f["mesh"]["path"], variable_names=["nodes_mm"])["nodes_mm"] for f in (old, new)]
    pads, left, right = contacts(old, new, x, y)
    cols = compare_columns(columns(old["parts"], x, np.concatenate(left)),
                           columns(new["parts"], y, np.concatenate(right)))
    patches = read(VI / "contacts12/private/patches.json")["U1"]
    points = np.array([p["xyz"] for p in patches["R100"]])
    root = neighbourhood(job, points)
    source = read(VI / "size/private/U1_R1" / r["geometry"] / "geometry.json")["info"]["static"]
    prep = read(Path(job["mesh"]).parent / "preparation.local.json", source["prep"])
    masks = {}
    for tissue, path in prep["configuration"]["inputs"]["masks"].items():
        require(sha(Path(path)) == source["masks"][tissue] == prep["sources"][path], "маска")
        masks[tissue] = nib.load(path)
    local = compare_cells(children(old, x, np.concatenate(left[4:]), root),
                          children(new, y, np.concatenate(right[4:]), root), root[2], masks)
    by_pole = []
    for pole, point in zip(POLES, points, strict=True):
        def counts(coords):
            d = coords-point
            d2 = np.einsum("ij,ij->i", d, d)
            return [int(np.sum(d2 <= h*h)) for h in (5, 10)]
        m, n = counts(x), counts(y)
        extra = min((float(np.linalg.norm(point-p["xyz"])), lead, p["pole"])
                    for lead, items in patches.items() if lead not in old_meta["leads"] for p in items)
        by_pole.append(dict(pole=pole, V_5=m[0], VI_5=n[0], V_10=m[1], VI_10=n[1],
                            nearest_added=extra[1], added_pole=extra[2], distance_mm=extra[0]))
    out = dict(status=STATUS, contacts=pads, matrices=cols, neighbourhood=local, nodes=by_pole,
               nesting=nesting(x, y, points),
               epsilon=EPS, versions={k: sha(HERE/k) for k in
                                      ("r100.py", "postcheck.py", "audit_inputs.py", "evidence.py")},
               sources=[{k: v["sha"] for k, v in f.items()} for f in (old, new)], comparisons={})
    for folder in RUNS.glob("*/" + K):
        if not complete(folder):
            continue
        scope_check(folder.parent, ev)
        _, hashes = inspect(folder, r, steps)
        new_ans = read(folder / "response.json", hashes["response.json"])
        out["comparisons"][folder.parent.name] = dict(hashes=hashes, values=transfer(answer, new_ans))
    require(out["comparisons"], "нет завершённого прямого расчёта")
    (HERE / "private").mkdir(exist_ok=True)
    target = HERE / "private" / ("R100-" + digest(out) + ".json")
    target.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    csv_out(HERE / "R100_cells.csv", local)
    csv_out(HERE / "R100_nodes.csv", by_pole)
    print("Контакты", pads)
    print("Столбцы", cols)
    print("Вложенность", out["nesting"])
    print("Ячейки", local)
    for result in out["comparisons"].values():
        print("Разности T", result["values"])


if __name__ == "__main__":
    main()
