"""ЭС3.4. Только У3, прямая пара 007, L2 с долями исходной L1. Без решения поля."""
from copy import deepcopy
from pathlib import Path
from .source6 import check, p, kernel, original_registry, PRIVATE, VI, codes

ROOT = PRIVATE / "U3_L2_from_L1"
STAMPS = {
    1: ("9a72320a3933a6ff08a46f051852028990ee9c7f371995aad5313eaf89eb14b9",
        "be717c244d6b985fc2fac29290ffa0b23cd793937b3874d8451bc97a344fda41"),
    2: ("fc9ead1847f991c65f1dbffbf11214a5567320d84ab98c924e48b5c9ed12ac7d",
        "1724098ebdce59ee84541680e86dd273071125ec4b4485cf474fe2ef38d98020")}
PAIR = "U3_P_2026-10-22_unmarked_007_static_L2_"
TISSUES = ("soft", "lung", "bone", "heart", "fat")


def grid(level):
    folder = VI / "private/nested" / f"U3_all_L{level}"
    ready, parts = STAMPS[level]
    head = p.pinned(folder / "ready.json", ready)
    rec = p.pinned(folder / "parts.json", parts)
    spec = head["spec"]
    check(spec["person"] == rec["subject"] == "U3" and spec["group"] == "all"
          and spec["level"] == rec["level"] == level and head["nodes"] == rec["nodes"]
          and head["sha"] == rec["mesh_sha"] and spec["root"] == rec["parent_sha"]
          and head["quality"]["passed"] and head["root_surface"]["passed"]
          and head["surface"]["passed"] and rec["variant"] == "fresh" and rec["ready"]
          and rec["zone_sha"] is None and rec["volume_ml"][:4] == [0]*4, "U3_grid")
    return head, rec


def original7(policy="nearest", points=4096):
    """Проверенный исходный вход VI пробы 007 без пассивных площадок."""
    folder, registry = original_registry()
    key = f"{PAIR}{policy}_Q{points}"
    return p.pinned(folder / key / "request.json", registry["packets"][key]["input"])


def receipt():
    note = p.read(ROOT / "receipt.json")
    data = note["payload"]
    check(p.digest(data) == note["sha"] and data["program"] == p.sha(__file__)
          and data["dependencies"] == codes() and data["level"] == 2 and data["subject"] == "U3"
          and data["variant"] == "immediate_parent" and data["status"] == p.STATUS
          and data["sources"] == [STAMPS[i][1] for i in (1, 2)], "U3_receipt")
    return data


def request6(original):
    """Только копия исходного запроса VI с заменой files.parts и id."""
    r = original
    check(isinstance(r, dict) and r.get("study") == "VI" and r.get("subject") == "U3"
          and r.get("anchor") == "U3_static" and r.get("level") == 2
          and r.get("leads") == ["B60", "A"] and len(r.get("ports", [])) == 8
          and r.get("record_id") == "U3/2026-10-22/unmarked/007" and r.get("confirmed") is True
          and r.get("policy") in p.POLICIES and r.get("points") in p.POINTS, "U3_007_direct")
    check(r.get("id") == p.digest({k: v for k, v in r.items() if k != "id"})
          and r == original7(r["policy"], r["points"]), "verified_007")
    check(r["frequency"] == 100000 and r["device"] == "Scorpion" and r["rho"] == kernel.RHO
          and r["steps"] == list(p.STEPS) and r["driver"] == p.sha(kernel.DRIVER)
          and r["adapter"] == p.sha(kernel.__file__) and r["kernel"] == p.CORE_SHA == p.sha(p.CORE),
          "protocol6")
    data = receipt()
    _, source = grid(2)
    f = r["files"]
    check(source["mesh_sha"] == f["mesh"]["sha"] == data["mesh_sha"]
          and source["parts_sha"] == f["parts"]["sha"] == data["old_sha"]
          and data["heart"]["region"] == f["region"]["sha"]
          and data["heart"]["steps"][str(r["points"])] ==
          [f[f"step{i}"]["sha"] for i in range(len(p.STEPS))], "U3_files")
    for item in f.values():
        kernel.file_info(item["path"], item["sha"])
    result = deepcopy(r)
    result["files"]["parts"] = kernel.file_info(ROOT / "parts.mat", data["sha"])
    result.pop("id")
    result["id"] = p.digest(result)
    return result


def free():
    import psutil
    gb = psutil.virtual_memory().available / 2**30
    check(gb >= 14, "free_memory_below_14_GiB")
    return gb


def heart(level, info, mesh, fractions):
    from .inherit import np, loadmat
    folder, rec, _ = kernel.resolve("U3_static", level, info)
    file = kernel.file_info(folder / "region.mat", rec["region_sha"])
    reg = loadmat(file["path"])
    ids = reg["child"].ravel()-1
    parent = mesh["parent"].ravel()
    check(len(ids) == 27695 and np.array_equal(ids, np.flatnonzero(np.isin(parent, reg["parent"])))
          and np.array_equal(mesh["elems"][ids], reg["elem"])
          and np.array_equal(parent[ids], reg["parent"].ravel())
          and np.array_equal(fractions[ids], reg["original"])
          and np.count_nonzero(fractions[:, 3]) == np.count_nonzero(fractions[ids, 3]), "region_binding")
    steps = {}
    for q in p.POINTS:
        _, issues = kernel.describe(rec["steps"], q)
        check(not issues, "VI_step_rejection")
        steps[q] = []
        for state in rec["steps"]:
            row, = [v for v in state["integrations"] if v["points"] == q]
            kernel.file_info(folder / row["file"], row["sha"])
            steps[q].append(row["sha"])
    return ids, dict(region=rec["region_sha"], steps=steps)


def build():
    import inspect
    import gc
    from scipy.sparse import csc_matrix
    from .inherit import (src, g, np, loadmat, read_mesh, volumes, embedding, maximum,
                          assemble, stiffness, memory)
    check(free() > 19, "assembly_headroom")
    _, root, _, proof, _ = src.static("U3")
    _, one = grid(1)
    head, two = grid(2)
    check(head["spec"]["previous"] == one["mesh_sha"] and one["source"] == two["source"] ==
          proof["fractions"] and one["parent_sha"] == two["parent_sha"] == proof["mesh"]
          and p.sha(inspect.getsourcefile(stiffness)) == two["stiffness"] == one["stiffness"],
          "U3_chain")
    f0 = loadmat(root / "fractions_q4096.mat", variable_names=["fractions"])["fractions"]
    m1, a = read_mesh(one, f0)
    m2, b = read_mesh(two, f0)
    del f0
    x0, e0 = m1["nodes_mm"], m1["elems"]-1
    x, e = m2["nodes_mm"], m2["elems"]-1
    parent = m2["immediate_parent"].ravel()-1
    faces = m2["immediate_face"].ravel()-1
    check(parent.min() >= 0 and faces.min() >= 0
          and np.array_equal(m1["parent"].ravel()[parent], m2["parent"].ravel())
          and np.array_equal(m1["face_id"].ravel()[faces], m2["face_id"].ravel()), "parent_chain")
    inherited = a[parent]
    i, h1 = heart(1, one, m1, a)
    j, h2 = heart(2, two, m2, b)
    check(np.array_equal(parent[j], i) and np.array_equal(e[j], e0[i]) and
          np.array_equal(inherited[j], b[j]) and np.array_equal(inherited[:, 3], b[:, 3])
          and h1["steps"] == h2["steps"], "U3_heart")
    del m1, m2
    print("U3 heart matched", len(i), "cells", free(), flush=True)
    v0, v = volumes(x0, e0), volumes(x, e)
    rel = g.check_volumes(x0, e0, v, parent)
    P, report = embedding(x0, e0, x, e, parent)
    mask = (inherited != b).any(1)
    check((e[mask] != e0[parent[mask]]).any(1).all(), "unchanged_cells")
    changed = (b[mask]-inherited[mask])
    old_ml, new_ml, fresh_ml = v0 @ a/1000, v @ inherited/1000, v @ b/1000
    check(maximum(old_ml-new_ml) < 1.e-6 and maximum(old_ml-one["volume_ml"][4:]) < 1.e-6
          and maximum(fresh_ml-two["volume_ml"][4:]) < 1.e-6, "tissue_balance")
    increase = v[mask] @ np.maximum(changed, 0)/1000
    decrease = v[mask] @ np.maximum(-changed, 0)/1000
    check(maximum(increase-decrease-(fresh_ml-new_ml)) < 1.e-6, "redistribution")
    report.update(changed=int(mask.sum()), cells=len(e), max_parent_rel=rel,
                  half_l1_ml=float(increase.sum()), heart_cells=len(i),
                  changed_per_tissue=(changed != 0).sum(0).tolist(),
                  increase_ml=increase.tolist(), decrease_ml=decrease.tolist(),
                  parent_ml=old_ml.tolist(), inherited_ml=new_ml.tolist(), fresh_ml=fresh_ml.tolist())
    print("U3", report, flush=True)
    del changed, mask, v, v0, a, e0, x0, parent
    matrices, errors = {}, []
    for k in range(1, 10):
        free()
        name = f"k{k}"
        old = loadmat(two["parts"], variable_names=[name])[name].tocsc()
        coarse = loadmat(one["parts"], variable_names=[name])[name].tocsc()
        if k <= 4:
            check(not old.nnz and not coarse.nnz, "empty_arm_parts")
            fine = csc_matrix((len(x), len(x)))
            gap = 0.
        else:
            fine = assemble(x, e, inherited[:, k-5])
            w = b[:, k-5]-inherited[:, k-5]
            delta = old-fine
            if w.any():
                delta -= assemble(x, e, w)
            gap = maximum(delta.data)
            del delta, w
        if k == 8:
            check(not (old != fine).nnz, "heart_operator")
        pullback = maximum((P.T @ (fine @ P) - coarse).data)
        check(gap < 1.e-10 and pullback < 1.e-10, "matrix_check")
        errors.append(dict(k=k, difference=gap, galerkin=pullback))
        matrices[name] = fine
        del old, coarse
        print(name, gap, pullback, memory(), flush=True)
    file = ROOT / "parts.mat"
    tmp = ROOT / "parts.pending.mat"
    g.matfile(tmp, matrices)
    del matrices, P, fine, e, b, inherited
    gc.collect()
    y = (x-x.mean(0))*.001
    for row in errors:
        k = row["k"]
        A = loadmat(tmp, variable_names=[f"k{k}"])[f"k{k}"].tocsc()
        ml = new_ml[k-5] if k > 4 else 0.
        sym = maximum((A-A.T).data)
        residual = maximum(A @ np.ones(len(x)))
        moment = maximum(y.T @ (A @ y)*1.e6 - ml*np.eye(3))
        check(A.shape == (len(x), len(x)) and np.isfinite(A.data).all() and
              ((A.nnz == 0) == (k <= 4)) and max(sym, residual) < 1.e-10 and moment < 1.e-6,
              "matrix_readback")
        row.update(symmetry=sym, row_sum=residual, moment_ml=moment)
        del A
    g.publish(tmp, file)
    data = dict(level=2, subject="U3", status=p.STATUS, variant="immediate_parent",
                sources=[STAMPS[i][1] for i in (1, 2)], mesh_sha=two["mesh_sha"],
                old_sha=two["parts_sha"], sha=p.sha(file), program=p.sha(__file__),
                dependencies=codes(), heart=h2, report=report, errors=errors)
    g.queue.write(ROOT / "receipt.json", p.encode(dict(payload=data, sha=p.digest(data))))
    r = request6(original7())
    print("U3_ready", r["id"], data["sha"], memory(), free(), flush=True)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    from .inherit import g
    with g.queue.lock(ROOT), threadpool_limits(limits=1):
        build()
