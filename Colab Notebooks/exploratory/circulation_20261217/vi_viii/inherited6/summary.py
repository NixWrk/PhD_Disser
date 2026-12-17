"""ЭС3.3. Независимая сверка долей вблизи фактических площадок VI, без расчёта поля."""
import csv
from time import perf_counter
from .source6 import HERE, check, source, p, kernel, original_registry
from .replay import receipt, request6
from refine6 import src, np, loadmat, centres
from threadpoolctl import threadpool_limits

POLES = ("I+", "V+", "V-", "I-")


def r100(level):
    home, report = original_registry()
    batch = f"U1_M_T4_R100_R1_L{level}_nearest_Q4096"
    return p.pinned(home / batch / "request.json", report["packets"][batch]["input"])


def check_positions(x, m, ids):
    check(len(ids) and 0 <= ids.min() <= ids.max() < len(x) and len(ids) == len(set(ids)), "pad_nodes")
    weights = np.asarray(m.sum(axis=1)).ravel()
    check(len(weights) == len(ids) and weights.min() > 0, "pad_weights")
    return np.average(x[ids], weights=weights, axis=0)


def analyse(level):
    prior = r100(level)
    initial = p.digest(prior)
    case = request6(prior)
    check(p.digest(prior) == initial and case["id"] != prior["id"] and
          all(case[k] == prior[k] for k in prior if k not in ("id", "files")) and
          [k for k in case["files"] if case["files"][k] != prior["files"][k]] == ["parts"],
          "changed_request")
    check(case["leads"] == ["T4", "R100"] and case["policy"] == "nearest" and
          case["points"] == 4096 and case["anchor"] == "U1_R1", "pilot")
    info = receipt(level)
    report = info["report"]
    meta, grid = source(level)
    patches = centres("U1", "all")
    check(p.digest({k: v.tolist() for k, v in patches.items()}) == meta["spec"]["centres"], "centres")
    data = case["files"]
    pads = loadmat(data["pads"]["path"])
    mesh = loadmat(data["mesh"]["path"], variable_names=[
        "nodes_mm", "elems", "boundary", "immediate_parent", "parent", "changed", "frac"])
    kernel.check_pads(pads, np.unique(mesh.pop("boundary")), 8)
    check(np.array_equal(pads["terminal"].ravel(), np.arange(1, 9)), "terminals")
    x = mesh["nodes_mm"]
    e = mesh["elems"]-1
    old_ids = mesh["parent"].ravel()-1
    _, folder, _, proof, _ = src.static("U1")
    check(proof["fractions"] == grid["source"], "L0")
    original = loadmat(folder / "fractions_q4096.mat", variable_names=["fractions"])["fractions"]
    fresh = original[old_ids]
    fresh[mesh["changed"].ravel()-1] = mesh["frac"]
    if level == 2:
        _, previous = source(1)
        file = kernel.file_info(previous["mesh"], previous["mesh_sha"])
        coarse = loadmat(file["path"], variable_names=["parent", "changed", "frac"])
        f = original[coarse["parent"].ravel()-1]
        f[coarse["changed"].ravel()-1] = coarse["frac"]
    else:
        f = original
    inherited = f[mesh["immediate_parent"].ravel()-1]
    del mesh, original, f
    diff = fresh - inherited
    del fresh, inherited
    affected = np.any(diff != 0, axis=1)
    check(affected.sum() == report["changed"] and not np.any(diff[:, 3]), "counts")
    # Для независимого контроля используем определитель в мм и сумму модулей по всем пяти тканям.
    changed = np.flatnonzero(affected)
    share = np.zeros(len(e))
    for j in range(0, len(changed), 50000):
        part = changed[j:j+50000]
        t = x[e[part]]
        v = np.linalg.det(t[:, 1:]-t[:, :1])/6000.
        check(v.min() > 0, "orientation")
        share[part] = .5*v*np.abs(diff[part]).sum(1)
    check(abs(share.sum()-report["half_l1_ml"]) < 1.e-8, "volume_check")
    # Учитываются все тетраэдры, имеющие общий узел с площадкой, независимо от площади грани.
    rows = []
    for i, label in enumerate(("T4", "R100")):
        for j, pole in enumerate(POLES):
            k = str(4*i+j+1)
            ids = pads["nodes"+k].ravel().astype(int)-1
            cen = check_positions(x, pads["mass"+k], ids)
            vertex = np.zeros(len(x), bool)
            vertex[ids] = True
            touched = np.flatnonzero(vertex[e].any(1))
            rows.append(dict(level=level, lead=label, pole=pole, nodes=len(ids),
                             centre_offset_mm=float(np.linalg.norm(cen-patches[label][j])),
                             cells=len(touched), changed=int(affected[touched].sum()),
                             half_l1_ml=float(share[touched].sum()),
                             max_fraction=float(abs(diff[touched]).max())))
    metrics = dict(level=level, nodes=report["nodes"], new_nodes=report["new_nodes"],
        elements=report["cells"], prior_cells=report["prior_cells"],
        split_parents=report["split_parents"], children=report["child_cells"], changed=report["changed"],
        half_l1_ml=float(share.sum()), max_fraction=report["max_change"], node_error_mm=report["node_error_mm"],
        max_parent_rel=report["max_volume_rel"], volume_error_ml=report["volume_error_ml"],
        R1=report["heart"]["U1_R1"]["cells"], R2=report["heart"]["U1_R2"]["cells"],
        **report["operator"])
    metrics.pop("nonzeros")
    parts = []
    for i, errors in enumerate(report["errors"]):
        parts.append(dict(level=level, **errors, inherited_ml=report["transferred_ml"][i],
                          parent_ml=report["prior_ml"][i], fresh_ml=report["fresh_ml"][i],
                          fresh_minus_inherited_ml=report["fresh_ml"][i]-report["transferred_ml"][i]))
    return rows, metrics, parts


def save(name, table):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def main():
    start = perf_counter()
    sites, totals, operators = [], [], []
    for level in (1, 2):
        rows, summary, errors = analyse(level)
        sites.extend(rows)
        totals.append(summary)
        operators.extend(errors)
        print(level, summary["changed"], summary["half_l1_ml"], round(perf_counter()-start, 1), flush=True)
    save("contacts.csv", sites)
    save("checks.csv", totals)
    save("operators.csv", operators)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
