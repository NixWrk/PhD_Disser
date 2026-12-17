"""ЭС3.4. Перераспределение объёма по парам тканей и контроль площадок 007."""
from .u3 import TISSUES, ROOT, free, receipt, grid, original7, request6
from .source6 import p, check, kernel
from .summary import save, POLES
from .inherit import np, loadmat, src, read_mesh, memory
from threadpoolctl import threadpool_limits

SHA = "db7bd4eef25fd86ed1d9a81e9a9272ed996bfd982aafff82d748be93a71ff15f"


def transitions(delta, ml):
    check(delta.shape == (len(ml), 5) and (ml > 0).all(), "shape")
    check((np.count_nonzero(delta, axis=1) == 2).all() and (delta.sum(1) == 0).all(),
          "ambiguous_transfer")
    source = delta.argmin(1)
    target = delta.argmax(1)
    amounts = ml*delta.max(1)
    return 5*source+target, amounts


def main():
    check(free() > 19 and p.sha(ROOT / "receipt.json") == SHA, "resources_or_version")
    data = receipt()
    report = data["report"]
    r = original7()
    q = request6(r)
    check([k for k in q["files"] if q["files"][k] != r["files"][k]] == ["parts"], "files")
    ref = src.static("U3")[1]
    initial = loadmat(ref / "fractions_q4096.mat", variable_names=["fractions"])["fractions"]
    one, before = read_mesh(grid(1)[1], initial)
    two, fresh = read_mesh(grid(2)[1], initial)
    del initial
    parent = two["immediate_parent"].ravel()-1
    diff = fresh - before[parent]
    del fresh, before
    pick = np.flatnonzero((diff != 0).any(1))
    check(len(pick) == report["changed"], "changed")
    delta = diff[pick]
    del diff
    x, e = two["nodes_mm"], two["elems"]-1
    check((one["elems"][parent[pick]] != two["elems"][pick]).any(1).all(), "affected_identity")
    ml = np.zeros(len(pick))
    for j in range(0, len(pick), 50000):
        tet = x[e[pick[j:j+50000]]]
        ml[j:j+len(tet)] = np.linalg.det(tet[:, 1:]-tet[:, :1])/6000
    code, amounts = transitions(delta, ml)
    check(abs(amounts.sum()-report["half_l1_ml"]) < 1.e-9, "transfer_volume")
    for k, field in enumerate(("decrease_ml", "increase_ml")):
        ix = code//5 if k == 0 else code%5
        np.testing.assert_allclose(np.bincount(ix, weights=amounts, minlength=5), report[field],
                                   atol=1.e-10, rtol=0)
    movement = [dict(source=TISSUES[c//5], target=TISSUES[c%5], cells=int((code == c).sum()),
                     volume_ml=float(amounts[code == c].sum())) for c in np.unique(code)]
    check(np.count_nonzero(delta[:, 3]) == 0, "heart")
    tables = [dict(tissue=t, cells=report["changed_per_tissue"][j],
                   inherited_ml=report["inherited_ml"][j], fresh_ml=report["fresh_ml"][j],
                   increase_ml=report["increase_ml"][j], decrease_ml=report["decrease_ml"][j],
                   net_ml=report["increase_ml"][j]-report["decrease_ml"][j])
              for j, t in enumerate(TISSUES)]
    pads = loadmat(r["files"]["pads"]["path"])
    boundary = loadmat(r["files"]["mesh"]["path"], variable_names=["boundary"])["boundary"]
    kernel.check_pads(pads, np.unique(boundary), 8)
    check(np.array_equal(pads["terminal"].ravel(), np.arange(1, 9)), "pads")
    check(np.array_equal(r["ports"], np.kron(np.eye(2), [[1, 0], [0, 1], [0, -1], [-1, 0]])), "order")
    contacts = []
    for index in range(8):
        nodes = pads["nodes"+str(index+1)].ravel().astype(int)-1
        used = np.zeros(len(x), bool)
        used[nodes] = True
        touch = used[e].any(1)
        select = touch[pick]
        local = delta[select]
        contacts.append(dict(lead=r["leads"][index//4], pole=POLES[index%4], nodes=len(nodes),
                             cells=int(touch.sum()), changed=int(select.sum()),
                             half_l1_ml=float(amounts[select].sum()),
                             **{name+"_cells": int(np.count_nonzero(local[:, k]))
                                for k, name in enumerate(TISSUES)}))
    save("u3_transfer.csv", movement)
    save("u3_tissues.csv", tables)
    save("u3_contacts.csv", contacts)
    save("u3_operators.csv", data["errors"])
    print("verified", memory(), "MB", free(), "GiB free")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
