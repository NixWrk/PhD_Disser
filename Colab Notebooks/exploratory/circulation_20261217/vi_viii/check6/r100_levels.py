"""ЭС3. Сравнение L1 → L2 на одной постановке VI. Без запуска решателя."""
from r100 import (Path, np, VI, HERE, RUNS, PILOTS, Evidence, read, require, sha,
                  csv_out, digest, STATUS, complete, scope_check, inspect, contact_mass,
                  loadmat, load_entry, volume, EXP, ES, ZONES, POLES, json)
from evidence import HISTORY, FIELD, STEPS, RHO
from postcheck import checks
from scipy.sparse import csr_array

KEYS = (PILOTS[6], PILOTS[0])


def split_limits(a, c):
    """Границы для b при одновременной проверке b−a и c−b. Случай 0,02 < a < c."""
    require(.02 < a < c, "порядок Z")
    upper = (a+.02)/.995
    lower = .995*c-.02
    return dict(max_b_mesh_ohm=float(upper), min_b_remap_ohm=float(lower),
                separation_ohm=float(lower-upper))


def lift(x, y, coarse, fine, child_nodes, face_parent, coarse_faces):
    """Матрица следа линейных функций L1 на узлах диска L2 по родительским граням."""
    p = np.zeros((len(fine), len(coarse)))
    index = {k: i for i, k in enumerate(coarse)}
    seen = set()
    for pos, k in enumerate(fine):
        if k < len(x):
            p[pos, index[k]] = 1.
            continue
        r = face_parent[child_nodes == k]
        require(len(r) > 0, "новый узел вне границы")
        pairs = set()
        for parent in set(r):
            tri = coarse_faces[parent]
            for i, j in ((0, 1), (0, 2), (1, 2)):
                if np.max(abs(.5*(x[tri[i]]+x[tri[j]]) - y[k])) < 1e-10:
                    pairs.add(tuple(sorted((tri[i], tri[j]))))
        require(len(pairs) == 1, "неоднозначное ребро")
        edge, = pairs
        require(edge not in seen and all(k0 in index for k0 in edge), "ребро площадки")
        seen.add(edge)
        p[pos, [index[v] for v in edge]] = .5
    require(np.all(p.sum(1) == 1) and np.max(abs(p @ x[coarse]-y[fine])) < 1e-10, "перенос")
    return p


def check_pads(x, y, files, a, b):
    require(a["zc"].item() == b["zc"].item() == .01 and
            np.array_equal(a["terminal"].ravel(), np.arange(1, 9))
            and np.array_equal(a["terminal"], b["terminal"]), "модель контакта")
    tri = loadmat(files[0]["mesh"]["path"], variable_names=["boundary"])["boundary"] - 1
    mesh = loadmat(files[1]["mesh"]["path"], variable_names=["boundary", "immediate_face"])
    child, parent = mesh["boundary"]-1, mesh["immediate_face"].ravel()-1
    report = []
    for k in range(1, 9):
        old = a[f"nodes{k}"].ravel()-1
        new = b[f"nodes{k}"].ravel()-1
        faces, cols = np.nonzero(np.isin(child, new))
        p = lift(x, y, old, new, child[faces, cols], parent[faces], tri)
        m1, m2 = a[f"mass{k}"], b[f"mass{k}"]
        projected = p.T @ m2 @ p
        gap = projected - m1
        report.append(dict(lead="T4" if k <= 4 else "R100", pole=POLES[(k-1)%4],
                           L1=len(old), L2=len(new), area_error_mm2=float(abs(m2.sum()-m1.sum())*1e4),
                           max_mass_error_s=float(np.max(abs(gap))), relative=contact_mass(m1, projected)))
    return report


def local_parents(x, paths, centers, touch):
    cells = loadmat(paths["mesh"]["path"], variable_names=["elems"])["elems"] - 1
    distances = []
    for j in range(0, len(cells), 50000):
        centroid = x[cells[j:j+50000]].mean(axis=1)
        distances.append(np.min([np.linalg.norm(centroid-p, axis=1) for p in centers], axis=0))
    pick = np.flatnonzero(np.concatenate(distances) <= 15)
    near = np.flatnonzero(np.min([np.linalg.norm(x-p, axis=1) for p in centers], axis=0) <= 5)
    inner = np.union1d(near, touch)
    require(np.isin(np.flatnonzero(np.isin(cells, inner).any(1)), pick).all(), "граница выборки L1")
    return pick, cells[pick], inner


def interpolation(x, y, coarse, fine, owner):
    """По одному содержащему тетраэдру на узел. Наследуются вершины и середины рёбер."""
    i, j = np.triu_indices(4)
    coords = .5*(x[owner[:, i]] + x[owner[:, j]])
    ok = np.max(abs(coords-y[fine, None]), axis=2) < 1e-10
    require(np.all(ok.sum(axis=1) == 1), "неоднозначный узел L2")
    n, m = np.nonzero(ok)
    ends = np.stack((owner[n, i[m]], owner[n, j[m]]), axis=1).ravel()
    indices = np.searchsorted(coarse, ends)
    mask = (indices < len(coarse)) & (coarse[np.minimum(indices, len(coarse)-1)] == ends)
    mat = csr_array((np.full(mask.sum(), .5), (np.repeat(n, 2)[mask], indices[mask])),
                    shape=(len(fine), len(coarse)))
    mat.sum_duplicates()
    return mat


def project_parts(x, y, files, inner, touch, tet1, tet2, old):
    """Сравниваем только записанные блоки готовых интегралов. Без сборки и решения поля."""
    selected = np.isin(tet1, inner).any(1)[old]
    fine, ids = np.unique(tet2[selected].ravel(), return_index=True)
    p = interpolation(x, y, inner, fine, tet1[old[selected][ids//4]])
    ii = np.flatnonzero(np.diff(p.indptr))
    fine, p = fine[ii], p[ii, :]
    gaps = {}
    for k in range(1, 10):
        key = f"k{k}"
        blocks = []
        for f, nodes in zip(files, (inner, fine), strict=True):
            part = loadmat(f["parts"]["path"], variable_names=[key], spmatrix=False)[key]
            blocks.append(part[:, nodes][nodes, :])
            del part
        if k not in (5, 9):
            require(all(a.nnz == 0 for a in blocks), "другая ткань у R100")
            continue
        gaps[k] = (p.T @ blocks[1] @ p) - blocks[0]
    def peak(a):
        return float(np.max(abs(a.data), initial=0))
    result = []
    for name, nodes in (("R100", touch), ("local", inner)):
        pos = np.flatnonzero(np.isin(inner, nodes))
        soft, fat = [gaps[k][pos, :][:, pos] for k in (5, 9)]
        require(peak(soft+fat) < 1e-12, "интегралы на исходной сетке")
        result.append(dict(group=name, L1_nodes=len(pos), L2_nodes=len(np.unique(p[:, pos].nonzero()[0])),
                           soft_m=peak(soft), fat_m=peak(fat), sum_m=peak(soft+fat),
                           weighted_s=peak(soft/RHO[4]+fat/RHO[8])))
    return result


def fractions(meshfile, pick, base):
    m = loadmat(meshfile, variable_names=["parent", "changed"])
    result = base[m["parent"].ravel()[pick]-1]
    sel = m["changed"].ravel() - 1
    require(np.all(np.diff(sel) > 0), "доли и ячейки")
    where = np.searchsorted(sel, pick)
    mask = (where < len(sel)) & (sel[np.minimum(where, len(sel)-1)] == pick)
    result[mask] = loadmat(meshfile, variable_names=["frac"])["frac"][where[mask]]
    require(np.min(result) >= 0 and np.all(result.sum(1) == 1) and
            np.all(4096*result == np.rint(4096*result)), "доли")
    return result


def compare_layers(x, y, files, a, b):
    job, = [j for j in read(EXP.parent / ".notebook-runs" / ES.name / "paired/zones.local.json",
                           ZONES)["jobs"] if j["subject"] == "U1"]
    require(sha(Path(job["frac"])) == job["frac_sha"], "L0")
    for f in files:
        desc = read(Path(f["parts"]["path"]).with_suffix(".json"))
        require(desc["source"] == job["frac_sha"] and desc["zone_sha"] == job["zones_sha"]
                and desc["variant"] == "fresh" and desc["parts_sha"] == f["parts"]["sha"], "источник долей")
    base = loadmat(job["frac"], variable_names=["fractions"])["fractions"]
    centers = [p["xyz"] for p in read(VI / "contacts12/private/patches.json")["U1"]["R100"]]
    touch1, touch2 = [np.concatenate([p[f"nodes{k}"].ravel()-1 for k in range(5, 9)]) for p in (a, b)]
    i, tet1, inner = local_parents(x, files[0], centers, touch1)
    f1 = fractions(files[0]["mesh"]["path"], i, base)
    new = files[1]["mesh"]["path"]
    parents = loadmat(new, variable_names=["immediate_parent"])["immediate_parent"].ravel()-1
    index = np.full(int(parents.max())+1, -1, dtype=int)
    index[i] = np.arange(len(i))
    j = np.flatnonzero(index[parents] >= 0)
    old = index[parents[j]]
    elements = loadmat(new, variable_names=["elems"])["elems"] - 1
    require(np.isin(np.flatnonzero(np.isin(elements, touch2).any(1)), j).all(), "граница выборки L2")
    tet2 = elements[j]
    del elements
    f2 = fractions(new, j, base)
    before, after = volume(x[tet1]), volume(y[tet2])
    require(np.max(abs(np.bincount(old, after)-before)) < 1e-10, "объём родителя")
    delta = f2-f1[old]
    changed = np.any(delta != 0, axis=1)
    require(np.all(delta[:, 1:4] == 0) and np.all(delta[np.all(tet2 == tet1[old], axis=1)] == 0),
            "слои у R100")
    d = np.stack([np.linalg.norm(x[tet1].mean(axis=1)-p, axis=1) for p in centers], axis=1)
    direct1 = np.isin(tet1, touch1).any(axis=1)
    direct2 = np.isin(tet2, touch2).any(axis=1)
    require(np.all(f1[direct1, 0] == 1) and np.all(f2[direct2, 0] == 1), "ткань под площадкой")
    report = []
    sigma = 1 / np.array(RHO[4:])
    for limit in (5, 10, 15):
        for k, pole in enumerate(POLES):
            sel = (d.min(1) <= limit) & (d.argmin(1) == k)
            children = sel[old]
            selected = children & changed
            from_touch = selected & direct1[old]
            report.append(dict(pole=pole, radius_mm=limit, L1=int(sel.sum()), L2=int(children.sum()),
                               affected=int(selected.sum()), L1_touch=int((sel & direct1).sum()),
                               L2_touch=int((children & direct2).sum()),
                               L2_touch_changed=int((selected & direct2).sum()),
                               changed_below_L1=int(from_touch.sum()),
                               below_L1_max_fat=float(np.max(f2[from_touch, 4], initial=0)),
                               delta_fat_ml=float(after[selected] @ delta[selected, 4]),
                               abs_fat_ml=float(after[selected] @ abs(delta[selected, 4])),
                               max_relative_sigma=float(np.max(abs(delta[selected] @ sigma) /
                                                              (f1[old[selected]] @ sigma), initial=0))))
    return report, project_parts(x, y, files, inner, touch1, tet1, tet2, old)


def previous_baseline(level, request):
    plan = read(HISTORY / "plan.json", FIELD)
    task, = [t for t in plan["tasks"] if t["case"] == "U1_T4_R100" and t["rr"] == 1
             and t["policy"] == "nearest" and t["level"] == level]
    folder = HISTORY / task["id"]
    receipt = read(folder / "accepted.json")
    loc = folder / receipt["payload"]["attempt"]
    answer = read(loc / "response.json", receipt["payload"]["sha"])
    req = read(loc / "input.json", answer["input_sha"])
    require(req["id"] == answer["id"] == task["id"] and receipt["version"] == req["version"] == FIELD
            and req["variant"] == "fresh" and all(req[k] == request[k] for k in
            ("level", "rho", "kernel", "column", "leads", "device", "frequency", "subject")), "контроль V")
    checks(answer, 4)
    return answer["T"][3][2]


def main():
    ev = Evidence()
    packets = [ev.expected(k) for k in KEYS]
    r1, r2 = [p[0] for p in packets]
    files = [r1["files"], r2["files"]]
    require(all(r1[k] == r2[k] for k in ("geometry", "leads", "ports", "rho", "steps", "column",
            "points", "anchor", "driver", "kernel", "record_id")) and packets[0][1] == packets[1][1]
            and all(files[0][key] == files[1][key] for key in ["region"]+[f"step{i}" for i in range(9)]),
            "общие условия")
    for f in files:
        for k in ("mesh", "parts"):
            require(sha(Path(f[k]["path"])) == f[k]["sha"], "состав L1 и L2")
    grid = read(Path(files[1]["mesh"]["path"]).parent / "ready.json")
    require(grid["spec"]["previous"] == files[0]["mesh"]["sha"], "вложенность")
    x, y = [loadmat(f["mesh"]["path"], variable_names=["nodes_mm"])["nodes_mm"] for f in files]
    require(np.array_equal(x, y[:len(x)]), "потеря узла L1")
    a, b = [load_entry(f["pads"]) for f in files]
    pads = check_pads(x, y, files, a, b)
    tissue, parts = compare_layers(x, y, files, a, b)
    prior = [previous_baseline(r["level"], r) for r in (r1, r2)]
    out = dict(status=STATUS, V_ohm=prior, pads=pads, tissue=tissue, parts=parts, responses={},
               sources=[{k: v["sha"] for k, v in f.items()} for f in files],
               code={f: sha(HERE/f) for f in ("r100_levels.py", "r100.py", "audit_inputs.py",
                                               "postcheck.py", "evidence.py")})
    for scope in RUNS.glob("*/scope.json"):
        folders = [scope.parent / k for k in KEYS]
        if not all(map(complete, folders)):
            continue
        scope_check(scope.parent, ev)
        signatures, matrices = [], []
        for folder, args in zip(folders, packets, strict=True):
            _, hashes = inspect(folder, *args)
            signatures.append(hashes)
            matrices.append(read(folder/"response.json", hashes["response.json"])["rows"])
        series = []
        for h, s, t in zip(STEPS, *matrices, strict=True):
            left, right = np.array(s["T"]), np.array(t["T"])
            delta = right - left
            threshold = .02 + .005*abs(right[3, 2])
            series.append(dict(step_ml=h, L1_ohm=float(left[3, 2]), L2_ohm=float(right[3, 2]),
                               diff_ohm=float(delta[3, 2]), limit_ohm=float(threshold),
                               ratio=float(abs(delta[3, 2])/threshold),
                               diff_T4_ohm=float(delta[1, 0]),
                               min_eigen_ohm=float(np.linalg.eigvalsh(.5*(delta + delta.T))[0]),
                               **split_limits(left[3, 2], right[3, 2])))
        out["responses"][scope.parent.name] = dict(inputs=signatures, rows=series)
        print("V", prior, "VI", series[0])
        print("Превышения", sum(v["ratio"] > 1 for v in series),
              "макс. |δΔZ|, мОм", max(abs(v["diff_ohm"] - series[0]["diff_ohm"])*1000 for v in series))
    require(out["responses"], "нет завершённой пары")
    (HERE / "private").mkdir(exist_ok=True)
    (HERE / "private" / ("L12-" + digest(out) + ".json")).write_text(
        json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    csv_out(HERE / "L12_pads.csv", pads)
    csv_out(HERE / "L12_layers.csv", tissue)
    csv_out(HERE / "L12_parts.csv", parts)
    print("Ограничение на узлы L1", parts)
    for radius in (5, 10, 15):
        portion = [s for s in tissue if s["radius_mm"] == radius]
        print(radius, {k: sum(q[k] for q in portion) for k in portion[0] if k not in
                       ("radius_mm", "pole", "max_relative_sigma")})


if __name__ == "__main__":
    main()
