"""СКТ3.1. Малые локальные проверки готовых MAT и исходных ответов V. Поле не решается."""
import hashlib
import json
import os
from pathlib import Path

# Ограничение до загрузки BLAS.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
import numpy as np
from scipy.io import loadmat

from evidence import (ANCHORS, HERE, PILOTS, RHO, ROOT, SIDE, STATUS, STEPS, V_CASES,
                      VI, Evidence, digest, historical, read, require, sha)
from postcheck import checks, reference

POLES = ["I+", "V+", "V-", "I-"]


def load_entry(entry):
    path = Path(entry["path"])
    require(sha(path) == entry["sha"], "контрольная сумма MAT")
    return loadmat(path)


def registry():
    db = ROOT / "MATLAB_TRKG4_real_subjects/configs/tissue_literature_v2.json"
    require(hashlib.sha256(db.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            == "faf79c08cdf83a0717ed56ab88751b7cfeccbdf1167226ac363c08bd943936f3", "реестр")
    data = read(db)
    tissues = ["Muscle", "Lung (Inflated)", "Bone (Cortical)", "Heart Muscle", "Fat"]
    values = [data["tissues"][s]["gabriel_at_frequency"]["100000"]["rho_ohm_m"] for s in tissues]
    require(values[:1] * 4 + values == RHO and
            data["screening_profiles"]["100000"]["frequency_hz"] == 100000, "ρ")


def patch_source():
    patches = {**read(VI / "contacts12/private/patches.json"),
               **read(VI / "contacts3/private/patches.json")}
    src = read(VI / "contacts3/private/pads.json")
    trial, = [v for v in src["trials"] if v["record"] == "007"]
    require([trial["BEI1"], trial["BEI2"]] == ["B60", "A"] and trial["simultaneous_pair"]
            and trial["roles"] == "inferred" and trial["inactive_uncertain"], "проба 007")
    u = patches["U3"]
    active = u["B60"] + u["A"]
    for entry, name in zip(active, trial["active"], strict=True):
        require(entry["faces"] == src["pads"][name]["boundary_face_ids_1"], "вывод 007")
    bottom = [p for p in u["A22"] if p not in u["A"]]
    require(len(bottom) == len(set(trial["passive_v4_assumption"])) == 4, "нижние площадки")
    for entry in bottom:
        names = src["groups"]["A22"]["groups"][entry["pole"]]
        name, = set(trial["passive_v4_assumption"]).intersection(names)
        require(name.endswith("_bottom") and entry["faces"] == src["pads"][name]["boundary_face_ids_1"],
                "нижняя площадка 007")
    for person in patches.values():
        for lead, items in person.items():
            if lead in ("A", "B60", "T4", "R100", "R200"):
                require([p["pole"] for p in items] == POLES, "порядок полюсов")
        # Оси LPS, рост x от правой стороны к левой, рост z от ног к голове.
        require(np.all(np.diff([p["centre"][0] for p in person["A"]]) > 0), "стороны рук")
    for lead in ("T4", "R100", "R200"):
        require(np.all(np.diff([p["centre"][2] for p in patches["U1"][lead]]) > 0), "направление У1")
    require(np.all(np.diff([p["centre"][2] for p in u["B60"]]) > 0), "направление У3")
    return patches, bottom


def contact_check(key, request, nodes, patches, bottom):
    items = [p for k in request["leads"] for p in patches[request["subject"]][k]]
    if key.endswith("_passive"):
        items += bottom
    pad = load_entry(request["files"]["pads"])
    require(pad["zc"].item() == .01 and len(items) == len(request["ports"])
            and np.array_equal(pad["terminal"].ravel(), np.arange(1, len(items)+1)), "выводы")
    areas, centre_errors, area_errors = [], [], []
    used = set()
    for i, orig in enumerate(items, 1):
        ids = pad[f"nodes{i}"].ravel()
        require(orig["qc"] == "pass" and len(set(ids)) == len(ids) and len(ids) >= 3
                and min(ids) > 0 and max(ids) <= len(nodes) and not used.intersection(ids), "узлы")
        used.update(ids)
        m = pad[f"mass{i}"]
        require(m.shape == (len(ids), len(ids)) and m.min() >= -1e-14
                and np.max(np.abs(m - m.T)) < 1e-12, "матрица площадки")
        w = m.sum(axis=0) * .01 * 1e6
        area = float(w.sum())
        centre = (w / area) @ nodes[ids - 1]
        areas.append(area)
        area_errors.append(max(abs(area - orig["area"]), abs(area - pad["area_mm2"].ravel()[i-1])))
        centre_errors.append(float(np.linalg.norm(centre - orig["centre"])))
    require(max(centre_errors) < 1e-5 and max(area_errors) < 1e-4
            and max(abs(a/(np.pi*2.5**2)-1) for a in areas) < .1, "контакт на сетке")
    if key.endswith("_passive"):
        other = read(Path(request["files"]["pads"]["path"]).parent / "report.json")["sets"][SIDE]
        primary = load_entry(other)
        for i in range(1, 9):
            for name in (f"mass{i}", f"nodes{i}"):
                require(np.array_equal(primary[name], pad[name]), "смена активных площадок")
        require(not np.any(request["ports"][8:]), "ток пассивного электрода")
    return dict(count=len(areas), min_area=min(areas), max_area=max(areas),
                area_error=float(max(area_errors)), centre_error=max(centre_errors))


def geometry(request, steps, nodes):
    files = request["files"]
    region = load_entry(files["region"])
    a, b, c, d = nodes[region["elem"] - 1].transpose(1, 0, 2)
    vol = np.einsum("ij,ij->i", b-a, np.cross(c-a, d-a)) / 6000
    require(min(vol) > 0 and np.max(abs(vol-region["volume"].ravel())) < 1e-10, "мл тетраэдра")
    q = request["points"]
    errors, values = [], []
    for j, step in enumerate(steps):
        f = load_entry(files["step" + str(j)])["counts"]
        require(f.dtype == np.uint16 and f.shape == (len(vol), 2, 5) and np.all(f.sum(2) == q)
                and np.array_equal(f[:, 0, 3], f[:, 1, 3]), "разделение областей")
        if j == 0:
            bone = f[:, :, 2].copy()
            if q == 4096:
                require(np.all(bone == region["original"][:, 2, None]*q), "исходная кость")
        require(np.array_equal(f[:, :, 2], bone), "изменение кости")
        volume = float(vol @ f[:, 0, 3] / q)
        errors.append(abs(volume-step["realized_ml"]))
        values.append(volume)
    require(max(errors) < 1e-8, "достигнутый объём")
    return dict(error_ml=max(errors), step_error_ml=max(abs(v-values[0]-h) for v, h in zip(values, STEPS)))


def previous_pads(files, leads, patches, new):
    support = load_entry(files["support"])
    arm = load_entry(files["pads"])
    nodes = loadmat(files["mesh"]["path"], variable_names=["nodes_mm"])["nodes_mm"]
    new_nodes = loadmat(new["mesh"]["path"], variable_names=["nodes_mm"])["nodes_mm"]
    new_pads = load_entry(new["pads"])
    size = 0
    mass_error = 0.
    counts = []
    require(arm["zc"].item() == .01, "контактный параметр V")
    ea, ec = [], []
    for channel, lead in enumerate(leads):
        for i, p in enumerate(patches[lead], 1):
            if lead == "A":
                tri = nodes[arm[f"face{i}"]-1]
                w = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)/2
                x = tri.mean(axis=1)
            else:
                w = support[f"mass{lead}_{i}"].sum(1) * .01 * 1e6
                x = nodes[support[f"nodes{lead}_{i}"].ravel()-1]
                slot = str(4*channel+i)
                y = new_nodes[new_pads["nodes"+slot].ravel()-1]
                a = np.lexsort(x.T)
                b = np.lexsort(y.T)
                require(np.array_equal(x[a], y[b]), "носитель контакта V")
                delta = support[f"mass{lead}_{i}"][a][:, a] - new_pads["mass"+slot][b][:, b]
                mass_error = max(mass_error, float(np.max(abs(delta))))
                size += len(a)
                if lead == "R100":
                    # Один и тот же центр, независимый подсчёт узлов в двух окрестностях.
                    def near(coords):
                        d = coords - p["xyz"]
                        squared = np.einsum("ij,ij->i", d, d)
                        return [int(np.count_nonzero(squared <= r*r)) for r in (5, 10)]
                    counts.append(dict(pole=p["pole"], V=near(nodes), VI=near(new_nodes)))
            ea.append(abs(w.sum()-p["area"]))
            ec.append(np.linalg.norm((w/w.sum())@x-p["centre"]))
    require(max(ea) < 1e-4 and max(ec) < 1e-5, "контакты V")
    require(mass_error < 1e-14, "граничная матрица V")
    old_mat = read(Path(files["parts"]["path"]).parent / "parts_fresh.json")
    new_mat = read(Path(new["parts"]["path"]).parent / "parts.json")
    require(old_mat["sha"] == files["parts"]["sha"] and old_mat["zone"] == new_mat["zone_sha"]
            and old_mat["fraction_source"] == new_mat["source"], "материалы V и VI")
    return dict(area_error_mm2=float(max(ea)), centre_error_mm=float(max(ec)), disk_nodes=size,
                mass_error_s=mass_error, R100_nodes_5_10_mm=counts,
                inventory_delta_ml=(np.array(new_mat["volume_ml"]) - old_mat["inventory_ml"]).tolist())


def previous_basis(old, new, ready):
    src = load_entry(old["region"])
    basis = load_entry(old["basis"])
    region = load_entry(new["region"])
    require(old["region"]["sha"] == ready["files"]["support.mat"]
            and old["basis"]["sha"] == ready["files"]["basis.mat"], "доли V")
    g = src["G"].tocsr()
    require(np.all(np.diff(g.indptr) == 4), "узлы V")
    nodes = np.sort(src["nodes"].ravel()[g.indices.reshape(-1, 3, 4)], axis=2)
    require(np.all(nodes == nodes[:, :1]), "опора градиентов V")
    index = {tuple(v): i for i, v in enumerate(nodes[:, 0])}
    mapped = np.array([index.get(tuple(v), -1) for v in np.sort(region["elem"], axis=1)])
    i = np.flatnonzero(mapped >= 0)
    j = mapped[i]
    outside = np.setdiff1d(np.arange(len(nodes)), j)
    require(len(index) == len(nodes) and len(set(j)) == len(i)
            and np.array_equal(region["original"][i], src["original"][j])
            and np.max(abs(region["volume"].ravel()[i]-src["volume"].ravel()[j])) < 1e-10,
            "общие ячейки")
    def error(next_values, prior):
        require(not np.any(next_values[mapped < 0]) and not np.any(prior[outside]), "разность областей")
        return float(np.max(abs(next_values[i] - prior[j])))
    delta, volume = [], []
    for t, h in enumerate((0, -12, -6, 6, 12)):
        f = load_entry(new["step" + str(STEPS.index(h))])["counts"] / 4096
        if not t:
            zero = f
            require(error(zero - region["original"][:, None, :], basis["delta"]) == 0, "нулевые доли")
        # Обе схемы замещения в том же порядке, что у V. Изменение σ в См/м.
        sigma = (f - zero) @ (1 / np.array(RHO[4:]))
        delta.append(error(sigma, basis["probes"][:, t, :]))
        require(ready["qc"][t]["step"] == h, "порядок V")
        volume.append(float(abs(region["volume"].ravel() @ f[:, 0, 3] - ready["qc"][t]["ml"])))
    require(max(delta) < 1e-13 and max(volume) < 1e-8, "изменение опоры V")
    return dict(shared=len(j), only_V=len(outside), only_VI=len(mapped)-len(i),
                sigma_error_s_m=max(delta), volume_error_ml=max(volume))


def previous(ev, patches):
    refs = reference()
    results = {}
    for pilot in PILOTS[:2]:
        b = ev.batches[pilot]
        spec = (b["set_id"], b["anchor"], b["policy"])
        case = V_CASES[spec]
        r, _ = ev.expected(pilot)
        rr = int(b["anchor"][-1])
        plan, req, answer = historical(case, rr, b["policy"], r)
        files = req["files"]
        ready = read(Path(files["basis"]["path"]).parent / "ready.json", plan["bases"][str(rr)])
        source = read(VI / "size/private" / b["anchor"] / r["geometry"] / "geometry.json")
        proof = source["info"]
        require(ready["settings"]["inputs"] == {**proof["static"]["masks"],
                "H"+str(proof["phase"]["index"]): proof["phase"]["mask"]}, "маски V")
        require(files["mesh"]["sha"] == source["grids"]["2"]["mesh_sha"]
                and files["mesh"]["sha"] != r["files"]["mesh"]["sha"], "исходная и новая L2")
        pads = previous_pads(files, req["leads"], patches["U1"], r["files"])
        facts = previous_basis(files, r["files"], ready)
        checks(answer, len(r["leads"])*2)
        err = []
        for j, h in enumerate((-12, -6, 6, 12), 2):
            name = "V_" + str(j)
            condition, = [t for t in req["tests"] if t["name"] == name]
            require(condition["geometry"] == j and not any(condition["step"]), "возмущение V")
            entry, = [e for e in answer["rows"] if e["name"] == name]
            checks(entry, len(r["leads"])*2)
            for i, lead in enumerate(req["leads"]):
                record, = [d for d in refs[spec] if d["lead"] == lead and d["h_ml"] == abs(h)]
                value = 1000 * (entry["T"][2*i+1][2*i] - answer["T"][2*i+1][2*i])
                err.append(abs(value-record["minus_mohm" if h < 0 else "plus_mohm"]))
        require(max(err) < 1e-8, "ответ V и таблица V")
        results[case] = dict(**facts, **pads, readings=len(err),
                             error_mohm=max(err), old_nodes=req["nodes"], new_nodes=r["nodes"])
    return results


def main():
    registry()
    ev = Evidence()
    patches, bottom = patch_source()
    grids = {}
    for key in ev.tickets:
        request, steps = ev.expected(key)
        g = request["files"]["mesh"]["sha"]
        grids.setdefault(g, {})[request["anchor"], request["points"]] = request, steps
    result = dict(status=STATUS, V=previous(ev, patches), tickets=len(ev.tickets), pads={}, geometry=[])
    result["prepared"] = {}
    from evidence import RUNS
    for f in RUNS.glob("*/verified.json"):
        proof = read(f)
        require(proof["version"] == f.parent.name and sha(f.parent / "scope.json") == f.parent.name
                and proof["packets"].keys() == ev.tickets.keys(), "версия подготовки")
        for key, record in proof["packets"].items():
            request, steps = ev.expected(key)
            require(record == dict(input=digest(request), steps=digest(steps)), "запрос и шаги")
        result["prepared"][f.parent.name] = dict(count=len(proof["packets"]), sha=sha(f))
    for g, combos in grids.items():
        req, _ = next(iter(combos.values()))
        nodes = loadmat(req["files"]["mesh"]["path"], variable_names=["nodes_mm"])["nodes_mm"]
        require(nodes.shape == (req["nodes"], 3), "размер сетки")
        for (a, q), (r, steps) in combos.items():
            src = read(VI / "size/private" / a / r["geometry"] / "geometry.json")
            phase = src["info"]["phase"]
            require([phase.get(k) for k in ("index", "pct", "interval")] == ANCHORS[a]
                    and phase["status"] == ("static_only" if a == "U3_static" else "pending_manual_review"),
                    "фаза")
            result["geometry"].append(dict(anchor=a, points=q, mesh=g, **geometry(r, steps, nodes)))
        for k in PILOTS:
            r, _ = ev.expected(k)
            if r["files"]["mesh"]["sha"] == g:
                result["pads"][k] = contact_check(k, r, nodes, patches, bottom)
    require(len(grids) == 7 and len(result["geometry"]) == 24 and len(result["pads"]) == len(PILOTS),
            "полнота")
    result["programs"] = {name: sha(HERE / name) for name in ("audit_inputs.py", "evidence.py", "postcheck.py")}
    result["registry"] = sha(VI / "private/checked.json")
    (HERE / "private").mkdir(exist_ok=True)
    (HERE / "private" / ("audit-" + digest(result) + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("Реестр", len(ev.tickets), "сетки", len(grids), "варианты", len(result["geometry"]))
    print("V", result["V"])
    print("Площадки", sum(p["count"] for p in result["pads"].values()),
          "макс. разность центра, мм", max(p["centre_error"] for p in result["pads"].values()))
    print("Макс. разность объёмов, мл", max(d["error_ml"] for d in result["geometry"]))


if __name__ == "__main__":
    main()
