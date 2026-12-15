"""L0 reference controls. Produce additive sparse corrections, no field calculations."""
from basis import (HERE, OUT, SUBJECTS, PINS, II, queue, np, loadmat, sha, read, require,
                   root_job, verify_files, read_l0, volumes, totals, stiffness, zero,
                   emit, check_marker, memory, room, pinned_code)


def corrections(arms, material):
    require(material in ("soft", "mixed10") and len(arms) == 3, "L0 control")
    d = [zero(arms[0].shape[0])] * 11
    if material == "mixed10":
        d[:3] = [-.1 * k for k in arms]
        d[10] = .1 * (arms[0] + arms[1] + arms[2])
    return d


def request(s, job, material):
    return dict(subject=s, level=0, shape="reference", material=material, variant="fresh",
                geometry_sha="L0", mesh_sha=job["mesh_sha"], base_sha=job["parts_sha"],
                zones_sha=job["zones_sha"], fraction_source=job["frac_sha"], units="m",
                series_ii=II, code_sha=sha(__file__), basis_sha=sha(HERE / "basis.py"))


def compute(task, work, tick):
    s = task["subject"]
    job = root_job(s)
    verify_files(job, ["mesh", "parts", "frac", "zones"])
    mesh = loadmat(job["mesh"], variable_names=["nodes_mm", "elems"])
    x, e = mesh["nodes_mm"], mesh["elems"] - 1
    v = volumes(x, e)
    z = loadmat(job["zones"], variable_names=["zone"])["zone"].ravel()
    f = loadmat(job["frac"], variable_names=["fractions"])["fractions"]
    ref = totals(v, z, f)
    del f
    base = read_l0(job) + [zero(len(x))]*2
    arms = []
    for k in range(3):
        cells = e[z == k+1]
        a = stiffness(x, cells, np.ones(len(cells)))
        require(np.max(np.abs((a - base[k]).data), initial=0) < 1e-12, "L0 arm partition")
        arms.append(a)
    results = {}
    for material in ("soft", "mixed10"):
        d = corrections(arms, material)
        expected = ref.copy()
        if material == "mixed10":
            expected[:3] *= .9
            expected[10] = v[(z >= 1) & (z <= 3)].sum() * .1
        np.testing.assert_allclose(expected.sum(), v.sum(), rtol=1e-10, atol=1e-10)
        results[material] = emit(OUT / task["id"], work, request(s, job, material), base, d, x, expected)
    memory()
    return results


def accept(task, result):
    s = task["subject"]
    job = root_job(s)
    for m in ("soft", "mixed10"):
        path = OUT / task["id"] / f"reference_{m}_fresh.mat"
        r = read(path.with_suffix(".json"))
        require(result[m] == r, "L0 record")
        check_marker(r, request(s, job, m), path)
        expected = [] if m == "soft" else [1,2,3,11]
        require([i for i,n in enumerate(r["qc"]["delta_nonzeros"], 1) if n] == expected, "L0 changes")


def main():
    pinned_code()
    tasks = [dict(id=s+"_L0", subject=s, mesh=root_job(s)["mesh_sha"]) for s in SUBJECTS]
    plan = dict(tasks=tasks, code=sha(__file__), basis=sha(HERE / "basis.py"), pins=PINS)
    out, state = queue.execute(OUT / "queue_l0", plan, compute, accept, resource=room)
    print(out.name, state, flush=True)
    for name in state:
        if state[name] == "rejected":
            print(name, read(out / name / "rejected.json"), flush=True)
    require(set(state.values()) == {"ok"}, "incomplete L0")


if __name__ == "__main__":
    main()
