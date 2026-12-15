"""Build the nine unweighted P1 parts only, using the existing assembly kernel."""
import importlib.util
import grids as g
from grids import OUT, folder, loadmat, np, read, require, sha, volumes, queue

VARIANTS = ("fresh", "inherit")
KERNEL = g.ES / "paired/operators.py"


def save_parts(path, data):
    # Set a deterministic description before paired.build computes the first SHA.
    with path.open("wb") as stream:
        g.savemat(stream, data)
        stream.seek(0)
        stream.write(b"MATLAB 5.0 MAT-file, ES series II P1".ljust(116))
        stream.flush()
        g.os.fsync(stream.fileno())


def checked_parent_map(recover, case, mesh):
    s = case["subject"]
    new_l1 = folder(s, 1)
    require(new_l1.resolve().parent == OUT.resolve() and
            new_l1.resolve() != (g.base.WORK / new_l1.name).resolve(), "legacy L1")
    info = read(new_l1 / "ready.json")
    require(info["sha"] == case["previous_sha"] == sha(new_l1 / "mesh.mat"),
            "wrong L1 provenance")
    previous, ids = recover(case, mesh)
    np.testing.assert_array_equal(ids, mesh["immediate_parent"].ravel() - 1)
    np.testing.assert_array_equal(previous["face_id"].ravel()[mesh["immediate_face"].ravel()-1],
                                  mesh["face_id"].ravel())
    return previous, ids


def assembly():
    # Bind the original paired functions to an isolated module. No writes in paired.
    spec = importlib.util.spec_from_file_location("series_ii_operators", KERNEL)
    op = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(op)
    op.WORK = OUT
    op.savemat = save_parts
    recover = op.parent_map

    def checked(case, mesh):
        require(recover.__globals__["WORK"] == OUT, "L1 directory")
        return checked_parent_map(recover, case, mesh)

    op.parent_map = checked
    return op


def inventory(v, fractions, zone):
    require(fractions.shape == (len(v), 5) and np.all(fractions >= 0) and
            np.all(fractions.sum(1) == 1) and np.all(np.isin(zone, range(5))), "partition")
    require(np.all(fractions[np.isin(zone, (1, 2, 3)), 0] == 1), "arm extension")
    soft = np.bincount(zone, weights=v*fractions[:, 0], minlength=5)
    result = np.r_[soft[[1, 2, 3, 4, 0]], v @ fractions[:, 1:]] / 1000
    np.testing.assert_allclose(result.sum(), v.sum()/1000, rtol=1e-10, atol=1e-10)
    return result


def compare(case):
    job = case["job"]
    mesh = loadmat(case["path"])
    x, e = mesh["nodes_mm"], mesh["elems"] - 1
    root = mesh["parent"].ravel() - 1
    parent = mesh["immediate_parent"].ravel() - 1
    v = volumes(x, e)
    require(np.min(v) > 0, "element volume")
    zone = loadmat(job["zones"], variable_names=["zone"])["zone"].ravel()
    f0 = loadmat(job["frac"], variable_names=["fractions"])["fractions"]
    fresh = f0[root]
    ix = mesh["changed"].ravel() - 1
    fresh[ix] = mesh["frac"]
    if case["level"] == 2:
        path = folder(case["subject"], 1) / "mesh.mat"
        require(sha(path) == case["previous_sha"], "missing L1")
        prior = loadmat(path)
        root_pre = prior["parent"].ravel() - 1
        f_pre = f0[root_pre]
        f_pre[prior["changed"].ravel() - 1] = prior["frac"]
        np.testing.assert_array_equal(root_pre[parent], root)
    else:
        prior = loadmat(job["mesh"])
        root_pre = np.arange(len(f0))
        f_pre = f0
        np.testing.assert_array_equal(root, parent)
        np.testing.assert_array_equal(mesh["face_id"], mesh["immediate_face"])
    x0, e0 = prior["nodes_mm"], prior["elems"] - 1
    before = inventory(volumes(x0, e0), f_pre, zone[root_pre])
    inherit = f_pre[parent]
    inherited = inventory(v, inherit, zone[root])
    new = inventory(v, fresh, zone[root])
    np.testing.assert_allclose(inherited, before, rtol=1e-10, atol=1e-10)
    split = np.any(e != e0[parent], axis=1)
    differs = np.any(fresh != inherit, axis=1)
    require(not np.any(differs & ~split), "unchanged cell composition")
    return x, dict(fresh=new.tolist(), inherit=inherited.tolist(), previous=before.tolist(),
                   delta_ml=(new - inherited).tolist(), changed_fractions=int(differs.sum()),
                   split=int(split.sum()), inherited_error_ml=float(np.max(abs(inherited - before))))


def audit(path, x, expected):
    """For P1 on linear coordinates, X.T K X equals the weighted volume times I."""
    matrices = loadmat(path)
    require(set(k for k in matrices if not k.startswith("__")) == {f"k{k}" for k in range(1,10)},
            "part names")
    xyz = (x - x.mean(0)) * .001
    maximum = symmetry = null = 0.
    counts = []
    for k, ml in enumerate(expected, 1):
        a = matrices[f"k{k}"].tocsc()
        require(a.shape == (len(x), len(x)) and a.nnz > 0 and np.isfinite(a.data).all(), "P1 matrix")
        counts.append(int(a.nnz))
        symmetry = max(symmetry, float(np.max(np.abs((a-a.T).data), initial=0)))
        null = max(null, float(np.max(abs(a @ np.ones(len(x))))))
        moment = (xyz.T @ (a @ xyz)) * 1e6
        maximum = max(maximum, float(np.max(abs(moment - np.eye(3)*ml))))
    require(symmetry < 1e-10 and null < 1e-10, "symmetry or row sums")
    require(maximum < 1e-6, "P1 volume mismatch (ml): " + str(maximum))
    return dict(nonzeros=counts, asymmetry=symmetry, row_sum=null, moment_error_ml=maximum)


def validate(case, variant, marker, path):
    job = case["job"]
    require(marker["sha"] == sha(path) and marker["mesh"] == case["mesh_sha"]
            and marker["variant"] == variant and marker["units"] == "m"
            and marker["zone"] == job["zones_sha"] and marker["fraction_source"] == job["frac_sha"]
            and marker["n_nodes"] == case["nodes"] and marker["n_elements"] == case["elements"],
            "operator identity")


def context(task):
    s, level = task["subject"], task["level"]
    target = folder(s, level)
    info = read(target / "ready.json")
    g.verify(s, level, info)
    require(task["mesh"] == info["sha"], "mesh version")
    job = g.sources(s)[0]
    return target, dict(subject=s, level=level, job=job, path=str(target / "mesh.mat"),
                        mesh_sha=info["sha"], previous_sha=info["previous_sha"],
                        nodes=info["nodes"], elements=info["elements"])


def prepare(task, work, tick):
    target, case = context(task)
    x, amounts = compare(case)
    print(target.name, "fractions", amounts["changed_fractions"], "different", flush=True)
    op = assembly()
    markers = {}
    for mode in VARIANTS:
        require(not g.room(OUT), "resource check")
        dest = target / f"parts_{mode}.mat"
        marker = dest.with_suffix(".json")
        if marker.is_file():
            info = read(marker)
            path = dest
            require(info["previous_sha"] == case["previous_sha"], "parent version")
        else:
            path = op.build(work, case, mode)
            info = read(path.with_suffix(".json"))
            info.update(previous_sha=case["previous_sha"],
                        paired_kernel=sha(KERNEL), code_sha=sha(__file__))
        validate(case, mode, info, path)
        require(info["paired_kernel"] == sha(KERNEL), "paired code version")
        qc = audit(path, x, amounts[mode])
        info.update(qc=qc, inventory_ml=amounts[mode])
        if path != dest:
            g.publish(path, dest)
        queue.write(marker, queue.encode(info))
        markers[mode] = info
        print(target.name, mode, "READY", qc["moment_error_ml"], flush=True)
    return dict(markers=markers, amounts=amounts)


def accept(task, result):
    target, case = context(task)
    for mode in VARIANTS:
        path = target / f"parts_{mode}.mat"
        info = read(path.with_suffix(".json"))
        require(result["markers"][mode] == info, "changed metadata")
        validate(case, mode, info, path)
        qc = info["qc"]
        require(qc["row_sum"] < 1e-10 and qc["asymmetry"] < 1e-10 and
                qc["moment_error_ml"] < 1e-6 and len(qc["nonzeros"]) == 9, "QC")


def main():
    tasks = [dict(id=folder(s, l).name, subject=s, level=l,
                  mesh=read(folder(s, l) / "ready.json")["sha"]) for s, l in g.LEVELS]
    plan = dict(tasks=tasks, code=sha(__file__), mesh_code=sha(g.__file__), kernel=sha(KERNEL),
                stiffness=sha(g.ES / "paired/arms.py"), zones=g.series.ZONES)
    out, state = queue.execute(OUT / "queue_parts", plan, prepare, accept, resource=g.room)
    print(state, flush=True)
    for k, v in state.items():
        if v == "rejected":
            print(k, read(out / k / "rejected.json"), flush=True)
    require(all(v == "ok" for v in state.values()), "incomplete operators")
    return [read(out / task["id"] / "accepted.json")["payload"] for task in tasks]


if __name__ == "__main__":
    main()
