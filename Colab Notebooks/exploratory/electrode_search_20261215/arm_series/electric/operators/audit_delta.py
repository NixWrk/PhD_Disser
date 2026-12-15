"""Read the committed local packages, verify binding and recompute nodal diagonals."""
import argparse
import gc
import sys
import basis as b
from basis import (np, sha, pinned, require, read, encode, digest, queue, loadmat, OUT, HERE,
                   SUBJECTS, FIXED, VARIANTS, MATERIALS, GEOMETRY, check_marker, memory)
import assemble
import l0
import levels
import diagonal
from prepare import csv_bytes

L0_PLAN = "c55a5dab57b18ed102bcce8d4081968e86c4ac6fc7d15c58ffea7b83bf3c8ebb"
VOLUMES = "629d4322f34e972964e56638bfbb73f6cbc22bbda54381c77e8289c2600c959d"


def verified_payload(folder, task):
    src = folder / task["id"]
    row = read(src / "accepted.json")
    require(row["version"] == folder.name and row["id"] == task["id"]
            and row["sha256"] == digest(encode(row["payload"])), "queue seal")
    require(not (src / "rejected.json").exists(), "rejected group")
    require(len([p for p in src.glob("try*/checked.json") if read(p) == row]) == 1, "checked row")
    return row["payload"]


def accepted():
    b.pinned_code()
    folder = OUT / "queue_l0" / L0_PLAN
    root = pinned(folder / "plan.json", L0_PLAN)
    require(root["pins"] == b.PINS and root["code"] == sha(l0.__file__)
            and root["basis"] == sha(b.__file__), "L0 plan")
    for task in root["tasks"]:
        l0.accept(task, verified_payload(folder, task))
    inputs = levels.plan_inputs()
    jobs = assemble.plan(inputs)
    tag = queue.validate_plan(jobs)
    fine = OUT / "queue_fine" / tag
    require(pinned(fine / "plan.json", tag) == jobs, "fine plan")
    for task in jobs["tasks"]:
        assemble.accept(task, verified_payload(fine, task), inputs)
    return inputs, tag


def check_catalog():
    # Invoke the read-only binder only. No registrations, writes, status checks or launcher.
    sys.path.insert(0, str(HERE.parent))
    import catalog3 as catalog
    require(catalog.II == b.II, "series II release")
    sources, _ = catalog.two.load_inputs()
    geo = {}
    for s in SUBJECTS:
        job = b.root_job(s)
        b.verify_files(job, ["mesh","parts","zones"])
        files = {k:dict(path=job[k], sha=job[k+"_sha"]) for k in ("mesh","parts","zones")}
        sources[s+"_L0_fresh"] = dict(files=files)
        geo[s+"_L0_reference"] = dict(nodes=files["mesh"], geometry_sha="L0")
        for l in (1,2):
            key = f"{s}_L{l}"
            for form in FIXED:
                stamp = levels.geometry_stamp(s,l,form,sources[key+"_fresh"]["files"]["mesh"]["sha"])
                path = GEOMETRY / key / (form+".mat")
                geo[key+"_"+form] = dict(nodes=dict(path=str(path),sha=stamp["nodes_sha"]),
                                          geometry_sha=stamp["sha"])
    bound = set()
    for s in SUBJECTS:
        for l in (0,1,2):
            for shape in FIXED if l else ["reference"]:
                for mode in VARIANTS if l else ["fresh"]:
                    for material in MATERIALS if l else ["soft","mixed10"]:
                        key = catalog.batch_id(s,l,mode,shape,material)
                        case = dict(id=key,subject=s,level=l,shape=shape,variant=mode,material=material)
                        entry, stamps = catalog.bind(case,sources,geo)
                        require(entry["files"]["delta"]["sha"] == stamps["files"]["delta"], "bind")
                        bound.add(key)
    require(len(bound) == 244, "catalogue coverage")
    print("catalog3.bind",len(bound),flush=True)


def check_one(s, level, inputs, source_totals):
    require(not b.room(OUT), "resource reserve")
    key = f"{s}_L{level}"
    job = b.root_job(s)
    if level:
        path = levels.MESH / key / "mesh.mat"
        expected = inputs[key+"_fresh"]["files"]["mesh"]
    else:
        path = b.Path(job["mesh"])
        expected = job["mesh_sha"]
    require(sha(path) == expected, "mesh SHA")
    mesh = loadmat(path, variable_names=["nodes_mm","elems","parent"])
    x0, e = mesh["nodes_mm"], mesh["elems"] - 1
    z0 = loadmat(job["zones"],variable_names=["zone"])["zone"].ravel()
    ids = np.flatnonzero(levels.union(s,z0)[mesh["parent"].ravel()-1]) if level else np.flatnonzero(
        np.isin(z0, (1,2,3)))
    cells = e[ids]
    z = z0[mesh["parent"].ravel()[ids]-1] if level else z0[ids]
    old = diagonal.nodal_energy(x0,cells)
    results, changes = [], []
    for shape in FIXED if level else ["reference"]:
        if level:
            g = levels.geometry_stamp(s,level,shape,expected)
            geo = levels.geometry(s,level,shape,g)
            np.testing.assert_array_equal(geo["ids"], ids)
            np.testing.assert_array_equal(geo["zones"], z)
        else:
            geo = dict(x=x0, bone=np.zeros(len(ids)), fat=np.zeros(len(ids)))
        x = geo["x"]
        current = diagonal.nodal_energy(x,cells)
        full = (not level or shape == "junction")
        if full:
            old_blocks = diagonal.gram_blocks(x0,cells)
            new_blocks = diagonal.gram_blocks(x,cells) if level else old_blocks
        v = b.volumes(x,cells)
        if level:
            record = dict(subject=s,level=level,shape=shape,elements=len(ids))
            for tissue in ("bone","fat"):
                diff = geo[tissue]-geo[tissue+"_inherit"]
                record[tissue+"_cells"] = int(np.count_nonzero(abs(diff)>1e-12))
                record[tissue+"_delta_ml"] = float(v @ diff)
                record[tissue+"_redistributed_ml"] = .5 * float(v @ abs(diff))
                require(abs(record[tissue+"_delta_ml"]) < 1e-7, "mask volume mismatch")
            changes.append(record)
        for variant in VARIANTS if level else ["fresh"]:
            suffix = "" if variant == "fresh" else "_inherit"
            for material in MATERIALS if level else ["soft","mixed10"]:
                stem = shape+"_"+material+"_"+variant
                path = OUT / key / (stem+".mat")
                marker = read(path.with_suffix(".json"))
                inv = np.array(marker["inventory_ml"])
                r = source_totals[s,shape,material]
                # The reference volume table has been rounded to twelve significant figures.
                ref = [float(r[k]) for k in ("soft_ml","bone_ml","fat_ml")]
                err = float(np.max(abs(np.array([inv[:3].sum(), *inv[9:]]) - ref)))
                require(err < 1e-7, "arm composition reference")
                delta = b.load_delta(path)
                qc = marker["qc"]
                require([d.nnz for d in delta] == qc["delta_nonzeros"], "changed matrix pattern")
                worst = diagonal.compare(x,cells,z,old,current,material,geo["bone"+suffix],
                                         geo["fat"+suffix],delta)
                full_error = ""
                if full and material == ("both" if level else "mixed10"):
                    full_error = diagonal.full_error(x,cells,z,old_blocks,new_blocks,material,
                                                     geo["bone"+suffix],geo["fat"+suffix],delta)
                del delta
                results.append(dict(subject=s,level=level,shape=shape,material=material,variant=variant,
                                    nodes=len(x),matrices=len(qc["delta_nonzeros"]),
                                    active_delta=sum(int(n>0) for n in qc["delta_nonzeros"]),
                                    file_bytes=path.stat().st_size, asymmetry_m=qc["asymmetry"],
                                    row_sum_m=qc["row_sum"], delta_asymmetry_m=qc["delta_asymmetry"],
                                    delta_row_sum_m=qc["delta_row_sum"],moment_error_ml=qc["moment_error_ml"],
                                    diagonal_error_m=worst,all_entries_error_m=full_error,composition_error_ml=err))
        print("checked",key,shape,len(results),memory(),"MiB",flush=True)
    require(len(list((OUT / key).glob("*.mat"))) == len(results)
            and len(list((OUT/key).glob("*.json"))) == len(results), "unexpected inventory")
    return results, changes


def table(name, rows, emit):
    path = HERE / name
    raw = csv_bytes(rows)
    if emit and not path.exists():
        b.write(path,raw)
    require(b.data.normalized(path) == raw, "different table " + name)


def main(emit=False, bind=False):
    inputs, version = accepted()
    print("queue",version,flush=True)
    if bind:
        check_catalog()
    totals = HERE.parents[1] / "tables/volumes.csv"
    require(sha(totals) == VOLUMES, "composition source changed")
    source_totals = {(r["subject"],r["shape"],r["material"]):r for r in b.data.table(totals)}
    require(len(source_totals) == 60, "composition rows")
    checks, differences = [], []
    for l in (0,1,2):
        for s in SUBJECTS:
            rows, comp = check_one(s,l,inputs,source_totals)
            checks.extend(rows)
            differences.extend(comp)
            gc.collect()
    require(len(checks) == 244 and len(differences) == 24, "coverage")
    require(sum(r["all_entries_error_m"] != "" for r in checks) == 10, "full checks")
    table("operators.csv",checks,emit)
    table("redistribution.csv",differences,emit)
    print("checked",len(checks),"packages",sum(r["matrices"] for r in checks),"matrices",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--emit", action="store_true", help="create missing tables")
    cli.add_argument("--bind", action="store_true", help="also verify the external binder")
    p = cli.parse_args()
    main(p.emit, p.bind)
