"""Prepare the three-montage BMSTU pilot on the frozen November mesh."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.io import loadmat, savemat
from scipy.stats import qmc
import torch

ROOT = Path(__file__).resolve().parents[3]
PIPE = ROOT / "MATLAB_TRKG4_real_subjects"
SOURCE = PIPE / "output/exploratory/bmstu_apparent_20261107"
WORK = PIPE / "output/exploratory/bmstu_five_tissue_pilot_20261110"
sys.path.insert(0, str(ROOT / "tools"))
import ct_fem_core as core


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def keys(tets):
    return np.ascontiguousarray(np.sort(tets, axis=1)).view(
        np.dtype([(str(i), "<i4") for i in range(4)])
    ).reshape(-1)


def sample_gpu(vertices, labels, bary, device_index):
    """Apply the canonical voxel rounding and nested Sobol counts on one GPU."""
    start = perf_counter()
    with torch.cuda.device(device_index), torch.inference_mode():
        device = torch.device(f"cuda:{device_index}")
        shape = torch.tensor(labels.shape, device=device)
        stride = torch.tensor([labels.shape[1] * labels.shape[2], labels.shape[2], 1], device=device)
        flat = torch.as_tensor(np.ascontiguousarray(labels).reshape(-1), device=device)
        weights = torch.as_tensor(bary, device=device)
        all_vertices = torch.as_tensor(vertices, device=device)
        fractions = {q: [] for q in core.POINTS}
        outside = {q: [] for q in core.POINTS}
        for batch in all_vertices.split(384):
            ijk = torch.floor(weights @ batch + 0.5).to(torch.int64)
            valid = ((ijk >= 0) & (ijk < shape)).all(dim=-1)
            addresses = (ijk * stride).sum(dim=-1).masked_fill_(~valid, 0)
            sample = flat[addresses].masked_fill_(~valid, 0)
            for q in core.POINTS:
                bins = torch.stack([(sample[:, :q] == k).sum(dim=1) for k in range(5)], dim=1)
                fractions[q].append(bins.cpu().numpy() / q)
                outside[q].append((~valid[:, :q]).sum(dim=1).cpu().numpy() / q)
        torch.cuda.synchronize(device)
        return (
            {q: np.concatenate(fractions[q]) for q in core.POINTS},
            {q: np.concatenate(outside[q]) for q in core.POINTS},
            dict(device=torch.cuda.get_device_name(device), elements=len(vertices),
                 seconds=perf_counter()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated(device)),
        )


def main(*, subject_alias="nik", geometry_path=None, reference_path=None, work=WORK):
    start = perf_counter()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    assert not any(work.iterdir()), "Preparation requires an empty output directory"
    geometry = Path(geometry_path) if geometry_path is not None else SOURCE / "nik_levels2/geometry.local.json"
    reference = Path(reference_path) if reference_path is not None else SOURCE / "nik_fem_final/results.local.json"
    g, ref = read(geometry), read(reference)
    assert g["subject_alias"] == ref["subject_alias"] == subject_alias
    assert core.sha(g["mesh_path"]) == g["mesh_sha256"] == ref["identity"]["mesh_sha256"]
    assert core.sha(g["parent_mesh"]) == g["parent_mesh_sha256"]
    assert core.sha(g["parent_configuration_path"]) == g["parent_configuration_sha256"]
    assert g["placement"] == ref["placement"]
    assert torch.cuda.device_count() >= 2
    c = read(g["parent_configuration_path"])
    parent_path = Path(g["parent_mesh"])
    material_manifest = read(parent_path.parent / "preparation.local.json")
    for q in core.POINTS:
        path = parent_path.parent / f"fractions_q{q}.mat"
        assert core.sha(path) == material_manifest["products"][path.name]
    for name in ("ct",):
        path = Path(c["inputs"][name]).resolve()
        assert core.sha(path) == material_manifest["sources"][str(path)]
    for filename in c["inputs"]["masks"].values():
        path = Path(filename).resolve()
        assert core.sha(path) == material_manifest["sources"][str(path)]
    old = loadmat(parent_path, variable_names=["nodes_mm", "elems"])
    mesh = loadmat(g["mesh_path"], variable_names=["nodes_mm", "elems"])
    nodes, tets = mesh["nodes_mm"], mesh["elems"].astype(np.int32)-1
    assert np.array_equal(nodes[:len(old["nodes_mm"])], old["nodes_mm"])
    original_tets = old["elems"].astype(np.int32)-1
    candidates = np.flatnonzero(tets.max(axis=1) < len(old["nodes_mm"]))
    _, old_indices, candidate_indices = np.intersect1d(
        keys(original_tets), keys(tets[candidates]), assume_unique=True, return_indices=True
    )
    same = candidates[candidate_indices]
    assert len(same) == len(candidates)
    assert np.array_equal(original_tets[old_indices], tets[same])
    keep = np.zeros(len(tets), bool)
    keep[same] = True
    changed = np.flatnonzero(~keep)
    ct, hu, masks, labels, _ = core.load_inputs(c)
    del hu, masks, old, original_tets
    vox = core.lps_to_voxel(nodes, ct.affine)
    vertices = vox[tets[changed]]
    low = np.floor(vertices.min(1)+.5).astype(np.int32)-1
    high = np.floor(vertices.max(1)+.5).astype(np.int32)+1
    classes = core.kernels()["uniform_boxes"](labels, low, high)
    shape = np.array(labels.shape)
    inside = np.all((low >= 0) & (high < shape), axis=1)
    outside = np.any((high < 0) | (low >= shape), axis=1)
    sample = np.flatnonzero((classes < 0) | (~inside & ~outside))
    cuts = np.sort(qmc.Sobol(3, scramble=True, seed=core.SEED).random_base2(12), axis=1)
    bary = np.diff(np.c_[np.zeros(len(cuts)), cuts, np.ones(len(cuts))], axis=1)
    print(f"Reuse {len(same)}; certify {len(changed)-len(sample)}; GPU sampling {len(sample)}", flush=True)
    # Equal work per GPU gives a direct throughput comparison on the same algorithm.
    start_gpu = perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda x: sample_gpu(vertices[x[1]], labels, bary, x[0]),
                                enumerate(np.array_split(sample, 2))))
    gpu_seconds = perf_counter()-start_gpu
    print(f"GPU sampling wall {gpu_seconds:.2f} s", flush=True)
    gpu_f = {q: np.concatenate([x[0][q] for x in results]) for q in core.POINTS}
    gpu_o = {q: np.concatenate([x[1][q] for x in results]) for q in core.POINTS}
    check = np.linspace(0, len(sample)-1, 512, dtype=int)
    check_f, check_o, _ = core.integrate_materials(nodes, tets[changed[sample[check]]], labels, ct.affine)
    for q in core.POINTS:
        assert np.array_equal(check_f[q], gpu_f[q][check]), f"GPU/CPU fraction mismatch q={q}"
        assert np.array_equal(check_o[q], gpu_o[q][check]), f"GPU/CPU CT coverage mismatch q={q}"
    volume = core.kernels()["volumes"](nodes, tets)
    inventories = {}
    for q in core.POINTS:
        source_fraction = parent_path.parent / f"fractions_q{q}.mat"
        parent_f = loadmat(source_fraction)
        f = np.empty((len(tets), 5))
        o = np.empty(len(tets))
        f[same] = parent_f["fractions"][old_indices]
        o[same] = parent_f["outside_ct_fraction"].ravel()[old_indices]
        f[changed] = np.eye(5)[np.maximum(classes, 0)]
        o[changed] = outside
        f[changed[sample]] = gpu_f[q]
        o[changed[sample]] = gpu_o[q]
        assert np.all(f >= 0) and np.array_equal(f.sum(1), np.ones(len(f)))
        assert np.isfinite(o).all() and np.all((o >= 0) & (o <= 1))
        savemat(work / f"fractions_q{q}.mat", dict(fractions=f, outside_ct_fraction=o))
        inventories[str(q)] = (volume @ f / 1000).tolist()
    refs = [
        (50000, 2.84229947307531, 9.74127148952717, 48.4451260579635, 5.11678442048387, 23.1086075206695),
        (100000, 2.76358599815597, 9.31525292470551, 48.09767352557847, 4.64880905754772, 23.040605218284004),
    ]
    scenarios = []
    for freq, soft, lung, bone, myocardium, fat in refs:
        for scenario, heart in [("blood_proxy", 1.35), ("myocardium_proxy", myocardium)]:
            scenarios.append(dict(frequency_hz=freq, heart_scenario=scenario,
                                  rho=[soft, lung, bone, heart, fat]))
    core.write_new(work / "plan.local.json", dict(
        subject_alias=subject_alias,
        geometry_path=str(geometry), geometry_sha256=core.sha(geometry),
        reference_path=str(reference), reference_sha256=core.sha(reference), sizes_mm=[50,110,140],
        material_order=core.MATERIALS, scenarios=scenarios, heart_fractional_steps=[-.10,-.01,.01,.10],
        fractions_sha256={str(q): core.sha(work / f"fractions_q{q}.mat") for q in core.POINTS},
        changed_count=len(changed), reused_count=len(same), sampled_count=len(sample),
        volume_ml_by_rule=inventories, cpu_check_elements=len(check),
        gpu_workers=[x[2] for x in results], gpu_sampling_wall_s=gpu_seconds,
        preparation_wall_s=perf_counter()-start,
    ))
    print("Material preparation complete", flush=True)


if __name__ == "__main__":
    main()
