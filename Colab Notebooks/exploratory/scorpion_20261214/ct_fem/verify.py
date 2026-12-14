"""Read local Scorpion CT geometry only. No project imports, inference, solver or writes by default."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform

import nibabel as nib
import numpy as np
import scipy
from scipy.io import loadmat
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REG = ROOT / "configs/scorpion_canonical_stl.json"
EXP = ROOT / "Experiments/scorpion_20261022/derived/exploratory"
SMART = EXP / "fem_smart_20261026"
TOOLS = ROOT / "MATLAB_TRKG4_real_subjects"
ORDER = ["soft_background", "lung", "bone", "heart", "fat"]
RESULT = HERE / "result.json"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def local(path, *roots):
    p = (ROOT / path).resolve()
    require(any(p.is_relative_to(r) for r in roots), "unexpected source directory")
    return p


def check_mask(path, ct):
    image = nib.load(path)
    require(image.shape == ct.shape and image.header.get_xyzt_units()[0] == "mm"
            and np.array_equal(image.affine, ct.affine), "mask grid")
    x = np.asanyarray(image.dataobj)
    require(np.all((x == 0) | (x == 1)) and x.any(), "binary mask")
    return x.astype(bool)


def anatomy(row, pipeline, inventory, prep):
    manifest = local(row["source_passport"], EXP)
    require(sha(manifest) == row["source_passport_sha256"], "STL manifest")
    z = read(manifest)
    require(z["subject_alias"] == row["subject_alias"] and z["segmentation_version"] == "2.18.0"
            and z["schema"] == "ct_totalsegmentator_STL_v1" and not z["independent_anatomical_validation"],
            "STL version")
    inputs = inventory["identity"]["inputs"]
    for path, digest in inputs.items():
        require(sha(local(path, EXP, TOOLS / "output")) == digest, "material inputs")
    by_hash = {h: f for f, h in z["sources"].items()}
    ct_path = local(by_hash[z["ct_sha256"]], EXP, TOOLS / "output")
    require(z["ct_sha256"] in inputs.values() and sha(ct_path) == z["ct_sha256"], "CT identity")
    ct = nib.load(ct_path)
    voxel = abs(np.linalg.det(ct.affine[:3, :3]))
    require(len(ct.shape) == 3 and voxel > 0 and np.isfinite(ct.affine).all()
            and ct.header.get_xyzt_units()[0] == "mm" and np.isfinite(np.asanyarray(ct.dataobj)).all(),
            "CT grid and values")
    domain = check_mask(pipeline / "computational_body_mask.nii.gz", ct)
    body_qc = read(pipeline / "body_STL_QC.local.json")
    native_path = pipeline / "segmentation/body.nii.gz"
    require(sha(native_path) == body_qc["body_mask_sha256"], "FEM body source")
    native = check_mask(native_path, ct)
    union = native.copy()
    labels = np.zeros(ct.shape, np.uint8)
    hits = np.zeros_like(labels)
    counts, excluded, triangles = {}, {}, 0
    for name in ["body", *ORDER[:0:-1]]:
        spec = z["products"][name]
        mask_path = local(by_hash[spec["mask_sha256"]], EXP, TOOLS / "output")
        require(sha(mask_path) == spec["mask_sha256"], "native mask hash")
        mask = check_mask(mask_path, ct)
        n = int(mask.sum())
        require(n == spec["mask_voxels"] and math.isclose(n * voxel / 1000, spec["mask_volume_ml"],
                                                          rel_tol=1e-6), "mask volume")
        stl = local(row["directory"], EXP) / (name + ".stl")
        entry = row["files"][stl.name]
        require(sha(stl) == entry["sha256"] == spec["STL_sha256"] and spec["coordinates"] == "LPS"
                and spec["units"] == "mm" and spec["surface_level"] == 0.49
                and spec["watertight"] and spec["winding_consistent"], "STL identity or passport QC")
        with stl.open("rb") as f:
            f.seek(80)
            faces = int.from_bytes(f.read(4), "little")
        require(faces == spec["triangles"] and 84 + 50 * faces == stl.stat().st_size == entry["bytes"],
                "binary STL")
        triangles += faces
        counts[name] = n
        if name == "body":
            body_diff = int(np.count_nonzero(mask ^ native))
            continue
        union |= mask
        target = pipeline / (name + "_within_domain.nii.gz")
        require(inputs[str(target)] == sha(target), "FEM mask identity")
        reduced = check_mask(target, ct)
        require(np.array_equal(mask & domain, reduced), "domain clipping")
        excluded[name] = n - int(reduced.sum())
        require(n - excluded[name] == prep["input_qc"]["mask_voxels"][name], "material count")
        hits += reduced
        labels[reduced] = ORDER.index(name)
    overlap = int((hits > 1).sum())
    added = int(union.sum() - native.sum())
    isolated = int(np.count_nonzero(union & ~domain))
    require(not np.any(native & ~domain) and not np.any(domain & ~union)
            and added == body_qc["added_TS_tissue_voxels"]
            and isolated == body_qc["isolated_TS_component_voxels"]
            and excluded == body_qc["excluded_material_voxels"], "FEM domain")
    require(overlap == prep["input_qc"]["overlap_voxels"] and not excluded["heart"]
            and not excluded["lung"], "mask exclusions or overlap")
    return labels, ct.affine, dict(mask_voxels=counts, excluded_voxels=excluded,
                                  overlap_voxels=overlap, stl_triangles=triangles,
                                  body_xor_voxels=body_diff, added=added, isolated=isolated)


def oriented_keys(f, n):
    # Three-node identifier with a parity bit for face orientation.
    a, b, c = f.T
    low = np.minimum(np.minimum(a, b), c)
    high = np.maximum(np.maximum(a, b), c)
    middle = a + b + c - low - high
    require(np.all((low < middle) & (middle < high)), "degenerate face")
    return ((low.astype(np.int64) * n + middle) * n + high) * 2 + ((a > b) ^ (b > c) ^ (a > c))


def mesh(data, qc, cem):
    for k in ("nodes_mm", "elems", "boundary"):
        record = cem["mesh_arrays"][k]
        array = np.ascontiguousarray(data[k], dtype="<f8" if k == "nodes_mm" else "<i8")
        require(list(array.shape) == record["shape"]
                and hashlib.sha256(array).hexdigest() == record["sha256"], "CEM array " + k)
    nodes, tets, boundary = data["nodes_mm"], data["elems"] - 1, data["boundary"] - 1
    n = len(nodes)
    require(n == qc["nodes"] and len(tets) == qc["tetrahedra"] and n < 1_000_000
            and np.isfinite(nodes).all() and qc["passed"] and qc["matrix_index_base"] == 1
            and qc["coordinate_frame"] == "LPS" and qc["units"] == "mm", "mesh metadata")
    require(all(x.min() >= 0 and x.max() < n for x in (tets, boundary)), "mesh index")
    vol = np.empty(len(tets))
    for start in range(0, len(tets), 60000):
        pts = nodes[tets[start:start + 60000]]
        vol[start:start + len(pts)] = np.linalg.det(pts[:, 1:] - pts[:, :1]) / 6
    require(vol.min() > 0 and abs(vol.sum() / 1000 - qc["volume_ml"]) < 1e-6, "tetrahedron volume")
    # Each internal face cancels with its neighbour. Reverse the saved exterior for the same check.
    codes = np.empty(4 * len(tets) + len(boundary), np.int64)
    for i, face in enumerate(((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))):
        codes[i*len(tets):(i+1)*len(tets)] = oriented_keys(tets[:, face], n)
    codes[-len(boundary):] = oriented_keys(boundary[:, ::-1], n)
    codes.sort()
    require(len(codes) % 2 == 0 and np.array_equal(codes[::2] ^ 1, codes[1::2])
            and np.all(codes[2::2] > codes[1:-1:2]), "face multiplicity or winding")
    return nodes, tets, boundary, vol


def samples(nodes, tets, labels, affine, ids, q):
    cuts = np.sort(qmc.Sobol(3, scramble=True, seed=20261008).random_base2(12)[:q], axis=1)
    weights = np.diff(np.pad(cuts, ((0, 0), (1, 1)), constant_values=(0, 1)), axis=1)
    lps = nodes[tets[ids]]
    to_voxel = np.linalg.inv(affine) @ np.diag([-1, -1, 1, 1])
    points = weights @ (lps @ to_voxel[:3, :3].T + to_voxel[:3, 3])
    ijk = np.floor(points + .5).astype(np.int32)
    ok = np.all((ijk >= 0) & (ijk < labels.shape), axis=2)
    sampled = np.zeros(ok.shape, np.uint8)
    sampled[ok] = labels[tuple(ijk[ok].T)]
    return np.column_stack([(sampled == i).mean(1) for i in range(5)]), (~ok).mean(1)


def materials(folder, inv, nodes, tets, vol, labels, affine):
    require(inv["order"] == ORDER and inv["priority"] == ORDER[1:] + ["background"]
            and inv["seed"] == 20261008 and inv["points"] == [1024, 4096], "integration protocol")
    out = {}
    for q in (1024, 4096):
        mat = loadmat(folder / f"fractions_q{q}.mat")
        frac, outside = mat["fractions"], mat["outside_ct_fraction"].ravel()
        require(frac.shape == (len(tets), 5) and outside.shape == (len(tets),)
                and np.all(frac >= 0) and np.all(frac.sum(1) == 1)
                and np.all((outside >= 0) & (outside <= frac[:, 0])), "fraction bounds")
        actual = np.einsum("i,ij->j", vol, frac) / 1000
        ext = np.sum(vol * outside) / 1000
        ref = inv["inventory"][str(q)]
        require(np.max(np.abs(actual - ref["volume_ml"])) < 1e-5 and
                abs(ext - ref["sampled_outside_CT_volume_ml"]) < 1e-5, "material volumes")
        # Prefer mixed cells at each tissue interface and at the CT boundary.
        ids = []
        for col in [*frac.T, outside]:
            mixed = np.flatnonzero((col > 0) & (col < 1))
            require(len(mixed) >= 16, "mixed tetrahedra")
            ids.extend(mixed[np.linspace(0, len(mixed)-1, 16, dtype=int)])
        ids = np.unique(ids)
        expected, exterior = samples(nodes, tets, labels, affine, ids, q)
        require(np.array_equal(frac[ids], expected) and np.array_equal(outside[ids], exterior),
                "Sobol sample")
        out[str(q)] = dict(sampled_cells=len(ids), volume_ml=actual.round(6).tolist(),
                           outside_ct_ml=round(float(ext), 6))
        del frac, outside, mat
    return out


def contacts(folder, nodes, boundary, manifest, digest):
    settings = read(folder / "materials/contacts.local.json")
    qc = read(folder / "cem/cem_contacts_qc.local.json")
    require(manifest["mesh_sha256"] == digest == qc["mesh_sha256"]
            and qc["CEM_contacts_QC_passed"] and manifest["CEM_contacts_QC_passed"], "CEM mesh")
    for group in ("input_products", "products"):
        for record in manifest[group]:
            require(sha(local(record["path"], folder)) == record["sha256"], "CEM input or product")
    require(sha(folder / "materials/contacts.local.json") ==
            next(item["sha256"] for item in manifest["input_products"]
                 if Path(item["path"]).name == "source_contacts.local.json"), "CEM source")
    scenarios = {s["id"]: s for s in settings["scenarios"]}
    catalog = {x["id"] for x in settings["physical_contacts"]}
    require(len(scenarios) == len(qc["scenarios"]) == len(settings["scenarios"])
            and len(catalog) == settings["physical_contact_count"], "contact catalog")
    areas, offsets, seen = [], [], set()
    for test in qc["scenarios"]:
        scenario = scenarios.pop(test["id"])
        ids = set(scenario["present_contact_ids"])
        require(test["passed"] and test["node_disjoint"] and test["faces_induced_and_bound"]
                and ids == set(test["present_contact_ids"]) == {x["id"] for x in test["contacts"]}
                and len(ids) == len(test["contacts"]), "physical presence")
        ports = test["ports"]
        require({port["id"]: port["contact_ids"] for port in ports if port["kind"] == "group"}
                == scenario["groups"], "CEM grouping")
        require(sorted(c for port in ports for c in port["contact_ids"]) == sorted(ids), "port partition")
        for role in ("drive", "measure"):
            numbers = test[role + "_ports"]
            require(len(numbers) == 2 and min(numbers) > 0 and
                    [ports[index-1]["id"] for index in numbers] == scenario[role + "_groups"],
                    "CEM port order")
        used = set()
        for contact in test["contacts"]:
            seen.add(contact["id"])
            faces = np.array(contact["boundary_face_ids"], dtype=int) - 1
            require(0 <= faces.min() and faces.max() < len(boundary)
                    and len(np.unique(faces)) == len(faces), "CEM face index")
            patch = boundary[faces]
            vertices = np.unique(patch)
            require(set(vertices + 1) == set(contact["node_ids"]) and used.isdisjoint(vertices),
                    "CEM electrode nodes")
            used.update(vertices)
            tri = nodes[patch]
            w = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1) / 2
            area = float(w.sum())
            center = np.average(tri.mean(axis=1), weights=w, axis=0)
            offset = float(np.linalg.norm(center - contact["fem_projected_lps_mm"]))
            limits = contact["limits"]
            require(contact["passed"] and contact["edge_connected"] and contact["z_contact_ohm_m2"] == .01
                    and abs(contact["nominal_area_mm2"] - math.pi * 2.5**2) < 1e-8
                    and abs(area - contact["actual_area_mm2"]) < 1e-7
                    and abs(area / (math.pi * 2.5**2) - 1) <= limits["maximum_relative_area_error"]
                    and np.linalg.norm(center - contact["centroid_lps_mm"]) < 1e-7
                    and abs(offset - contact["centroid_offset_mm"]) < 1e-7
                    and offset <= limits["maximum_centroid_offset_mm"]
                    and contact["extent_mm"] <= limits["maximum_extent_mm"], "CEM patch geometry")
            areas.append(area)
            offsets.append(offset)
    require(not scenarios and seen == catalog, "catalog coverage")
    return dict(catalog=len(seen), scenarios=len(qc["scenarios"]), occurrences=len(areas),
                area_mm2=[round(min(areas), 6), round(max(areas), 6)],
                max_centroid_offset_mm=round(max(offsets), 6))


CEM_SOURCE = "trkg4_cem_contact_matrix.m"


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def source_identity(name, raw, expected):
    """Reconstruct only known passport EOL layouts. Never strip whitespace or add a newline."""
    lf = raw.replace(b"\r\n", b"\n")
    require(b"\r" not in lf, "unexpected standalone CR")
    layouts = {"LF": lf, "CRLF": lf.replace(b"\n", b"\r\n")}
    if name == CEM_SOURCE and lf.endswith(b"\n"):
        # Both preserved .m copies have CRLF only on the last line.
        layouts["mixed_final_CRLF"] = lf[:-1] + b"\r\n"
    for kind, original in layouts.items():
        if digest_bytes(original) == expected:
            return dict(passport_raw_sha256=expected, passport_eol=kind,
                        passport_bytes=len(original), lf_sha256=digest_bytes(lf),
                        working_raw_sha256=digest_bytes(raw))
    raise ValueError("MATLAB content differs from passport: " + name)


def kernels(cem):
    versions = {}
    for entry in cem["kernel_files"]:
        # Resolve the source relative to this checkout, including Windows manifests on POSIX.
        parts = Path(entry["path"].replace("\\", "/")).parts
        src = local(TOOLS.joinpath(*parts[parts.index(TOOLS.name)+1:]), TOOLS)
        require(src.suffix == ".m" and src.name not in versions, "MATLAB kernel list")
        versions[src.name] = source_identity(src.name, src.read_bytes(), entry["sha256"])
    return dict(total=len(versions), files=versions)


def check_archives(identity):
    """Read exactly two MATLAB sources, independent of geometry, signals and solver outputs."""
    working = (TOOLS / "src" / CEM_SOURCE).read_bytes().replace(b"\r\n", b"\n")
    for study in ("heart_replacement_electrical_20260915", "heart_fractional_electrical_20260915"):
        raw = (TOOLS / "output/exploratory" / study / "source_used" / CEM_SOURCE).read_bytes()
        require(digest_bytes(raw) == identity["passport_raw_sha256"] and len(raw) == 1034
                and raw.count(b"\n") == 25 and raw.count(b"\r") == 1 and raw.endswith(b"\r\n"),
                "archived CEM raw source")
        lf = raw.replace(b"\r\n", b"\n")
        require(lf == working and digest_bytes(lf) == identity["lf_sha256"], "archived CEM LF source")


def stable_record(report):
    # The working tree byte hash describes one checkout. All passport and LF hashes stay strict.
    copy = json.loads(json.dumps(report))
    for case in copy["cases"].values():
        for info in case["kernel_check"]["files"].values():
            info.pop("working_raw_sha256")
    return copy


def verify():
    registry = read(REG)
    method = registry["method"]
    require(registry["schema"] == "scorpion_canonical_STL_selection_v1" and
            len(registry["subjects"]) == 3 and method["version"] == "2.18.0", "registry")
    for path, digest in method["implementation_sha256"].items():
        require(sha(local(path, ROOT / "tools")) == digest, "segmentation implementation")
    out = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               nibabel=nib.__version__, registry_sha256=sha(REG), backend=method["backend"],
               version=method["version"], cases={}, independent_anatomical_validation=False,
               solver_run=False)
    # Pinned registry versions identify cases without copying local alias strings.
    mapping = {"v5": "У1", "v2": "У2", "v4": "У3"}
    for row in registry["subjects"]:
        pipeline = local(row["FEM_preparation_directory"], EXP)
        version = pipeline.name.split("_")[-1]
        case = mapping.pop(version)
        print(case, version, flush=True)
        folder = local(SMART / row["subject_alias"], SMART)
        m = folder / "materials"
        prep = read(m / "preparation.local.json")
        cem = read(folder / "cem/cem_contacts_manifest.local.json")
        meta = read(pipeline / "pipeline.local.json")
        require(meta["segmentation_complete"] and meta["geometry_and_shape_QC_passed"]
                and prep["subject_alias"] == cem["subject_alias"] == row["subject_alias"]
                and prep["schema"] == "ct_fem_preparation_artifact_v1"
                and cem["schema"] == "ct_fem_cem_contacts_artifact_v1", "passports")
        for name, value in prep["products"].items():
            require(sha(local(m / name, m)) == value, "materials product")
        qc = read(m / "mesh_quality.local.json")
        digest = prep["products"]["mesh.mat"]
        require(digest == sha(pipeline / "geometry/mesh/mesh.mat") == qc["mesh_sha256"], "mesh chain")
        inv = read(m / "material_inventory.local.json")
        require(inv["identity"]["mapper_sha256"] == sha(ROOT / "tools/ct_fem_core.py"), "mapper")
        attempts = read(pipeline / "geometry/mesh/mesh_attempts.local.json")
        joins = read(pipeline / "contact_placement.local.json")["joins"]
        require(len(joins) == 2 and min(j["cross_section_covered_fraction"] for j in joins) > 1-1e-9,
                "arm junctions")
        nodes, tet, boundary, vol = mesh(loadmat(m / "mesh.mat"), qc, cem)
        patches = contacts(folder, nodes, boundary, cem, digest)
        labels, affine, masks = anatomy(row, pipeline, inv, prep)
        integration = materials(m, inv, nodes, tet, vol, labels, affine)
        out["cases"][case] = dict(pipeline=version, masks=masks, nodes=len(nodes), tetrahedra=len(tet),
                                  boundary_faces=len(boundary), min_volume_mm3=float(vol.min()),
                                  volume_ml=round(float(vol.sum()/1000), 6), fractions=integration,
                                  contacts=patches, selected_attempt=attempts["selected_attempt"],
                                  tetgen=attempts["attempts"][-1]["tetgen_version"],
                                  preparation_packages=prep["runtime"], matlab=cem["matlab_version"],
                                  kernel_check=kernels(cem), mesh_sha256=digest)
        del labels, nodes, tet, boundary, vol
    require(not mapping, "case coverage")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true", help="create result.json once, never overwrite")
    mode.add_argument("--check-cem", action="store_true", help="compare two archived .m sources and three passports only")
    options = parser.parse_args()
    if options.check_cem:
        saved = read(RESULT)
        cases = {}
        for row in read(REG)["subjects"]:
            version = Path(row["FEM_preparation_directory"]).name.split("_")[-1]
            key, = [k for k, v in saved["cases"].items() if v["pipeline"] == version]
            manifest = local(SMART / row["subject_alias"] / "cem/cem_contacts_manifest.local.json", SMART)
            cases[key] = {"kernel_check": kernels(read(manifest))}
        expected = {k: {"kernel_check": v["kernel_check"]} for k, v in saved["cases"].items()}
        require(stable_record({"cases": cases}) == stable_record({"cases": expected}), "CEM snapshot")
        check_archives(cases["У1"]["kernel_check"]["files"][CEM_SOURCE])
        print("CEM source checks passed: 2 archival copies, 3 passports, identical LF bytes.")
        raise SystemExit(0)
    report = verify()
    encoded = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if options.save:
        with RESULT.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
    else:
        require(stable_record(read(RESULT)) == stable_record(report), "saved result differs")
    for key, case in report["cases"].items():
        print(key, case["contacts"], "MATLAB sources verified:", case["kernel_check"]["total"])
    print("Geometry and MATLAB source checks passed.")
