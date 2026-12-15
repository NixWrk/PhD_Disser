"""Series IV. Geometry and analytical checks only, no electrical entry point."""
import argparse
import csv
import io
from functools import cached_property
from itertools import pairwise

from inputs_iv import (C, X, RUN, PRIVATE, HERE, RR, STATUS, check, sha, queue, inputs,
                       ph, motion, metadata, np, nib)
import models as m


def pairs(rr):
    return tuple(pairwise(RR[rr]))


def select(rows, **keys):
    return [r for r in rows if all(r[k] == str(v) for k, v in keys.items())]


def one(rows, **keys):
    (r,) = select(rows, **keys)
    return r


def composition(rr, version):
    """Fixed nonblood volume is shared across the cycle, never fitted per frame."""
    rows = select(ph.read(C / "phases.csv"), rr=rr, version=version)
    src = select(ph.read(X / "composition.csv"), rr=rr, version=version)
    paths = select(ph.read(X / "paths.csv"), rr=rr, version=version, scope="inside")
    check(tuple(int(r["pct"]) for r in rows) == RR[rr] and len(rows) == len(src), "Version order")
    low = max(float(r["M_in_ml"]) for r in rows)
    high = min(float(r["H_ml"]) - float(r["B_in_ml"]) for r in rows)
    check(0 < low <= high, "Constant nonblood volume infeasible")
    phases = {}
    for r in rows:
        pct = r["pct"]
        c = one(src, pct=pct)
        h, b, myo, rest = (float(r[k]) for k in ("H_ml", "B_in_ml", "M_in_ml", "residual_ml"))
        check(float(r["BM_overlap_in_ml"]) == float(r["chambers_overlap_ml"]) == 0,
              "Overlapping compartments")
        m.close(b + myo + rest, h)
        m.close([low, high, b/h, (b+rest)/h, 1-high/h, 1-low/h],
                [float(c[k]) for k in ("nonblood_low_ml", "nonblood_high_ml", "f_min", "f_max",
                                       "f_const_min", "f_const_max")])
        chamber = {k: float(r[k+"_in_ml"]) for k in ph.CHAMBERS}
        m.close(sum(chamber.values()), b)
        data = dict(H_ml=h, chambers_in_ml=chamber, M_in_ml=myo, residual_ml=rest,
                    B_out_ml=float(r["B_out_ml"]), M_out_ml=float(r["M_out_ml"]),
                    f=dict(residual_nonblood=b/h, residual_blood=(b+rest)/h,
                           fixed_low=1-low/h, fixed_high=1-high/h),
                    mask_status=r["labels_status"], outer_status=r["H_status"])
        alt = select(paths, pct=pct)
        if alt:
            (p,) = alt
            for name in ("early", "late"):
                m.close(float(p[name+"_LV"]) + float(p[name+"_RV"]), chamber["LV"] + chamber["RV"])
            data["balance_only_ml"] = {k: float(p[k]) for k in
                ("early_LV", "early_RV", "late_LV", "late_RV", "span_ml")}
        phases[pct] = data
    return dict(nonblood_limits_ml=[low, high], phases=phases)


def spatial_labels(files, index, version, phase, H, affine):
    """Optional future spatial input. Read only the five matching masks on the H grid."""
    check(version in ("v1", "v2") and phase["phase_id"] == f"phase_{index:02d}", "Label identity")
    labels = np.zeros_like(H, np.uint8)
    labels[H] = 6  # residual, never silently relabel as myocardium
    for code, k in enumerate(ph.LABELS, 1):
        a = ph.load_mask(files[f"{version}_{k}{index}"], affine, phase) & H
        check(not np.any(labels[a] != 6), "Conflicting chamber labels")
        labels[a] = code
    return labels


def plan(digests):
    jobs = []
    for rr in RR:
        ref = f"rr{rr}"
        jobs.append(dict(id=ref, rr=rr, kind="geometry", after=[]))
        steps = []
        for a, b in pairs(rr):
            steps.append(f"{ref}_{a}_{b}")
            jobs.append(dict(id=steps[-1], rr=rr, start=a, stop=b, kind="pair", after=[ref]))
        jobs.append(dict(id=ref+"_electric", rr=rr, kind="excluded", after=steps,
                         hold="No electrical launch. Mesh, coefficients and review pending."))
    return dict(**metadata(digests), tasks=jobs, policies=list(m.POLICIES),
                models=[m.key(*s) for s in m.settings()],
                composition_controls=["constant_effective", "f_only_fixed_shape", "f_with_real_shape",
                                      "spatial_chambers_with_residual"],
                blocked=["no_dynamic_surrounding_labels", "unknown_tissue_advection",
                         "no_valve_boundaries", "no_independent_motion_truth", "unknown_residual",
                         "no_validated_mixture_law", "no_synchronous_signals",
                         "series_II_mesh_check_required", "electrical_authorization_required"])


def verify_motion(g, ref, row):
    rot = motion.frame_rotation(ref["axes"], g["axes"])
    angle = np.degrees(motion.Rotation.from_matrix(rot).magnitude())
    m.close([g["H_ml"], g["t_ms"], angle, *g["radii"], *(g["center"] - ref["center"])],
            [float(row[k]) for k in ("H_ml", "t_ms", "angle_deg", "a_mm", "b_mm",
                                     "c_mm", "dx_mm", "dy_mm", "dz_mm")])


def verify_mask(mask, affine, item, world):
    # Sparse positive and negative probes check the inverse transform, including the cut.
    grid = tuple(slice(0, n, 13) for n in mask.shape)
    ij = np.indices(mask[grid].shape).reshape(3, -1).T * 13
    xyz = nib.affines.apply_affine(world, ij)
    pred = m.inside(item, xyz, mask, affine)
    check(pred.any() and np.array_equal(pred, mask[grid].ravel()), "Reference pullback")


def deformation_probes(mask, affine, item, pivot):
    """Two sparse lattices in a fixed 240 mm cube. Never used to set volume."""
    from itertools import product
    bounds = motion.box(mask)
    corners = np.array(list(product(*[(s.start-.5, s.stop-.5) for s in bounds])))
    transform = np.asarray(item["source_lps_to_static_lps"]) @ affine
    check(np.max(np.abs(nib.affines.apply_affine(transform, corners)-pivot)) < 120, "Probe clipping")
    values = {}
    for step in (4, 3):
        x = np.arange(-120+step/2, 120, step)
        grid = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
        values[step] = m.inside(item, grid+pivot, mask, affine)
    return values


def check_pair(row):
    rr, a, b = row["rr"], row["start"], row["stop"]
    check((a, b) in pairs(rr) and row["status"] == STATUS, "Non-adjacent or cross-cycle pair")
    original = one(ph.read(RUN / "transitions.csv"), rr=rr, start=a, stop=b)
    static = one(ph.read(C / "shape_changes.csv"), rr=rr, start=a, stop=b, form="static")
    m.close(row["dH_ml"], float(original["external_ml"]))
    m.close(row["occupied_ml"] - row["released_ml"], row["dH_ml"])
    m.close(row["occupied_ml"] + row["released_ml"], float(static["mask_change_ml"]))
    check(row["conflict_ml"] == 0 and 0 < row["dt_ms"] < row["resolution_ms"], "Domain or timing")
    for policy in m.POLICIES:
        for side in ("occupied", "released"):
            fields = [row[f"{policy}_{side}_{name}_ml"] for name in m.TISSUES.values()]
            check(min(fields) >= 0, "Negative amount")
            m.close(sum(fields), row[side+"_ml"])
    m.close(row["policy_difference_ml"], sum(row[f"nearest_{k}_{t}_ml"]-row[f"soft_{k}_{t}_ml"]
            for k in ("released", "occupied") for t in ("fat", "lung")))


def approximation_errors(rr, a, b):
    fields = {}
    for form in motion.FORMS:
        if form == "native":
            r = one(ph.read(C / "exact.csv"), rr=rr, start=a, stop=b, mode="xyz")
        else:
            r = one(ph.read(C / "shape_changes.csv"), rr=rr, start=a, stop=b, mode="xyz",
                    form=form, orientation="none" if form == "sphere" else "fixed")
        fields[form+"_E_ml"] = float(r["increment_error_ml"])
    return fields


def one_ct(rr, anchor, digest):
    """Only origin mask metadata. No control-frame paths, motion or chamber bounds."""
    check(anchor["pct"] == RR[rr][0] and anchor["rr"] == rr, "Hidden phase")
    return dict(rr=rr, anchor_pct=anchor["pct"], mask_sha256=digest, role="one_ct_only",
                status=STATUS, coordinate_system="LPS_mm")


class Preparation:
    def __init__(self):
        self.files, self.digests, self.times = inputs()
        self.plan = plan(self.digests)
        self.version = queue.validate_plan(self.plan)
        self.out = PRIVATE / "runs" / self.version

    @cached_property
    def static(self):
        return m.static_map(self.files)

    def geometry(self, rr):
        data = {v: composition(rr, v) for v in ("v1", "v2")}
        moments = ph.read(C / "motion.csv")
        first = next(i for i, (stamp, _, _) in enumerate(self.times) if stamp["rr"] == rr)
        image = nib.load(self.files["H"+str(first)])
        affine = m.LPS @ image.affine
        affine[:3, 3] = nib.affines.apply_affine(affine, [r.start for r in ph.ROI])
        voxel = abs(np.linalg.det(affine[:3, :3])) / 1000
        pivot = self.static["center"]
        phases, steps, probes = {}, {}, {}
        last = None
        for i, (stamp, phase, _) in enumerate(self.times):
            if stamp["rr"] != rr:
                continue
            p = stamp["pct"]
            a = ph.load_mask(self.files["H"+str(i)], image.affine, phase)
            g = m.geometry(a, affine, stamp, i)
            if last is None:
                ref = g
                world = affine.copy()
                world[:3, 3] += pivot - ref["center"]
                old, near = m.map_grid(self.static, world, a.shape)
                ij = np.indices((15, 15, 15)).reshape(3, -1).T * 16
                lookup = m.tissue_at(self.static, nib.affines.apply_affine(world, ij))
                for grid, values in zip((old, near), lookup, strict=True):
                    check(np.array_equal(grid[tuple(ij.T)], values), "Material lookup")
            verify_motion(g, ref, one(moments, rr=rr, pct=p))
            check(a[..., -1].any(), "Unexpected superior boundary")
            for version in data.values():
                m.close(g["H_ml"], version["phases"][str(p)]["H_ml"])
            states = {m.key(*s): m.recipe(ref, g, pivot, *s) for s in m.settings()}
            verify_mask(a, affine, states[m.FULL], world)
            sample = deformation_probes(a, affine, states[m.DEFORM], pivot)
            conflict = int(ph.N(a & ((old == m.BONE) | (old == m.OUT))))
            check(conflict == 0, f"Blocked overlap rr{rr} phase {p}, count {conflict}")
            phases[str(p)] = dict(index=i, states=states, upper_cut=True,
                                  mask_sha256=self.digests["H"+str(i)],
                                  displaced_lung_ml=ph.N(a & (old == m.LUNG))*voxel,
                                  displaced_fat_ml=ph.N(a & (old == m.FAT))*voxel)
            if last is not None:
                prev = last["pct"]
                row = dict(rr=rr, start=prev, stop=p, dt_ms=g["t_ms"] - last["t_ms"],
                    resolution_ms=stamp["resolution_ms"], dH_ml=g["H_ml"] - last["H_ml"],
                    conflict_ml=conflict*voxel, **m.flux(previous, a, old, near, voxel),
                    **approximation_errors(rr, prev, p), status=STATUS)
                for step, points in sample.items():
                    unit = step**3 / 1000
                    row[f"D_change_{step}mm_ml"] = ph.N(probes[step] ^ points) * unit
                    row[f"D_net_{step}mm_ml"] = (ph.N(points) - ph.N(probes[step])) * unit
                check_pair(row)
                steps[str(prev)] = row
            previous, last, probes = a, g, sample
        return dict(role="hidden_reference_only", rr=rr, anchor=RR[rr][0], phases=phases,
                    steps=steps, composition=data, geometry_units="LPS_mm", voxel_ml=voxel,
                    cropped_affine=affine.tolist(), world=world.tolist(), status=STATUS)

    def read_cycle(self, rr):
        record = queue.read(self.out / f"rr{rr}" / "accepted.json")
        check(record["version"] == self.version and record["id"] == f"rr{rr}" and
              record["sha256"] == queue.digest(queue.encode(record["payload"])), "Cycle digest")
        return record

    def work(self, job, tmp, tick):
        rr = job["rr"]
        if job["kind"] == "geometry":
            return self.geometry(rr)
        check(job["kind"] == "pair", "No electrical handler")
        rec = self.read_cycle(rr)
        data = rec["payload"]
        a, b = map(str, (job["start"], job["stop"]))
        changes = {}
        for v, c in data["composition"].items():
            l, r = (c["phases"][p] for p in (a, b))
            changes[v] = {k: r["f"][k]-l["f"][k] for k in l["f"]}
        return dict(geometry_sha256=rec["sha256"], row=data["steps"][a], delta_f=changes,
                    role="hidden_reference_only", policies=list(m.POLICIES))

    def accept(self, job, payload):
        rr = job["rr"]
        check(payload["role"] == "hidden_reference_only", "Wrong access scope")
        if job["kind"] == "pair":
            check(payload == self.work(job, None, None), "Pair mismatch")
            check_pair(payload["row"])
            return
        check(job["kind"] == "geometry" and payload["rr"] == rr and
              payload["anchor"] == RR[rr][0] and len(payload["steps"]) == len(pairs(rr)),
              "Cycle identity")
        for version in ("v1", "v2"):
            check(payload["composition"][version] == composition(rr, version), "Composition mismatch")
        for p in RR[rr]:
            phase = payload["phases"][str(p)]
            check(set(phase["states"]) == set(self.plan["models"]), "Factor matrix")
            i = phase["index"]
            check(self.times[i][0]["rr"] == rr and self.times[i][0]["pct"] == p and
                  self.digests[f"H{i}"] == phase["mask_sha256"], "Mask provenance")
            for k, s in phase["states"].items():
                expected = p if s["V"] else RR[rr][0]
                value = payload["composition"]["v1"]["phases"][str(expected)]["H_ml"]
                m.close(s["volume_ml"], value)
                check(s["source"] == (i if s["D"] else payload["phases"][str(RR[rr][0])]["index"])
                      and k == m.key(s["form"], s["V"], s["D"], s["T"], s["R"]), "Source mismatch")
        for a, b in pairs(rr):
            row = payload["steps"][str(a)]
            check((row["rr"], row["start"], row["stop"]) == (rr, a, b), "Pair identity")
            check_pair(row)

    def run(self):
        out, jobs = queue.execute(PRIVATE / "runs", self.plan, self.work, self.accept, limit_s=900)
        for task in self.plan["tasks"]:
            check(jobs[task["id"]] == ("excluded" if task.get("hold") else "ok"),
                  task["id"] + " " + jobs[task["id"]])
        tables = {"boundary.csv": [], "fractions.csv": []}
        manifest = {"plan.json": sha(out / "plan.json")}
        for job in self.plan["tasks"]:
            if job.get("hold"):
                continue
            name = job["id"] + "/accepted.json"
            manifest[name] = sha(out / name)
            payload = queue.read(out / name)["payload"]
            if job["kind"] == "pair":
                tables["boundary.csv"].append(payload["row"])
                for version, changes in payload["delta_f"].items():
                    tables["fractions.csv"].append(dict(rr=job["rr"], start=job["start"],
                        stop=job["stop"], version=version, **changes, status=STATUS))
            else:
                rr = job["rr"]
                mask = payload["phases"][str(RR[rr][0])]
                anchor = one_ct(rr, self.times[mask["index"]][0], mask["mask_sha256"])
                name = f"one_ct_rr{rr}.json"
                queue.write(out/name, queue.encode(anchor))
                manifest[name] = sha(out / name)
        for name, rows in tables.items():
            f = io.StringIO(newline="")
            w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            w.writeheader()
            for row in rows:
                w.writerow({k: format(x, ".12g") if isinstance(x, float) else x for k,x in row.items()})
            queue.write(out / name, f.getvalue().encode())
            manifest[name] = sha(out / name)
        queue.write(out/"manifest.json", queue.encode(manifest))
        for name, digest in manifest.items():
            check(sha(out/name) == digest, "Changed output")
        print(self.version, "ok", list(jobs.values()).count("ok"), "excluded",
              list(jobs.values()).count("excluded"), "electrical 0", "sha256", sha(out/"manifest.json"))
        return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["check", "prepare"], nargs="?", default="check")
    args = cli.parse_args()
    runner = Preparation()
    print("verified", len(runner.files), "inputs", runner.version, flush=True)
    if args.mode == "prepare":
        runner.run()
