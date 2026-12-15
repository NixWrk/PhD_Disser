"""Audit geometry, prepare compact changes and report geometric interactions only."""
import numpy as np

from sources import Record, require
from scenarios import (MATERIALS, SHAPES, BONE_MM, continuity, volumes, check_volume, deform, fractions,
                       independently_sample, partition, patch, variant)

# Common for the four sides, chosen after the geometry-only pilot.
SCALE = dict(reference=1., oval=.5, radius=1., taper=.25, longer=1., junction=.125, shift=.125)


def contacts(d, a, x, shape, out):
    delta = np.array([0., 0., -.25 if shape == "shift" else 0.])
    pts = np.stack([pad.p+delta for pad in a.pads])
    for pad, point in zip(a.pads, pts):
        np.testing.assert_allclose(x[pad.faces], d.xyz[pad.faces]+delta, atol=1e-10, rtol=0)
        centre, area, gap = patch(x, pad, delta)
        norm = np.linalg.norm
        out.append(dict(code=d.code, side=a.side, shape=shape,
                        role=["I+", "V+", "V-", "I-"][pad.pos],
                        initial_to_raw_mm=norm(pad.first-pad.raw),
                        raw_to_reference_mm=norm(pad.p-pad.raw),
                        initial_to_reference_mm=norm(pad.first-pad.p),
                        reference_to_patch_centroid_mm=norm(centre-point),
                        original_pair_mm=norm(a.pads[0].raw-a.pads[1].raw),
                        projected_pair_mm=norm(pts[0]-pts[1]), point_to_patch_mm=gap,
                        delta_x_mm=delta[0], delta_y_mm=delta[1], delta_z_mm=delta[2],
                        shift_mm=norm(delta), nominal_mm2=pad.qc["nominal_area_mm2"],
                        actual_mm2=area, delta_area_mm2=area-pad.qc["actual_area_mm2"],
                        zc_ohm_m2=pad.qc["z_contact_ohm_m2"],
                        to_end_mm=(x[:, 0]*a.sign).max()-a.sign*point[0],
                        faces=len(pad.faces)))
    return pts


def pilot(d, a, p, out):
    for shape in SHAPES[1:]:
        x, moved, changed = deform(d, a, p, shape, pilot=True)
        e = d.elements[changed]
        q = x[e]
        ratio = np.linalg.det(q[:, 1:]-q[:, :1])/6000/volumes(d.xyz, e)
        out.append(dict(code=d.code, side=a.side, shape=shape, strength=1,
                        changed=changed.sum(), invalid=np.count_nonzero(ratio <= 0),
                        outside_guard=np.count_nonzero(changed & ~p.guard), min_ratio=ratio.min(),
                        accepted=int(np.all(ratio > 0) and np.all(p.guard[changed]))))


def calculate(d, a, out, results):
    p = partition(d, a)
    pilot(d, a, p, results["pilot"])
    j = d.elements[p.joint]
    base_join = volumes(d.xyz, j)
    # Private mapping back to an identified archive. Indices are zero-based.
    np.savez_compressed(out/"reference.npz", ids=p.ids, zones=d.zone[p.ids], joint=p.joint,
                        r_mm=p.radial[np.unique(p.e)], vertices=np.unique(p.e),
                        centre_yz_mm=a.yz, cut_x_mm=a.cut, join_x_mm=a.join, bound_mm=a.bound,
                        first=np.stack([q.first for q in a.pads]), raw=np.stack([q.raw for q in a.pads]),
                        projected=p.points, faces_i=a.pads[0].faces, faces_v=a.pads[1].faces)
    q = {}
    for shape in SHAPES:
        x, moved, changed = deform(d, a, p, shape, SCALE[shape])
        points = contacts(d, a, x, shape, results["contacts"])
        ids = np.flatnonzero(changed)
        other = np.setdiff1d(ids, p.ids, assume_unique=True)
        old_vol = volumes(d.xyz, d.elements[ids])
        new_vol = volumes(x, d.elements[ids])
        require(np.all(d.frac[ids, 0] == 1), "changed a non-soft region")
        v = volumes(x, p.e)
        vj = volumes(x, j)
        err = check_volume(x, p.e, v)
        err = max(err, check_volume(x, j, vj), check_volume(x, d.elements[ids], new_vol))
        total_delta = new_vol.sum()-old_vol.sum()
        extra = (volumes(x, d.elements[other])-volumes(d.xyz, d.elements[other])).sum()
        require(abs(total_delta-extra-v.sum()+p.v.sum()) < 1e-8, "volume residual")
        core, layer, level = fractions(p.radial, p.e, v)
        for tissue, threshold, fraction in [(2, BONE_MM, core), (4, level, layer)]:
            components, touching, common = continuity(d, p, threshold, fraction, tissue)
            results["continuity"].append(dict(code=d.code, side=a.side, shape=shape,
                   region="bone" if tissue == 2 else "fat", components=components,
                   inner_end_faces=touching, adjacent_with_tissue=common))
        independent = independently_sample(p.radial, p.e, v, level)
        residual = independent-np.array([v@core, v@layer])[:, None]
        np.savez_compressed(out/(shape+"_change.npz"), nodes=np.flatnonzero(moved),
                            xyz_mm=x[moved], bone=core, fat=layer, threshold_mm=level,
                            points_mm=points, volume_ml=v, changed=ids)
        support = np.unique(d.boundary)
        results["forms"].append(dict(code=d.code, side=a.side, shape=shape, strength=SCALE[shape],
                distal_cells=len(v), distal_ml=v.sum(), delta_distal_ml=v.sum()-p.v.sum(),
                delta_all_ml=total_delta, delta_non_distal_ml=extra, old_join_ml=base_join.sum(),
                delta_join_ml=vj.sum()-base_join.sum(), join_cells_moved=int(changed[p.joint].sum()),
                moved_nodes=moved.sum(), proximal_nodes=(moved & (p.u < 0)).sum(),
                moved_skin_nodes=moved[support].sum(), affected_cells=len(ids),
                max_move_mm=np.linalg.norm(x[moved]-d.xyz[moved], axis=1).max(initial=0),
                min_ratio=(new_vol/old_vol).min(initial=1), determinant_diff_ml=err,
                level_mm=level, core_err64_ml=residual[0, 0], core_err256_ml=residual[0, 1],
                fat_err64_ml=residual[1, 0], fat_err256_ml=residual[1, 1]))
        for material in MATERIALS:
            w = variant(material, core, layer)
            total = v @ w
            require(abs(total.sum()-v.sum()) < 1e-7, "material closure")
            q[shape, material] = total
            cross = total-q[shape, "soft"]-q["reference", material]+q["reference", "soft"]
            results["materials"].append(dict(code=d.code, side=a.side, shape=shape, material=material,
                    soft_ml=total[0], bone_ml=total[1], fat_ml=total[2], total_ml=total.sum(),
                    overlap=int(np.count_nonzero(w[:, 1]*w[:, 2])),
                    gaps=int(np.count_nonzero(np.abs(w.sum(1)-1) > 1e-12)),
                    interact_soft_ml=cross[0], interact_bone_ml=cross[1], interact_fat_ml=cross[2]))
        for region, selected in (("I", 1), ("V", 2), ("rest", 3)):
            # Use the same material cells through deformation; no moving partition.
            m = d.zone[p.ids] == selected
            vv = v[m]
            results["regions"].append(dict(code=d.code, side=a.side, shape=shape, zone=region,
                    cells=int(m.sum()), volume_ml=vv.sum(), both_bone_ml=vv@core[m],
                    both_fat_ml=vv@layer[m], mixed_fat_ml=.1*vv.sum()))
        # Original mixed-tissue shoulder band; not included in the distal partition.
        parts = vj @ d.frac[p.joint].astype(float)
        results["junctions"].append(dict(code=d.code, side=a.side, shape=shape,
            cells=len(j), total_ml=vj.sum(), soft_ml=parts[0], lung_ml=parts[1],
            bone_ml=parts[2], heart_ml=parts[3], fat_ml=parts[4]))
        require(abs(parts.sum()-vj.sum()) < 1e-7, "join closure")
    return p
