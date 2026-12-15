"""Bounded-memory reader for the private reference packets. No electrical data."""
from functools import lru_cache

from inputs_iv import RR, check, np, nib, ph, queue
from prepare import pairs, spatial_labels
import models as m


class Pair:
    """Load verified geometry for one adjacent pair. Never hand this reader to an inverse fit."""

    def __init__(self, prep, rr, start, stop):
        check(rr in RR and (start, stop) in pairs(rr), "No matching pair")
        self.prep = prep
        self.rr = rr
        self.pcts = (str(start), str(stop))
        task = next(t for t in prep.plan["tasks"] if t["id"] == f"rr{rr}_{start}_{stop}")
        rec = queue.read(prep.out / task["id"] / "accepted.json")
        check(rec["id"] == task["id"] and rec["version"] == prep.version and
              rec["sha256"] == queue.digest(queue.encode(rec["payload"])), "Unverified pair")
        prep.accept(task, rec["payload"])
        self.cycle = prep.read_cycle(rr)["payload"]
        self.affine = np.asarray(self.cycle["cropped_affine"])
        self.mask = lru_cache(maxsize=3)(self._mask)
        self.compartments = lru_cache(maxsize=2)(self._compartments)

    def _mask(self, index):
        stamp, phase, _ = self.prep.times[index]
        check(stamp["rr"] == self.rr, "Mixed cycles")
        path = self.prep.files["H"+str(index)]
        return ph.load_mask(path, nib.load(path).affine, phase)

    def _compartments(self, pct, version):
        index = self.cycle["phases"][pct]["index"]
        phase = self.prep.times[index][1]
        affine = nib.load(self.prep.files["H"+str(index)]).affine
        result = spatial_labels(self.prep.files, index, version, phase, self.mask(index), affine)
        expected = self.cycle["composition"][version]["phases"][pct]
        counts = np.bincount(result.ravel(), minlength=7)[1:]
        volumes = [expected["chambers_in_ml"][k] for k in ph.CHAMBERS]
        m.close(counts*self.cycle["voxel_ml"], volumes + [expected["M_in_ml"], expected["residual_ml"]])
        return result

    def sample(self, xyz, *, model=m.FULL, policy="soft", law="constant_effective",
               version=None, fraction=None):
        """Return material IDs, optional blood fractions or separate compartment IDs.
        Two rows per field in start, stop order. A block never mutates the static map.
        """
        xyz = np.asarray(xyz, dtype=float)
        check(xyz.ndim == 2 and xyz.shape[1] == 3 and np.isfinite(xyz).all() and
              0 < len(xyz) <= 100000, "Use finite N x 3 blocks of at most 100000 samples")
        check(law in self.prep.plan["composition_controls"], "Unknown composition control")
        check(model in self.prep.plan["models"], "Unknown geometry")
        check((version is None if law == "constant_effective" else version in ("v1", "v2")),
              "Select exactly one composition version, except in homogeneous control")
        mix = law in ("f_only_fixed_shape", "f_with_real_shape")
        check((fraction in ("fixed_low", "fixed_high", "residual_blood", "residual_nonblood")
               if mix else fraction is None), "Invalid mixture")
        check(law == "constant_effective" or model == m.FULL, "Hidden anatomy on an approximation")
        base = m.background(*m.tissue_at(self.prep.static, xyz), policy)
        result = {"materials": []}
        for p in self.pcts:
            g = self.pcts[0] if law == "f_only_fixed_shape" else p
            item = self.cycle["phases"][g]["states"][model]
            src = self.mask(item["source"]) if item["form"] == "native" else None
            h = m.inside(item, xyz, src, self.affine)
            result["materials"].append(m.assign(base, h))
            if mix:
                f = self.cycle["composition"][version]["phases"][p]["f"][fraction]
                result.setdefault("blood_fraction", []).append(f)
            if law == "spatial_chambers_with_residual":
                classified = np.zeros(len(xyz), dtype=np.uint8)
                inv = np.linalg.inv(np.asarray(self.cycle["world"]))
                ijk = np.floor(nib.affines.apply_affine(inv, xyz[h]) + .5).astype(int)
                classified[h] = self.compartments(p, version)[tuple(ijk.T)]
                check(np.array_equal(classified != 0, h), "Spatial partition error")
                result.setdefault("compartments", []).append(classified)
        return {k: np.array(v) for k, v in result.items()}
