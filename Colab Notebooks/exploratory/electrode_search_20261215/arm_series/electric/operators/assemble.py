"""Assemble additive P1 corrections only. Never import or launch a field solver."""
import argparse
import gc
import basis
import levels
from basis import (ES, HERE, OUT, GEOMETRY, II, PINS, FIXED, MATERIALS, VARIANTS, REGIONS,
                   data, queue, np, read, require, sha, zero, signed_parts, stiffness,
                   emit, check_marker, memory, room, pinned_code)
from levels import LEVELS, plan_inputs, geometry_stamp, Grid


def component(x, e, selection, w=None):
    if w is not None:
        selection = selection & (w > 0)
    count = int(selection.sum())
    if not count:
        return zero(len(x))
    return stiffness(x, e[selection], np.ones(count) if w is None else w[selection])


def soft_basis(x, e, z):
    return [component(x, e, z == k) for k in REGIONS]


def summed(parts):
    a = parts[0]
    for k in parts[1:]:
        a = signed_parts(a, k)
    return a


def difference(old, new):
    return [signed_parts(b, a, -1) if b is not a else zero(a.shape[0])
            for a,b in zip(old, new, strict=True)]


class Form:
    """One subtraction on the complete fixed union, once per shape, before any material edit."""

    def __init__(self, base, geo, vol, old):
        self.x, self.vol = geo["x"], vol
        self.z, self.e, self.dst = base.z, base.local, base.dst
        self.empty = zero(len(self.x))
        if np.array_equal(self.x, base.x):
            new = old
        else:
            new = soft_basis(self.x, self.e, self.z)
        self.diff = difference(old, new)
        self.mixed = [k * .1 for k in new[:3]]
        self.cache = {}

    def mask_basis(self, name, w):
        if name in self.cache:
            previous, terms = self.cache[name]
            if np.array_equal(previous, w):
                return terms
        blocks = [component(self.x, self.e, self.z == k, w) for k in REGIONS[:3]]
        self.cache[name] = (w, blocks)
        return blocks

    def matrices(self, material, bone, fat):
        require(material in MATERIALS, "material")
        delta = self.diff + [self.empty]*6
        if material in ("core", "both"):
            core = self.mask_basis("core", bone)
            delta[9] = summed(core)
            for i,k in enumerate(core):
                delta[i] = signed_parts(delta[i], k, -1)
        if material in ("mixed10", "layer10", "both"):
            adipose = self.mixed if material == "mixed10" else self.mask_basis("layer", fat)
            delta[10] = summed(adipose)
            for i,k in enumerate(adipose):
                delta[i] = signed_parts(delta[i], k, -1)
        return delta

    def expected(self, outside, material, bone, fat):
        # Independent check from the original per-element material recipe, in ml.
        fractions = data.variant(material, bone[self.dst], fat[self.dst])
        soft = self.vol.copy()
        soft[self.dst] *= fractions[:,0]
        local = np.bincount(self.z, weights=soft, minlength=5)
        expected = outside.copy()
        expected[:5] += local[list(REGIONS)]
        expected[9:] = self.vol[self.dst] @ fractions[:,1:]
        np.testing.assert_allclose(expected.sum(), outside.sum()+self.vol.sum(), atol=1e-7, rtol=0)
        return expected


def producer():
    return dict(code_sha=sha(__file__), input_code_sha=sha(levels.__file__),
                basis_sha=sha(basis.__file__))


def request(task, variant, material, inputs):
    key, geom = task["key"], task["geometry"]
    src = inputs[key + "_" + variant]
    return dict(subject=task["subject"], level=task["level"], shape=task["shape"],
                material=material, variant=variant, units="m", series_ii=II,
                mesh_sha=src["files"]["mesh"], base_sha=src["files"]["parts"],
                geometry_sha=geom["sha"], nodes_sha=geom["nodes_sha"],
                base_marker_sha=src["operator"], **producer())


def plan(inputs):
    tasks = []
    for s,level in LEVELS:
        key = f"{s}_L{level}"
        for shape in FIXED:
            g = geometry_stamp(s, level, shape, inputs[key+"_fresh"]["files"]["mesh"])
            tasks.append(dict(id=key+"_"+shape, key=key, subject=s, level=level,
                              shape=shape, geometry=g))
    return dict(series_ii=II, tasks=tasks, pins=PINS, materials=list(MATERIALS),
                variants=list(VARIANTS), producer=producer())


def accept(task, result, inputs):
    key = task["key"]
    require(set(result) == {m+"_"+v for v in VARIANTS for m in MATERIALS}, "group coverage")
    for mode in VARIANTS:
        for material in MATERIALS:
            name = material+"_"+mode
            path = OUT / key / (task["shape"]+"_"+name+".mat")
            info = read(path.with_suffix(".json"))
            require(result[name] == info, "changed correction record")
            check_marker(info, request(task, mode, material, inputs), path)
            qc = info["qc"]
            require(not any(qc["delta_nonzeros"][5:9]), "change in original internal organs")
            require((qc["nonzeros"][9] > 0) == (material in ("core","both"))
                    and (qc["nonzeros"][10] > 0) == (material in ("mixed10","layer10","both")),
                    "arm material switch")
            if task["shape"] == "reference" and material == "soft":
                require(not any(qc["delta_nonzeros"]), "reference must be unchanged")
            if task["shape"] != "junction":
                require(not any(qc["delta_nonzeros"][3:5]), "out-of-region change")


class Worker:
    def __init__(self, inputs):
        self.inputs = inputs
        self.grid = self.old = None

    def __call__(self, task, work, tick):
        key, shape = task["key"], task["shape"]
        if self.grid is None or self.grid.key != key:
            self.grid = self.old = None
            gc.collect()
            self.grid = Grid(task["subject"], task["level"], self.inputs)
            self.old = soft_basis(self.grid.x, self.grid.local, self.grid.z)
            for mode in VARIANTS:
                for idx, k in enumerate(self.old[:3]):
                    diff = k - self.grid.base[mode][idx]
                    require(np.max(np.abs(diff.data), initial=0) < 1e-12, "arm support mismatch")
        b = self.grid
        geo, v = b.verify_shape(shape, task["geometry"])
        form = Form(b, geo, v, self.old)
        results = {}
        for mode, suffix in (("fresh", ""), ("inherit", "_inherit")):
            bone, fat = geo["bone"+suffix], geo["fat"+suffix]
            for material in MATERIALS:
                if room(OUT):
                    raise OSError("resource reserve")
                meta = request(task, mode, material, self.inputs)
                require(meta["base_sha"] == b.records[mode]["sha"], "base operator checksum")
                d = form.matrices(material, bone, fat)
                expected = form.expected(b.exterior[mode], material, bone, fat)
                results[material+"_"+mode] = emit(OUT/key, work, meta, b.base[mode], d, form.x, expected)
                del d
        require(geometry_stamp(b.subject, b.level, shape, b.info["sha"]) == task["geometry"],
                "geometry changed during assembly")
        return results


def main(selected=None):
    pinned_code()
    inputs = plan_inputs()
    jobs = plan(inputs)
    worker = Worker(inputs)
    def verify(task, result):
        accept(task, result, inputs)
    root, state = queue.execute(OUT / "queue_fine", jobs, worker, verify,
                                resource=room, select=selected)
    print(root.name, state, flush=True)
    for name in state:
        if state[name] == "rejected":
            print(name, read(root / name / "rejected.json"), flush=True)
    require(set(state.values()) == {"ok"}, "incomplete fine operators")
    print("accepted", len(state)*10, "files. Peak", memory(), "MiB", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--only", nargs="+", help="e.g. U1_L1_reference")
    main(cli.parse_args().only)
