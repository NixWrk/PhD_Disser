"""Покрытие временных пар для одной конкретной области real7 по описям."""
from collections import Counter
from pathlib import Path

if __package__:
    from . import catalog as c, field
else:
    import catalog as c
    import field

NAMES = {"real": "parents", "final": "final", "preview": "preview"}
BASE_RECEIPT = "7f10180739ee9815d4f980ce607d422b0489ddf98dc164dd08716e20edf120e5"
METHODS = "6502ecb52d37ba6bfe490d1c618fd320983a3a9ad63a0742e48fd0007e0a1c1a"
SERIAL = "75b01a979ed56513fce66143ba6eb5194b0e36ecba0130e49c1fda2344832772"


def binding(path, domain, ph, groups):
    parent = c.BASE/"real7/private"
    name = "index" if domain == "strict" else "expanded"
    path = Path(path)
    c.require(path.is_absolute() and path.parent.parent == parent and path.parent.name in NAMES
              and path.name == name + ".json" and path.resolve() == path, "index_path")
    version = path.parent.name
    receipt, h = c.read(path.parent/"receipt.json", BASE_RECEIPT if version == "real" else None)
    stamp = receipt["program"]
    c.require(len(stamp) == 64 and all(t in "0123456789abcdef" for t in stamp), "program_hash")
    archived = parent/"versions"/(stamp+".py")
    source = archived if archived.exists() else c.BASE/"real7/prepare.py"
    c.require(c.digest(source.read_bytes()) == stamp and receipt["methods"] == METHODS
              and receipt["release"] == c.CHECKS and receipt["serial"] == SERIAL, "geometry_version")
    index = field.geometries(path)
    c.require(receipt["parents_sha"] == ph and receipt["count"] == sum(map(len, groups.values()))
              and receipt["status"] == c.STATUS and receipt["files"][name] == index[1],
              "geometry_receipt")
    return dict(index=index, domain=domain, parents_sha=ph, geometry=version, receipt_sha=h,
                program_sha=receipt["program"], preview=version == "preview")


def check_block(block, expected, domain):
    actual = c.unique((s["key"], s) for s in block["steps"])
    refused = c.unique((s["key"], s) for s in block["rejected"])
    c.require(not (actual.keys() & refused.keys()) and actual.keys() | refused.keys() == set(expected)
              and block["subject"] == block["anchor"][:2] and block["rr"] == int(block["anchor"][-1])
              and block["status"] == c.STATUS and not block.get("reasons")
              and block["base_region"]["sha"] == block["base_region_sha"]
              and 0 < block["base_cells"] <= block["cells"], "geometry_keys")
    if domain == "strict":
        c.require(block["region"]["sha"] == block["base_region_sha"] and
                  block["base_cells"] == block["cells"] and block["zero_sha"] == block["new_zero_sha"],
                  "strict_origin")
    diff = c.number(block["extra_zero_fraction"])
    c.require(0 <= diff <= 1 and (diff == 0 or domain == "expanded" and block["points"] == 1024),
              "added_zero")
    for key, step in actual.items():
        spec = expected[key]
        item = dict(step, volume_ml=step["actual_ml"], zero=spec["zero"])
        field.check_state(item, spec, step)
        c.require(domain == "expanded" or step["extra_hits"] == 0, "support")
    for key, x in refused.items():
        field.match(x, expected[key], ("index", "pct", "pair", "variant"), "refused_key")
        c.require(x["reasons"] and (expected[key]["screen"] == "clear" or
                  expected[key]["screen"] in x["reasons"]), "unknown_rejection")
    return actual


def coverage(ctx, states, pairs, groups, emit, counts):
    """На каждую сетку отдельно, затем пересечение по всем четырём повторам VI."""
    blocks = ctx["index"][0]
    by_grid = {}
    seen = set()
    for grid, block in blocks.items():
        if block["group"] != "real":
            continue
        anchor = block["anchor"]
        ref = check_block(block, states[anchor]["real"], ctx["domain"])
        zero = next(iter(states[anchor]["real"]))
        c.require(next(iter(ref)) == zero and ref[zero]["sha"] == block["new_zero_sha"], "anchor")
        models = {}
        seen.add(grid)
        if ctx["geometry"] != "real":
            key = (*grid[:-1], "approx")
            other = blocks[key]
            seen.add(key)
            field.match(block, other, ("region", "base_cells", "cells", "new_zero_sha"),
                        "mixed_support")
            specs = {k: v for k, v in states[anchor]["approx"].items() if k != zero}
            models = check_block(other, specs, ctx["domain"])
        valid, comparisons = set(), set()
        counts["geometry_grids"] += 1
        counts["real_steps"] += len(ref)
        counts["real_excluded"] += len(block["rejected"])
        counts["changed_added_fraction"] += int(block["extra_zero_fraction"] > 0)
        for token, p in pairs.items():
            if p["anchor"] != anchor:
                continue
            ok = p["a"] in ref and p["b"] in ref
            selected = []
            if ok:
                valid.add(token)
                counts["geometry_pairs"] += 1
                if p["steps"] == 1 and models:
                    for m in c.controls(p):
                        if m["scheduled"] and all(token+"__"+m[k] in models for k in ("base", "variant")):
                            selected.append(m["variant"])
                            if m["kind"] == "model":
                                comparisons.add((token, m["variant"]))
                            counts["geometry_"+m["kind"]] += 1
            emit(dict(anchor=anchor, level=block["level"], points=block["points"],
                      mesh_sha=block["mesh_sha"], region_sha=block["region"]["sha"],
                      zero_sha=block["new_zero_sha"], pair=token, start_ok=int(p["a"] in ref),
                      stop_ok=int(p["b"] in ref), available=int(ok), variants="|".join(selected)))
        by_grid[grid] = valid, comparisons
    c.require(set(blocks) == seen, "orphan_geometry")
    used, complete, comparable = set(), Counter(), Counter()
    for (anchor, _, _), family in groups.items():
        coverage_sets = []
        for p in family.values():
            q, _ = c.read(Path(p["folder"])/"request.json", p["request_sha"])
            grid = field.geometry_key(p, q["files"], "real")
            used.add(grid)
            coverage_sets.append(by_grid[grid])
        complete.update(set.intersection(*(s[0] for s in coverage_sets)))
        comparable.update(set.intersection(*(s[1] for s in coverage_sets)))
        counts["family_pair_total"] += sum(p["anchor"] == anchor for p in pairs.values())
    c.require(used == set(by_grid), "unused_grid")
    counts["family_pair_complete"] = complete.total()
    counts["unique_pairs_complete"] = len(complete)
    if ctx["geometry"] != "real":
        counts["family_models_complete"] = comparable.total()
        counts["unique_models_complete"] = len(comparable)
