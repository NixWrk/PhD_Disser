"""Run series III geometry checks and integer queue bookkeeping. No solve mode."""
import argparse
from collections import Counter
import csv
import io
import platform

from arm_data import (Anatomy, ES, FIXED, HERE, MANIFEST, MODES, PRIVATE, STATUS, TABLES,
                      digest, encode, load_archive, near, normalized, np, queue, require, series)
from design import compare, contrasts, design_rows, dry, leads, matched_pairs, sessions, tasks
from recipes import PARTS, blocks, densities, historical


def version_inputs():
    code = [HERE / name for name in ("prepare.py", "arm_data.py", "recipes.py", "design.py",
                                      "outcomes.py")]
    code += [ES / name for name in ("series/queue_ctl.py", "series/experiment.py",
            "series/shoulders.py", "series/contact_set.m", "paired/pads.py", "paired/arms.py",
            "paired/run.py", "paired/report.py", "paired/arm_faces.m", "placements/sheets.py",
            "arms/scenarios.py", "arms/sources.py", "../scorpion_20261214/limits.py")]
    return {str(p.relative_to(ES)).replace(chr(92), "/"): digest(normalized(p)) for p in code}


def csv_bytes(rows):
    rows = list(rows)
    buf = io.StringIO(newline="")
    out = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for r in rows:
        require(list(r) == out.fieldnames, "CSV schema")
        for value in r.values():
            if isinstance(value, float):
                require(np.isfinite(value), "nonfinite export")
        out.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in r.items()})
    return buf.getvalue().encode()


def volume_effects(rows):
    for subject in ("U1", "U2"):
        for spec in contrasts():
            result = dict(subject=subject, contrast=spec["name"])
            for part in ("soft_ml", "bone_ml", "fat_ml", "distal_ml", "delta_all_ml", "delta_join_ml",
                         "fat_I_ml", "fat_V_ml", "fat_rest_ml"):
                data = {r["shape"] + "_" + r["material"]: r[part] for r in rows
                        if r["subject"] == subject}
                effects = compare(data, spec)
                require(effects is not None, "missing geometry")
                if "joint" in effects:
                    near(effects["joint"], effects["additive"] + effects["interaction"], "sum")
                result[part] = effects["interaction" if spec["q11"] else "change"]
                if part in ("bone_ml", "fat_ml"):
                    for kind in ("joint", "additive"):
                        result[kind + "_" + part] = effects.get(kind, "")
            near(result["distal_ml"], sum(result[t + "_ml"] for t in ("soft", "bone", "fat")),
                 "contrast closure")
            yield dict(**result, effect="interaction" if spec["q11"] else "change")


def check_blocks(model, planned):
    """Consume the lazy stream on a real transition. No stiffness matrix is built."""
    t, = [v for v in planned if v["id"] == model.subject + "_A_T4_junction_both"]
    totals = Counter()
    for side, sign, idx, xyz, cells, w in blocks(model, t):
        require((w > 0).all() and (w <= 1).all() and cells.shape == (len(w), 4), "P1 subset")
        totals[side, sign] += float(w.sum())
    for side in ("R", "L"):
        near(totals[side, 1], totals[side, -1], "replaced element count")
    return sum(round(totals[s, 1]) for s in ("R", "L"))


def inputs():
    import scipy
    import shapely
    archive = load_archive()
    base = leads()
    links = sessions(base)
    planned = tasks(base, links)
    repo = version_inputs()
    data, sources = [], {}
    for subject in ("U1", "U2"):
        model = Anatomy(subject, *archive)
        sources[subject] = {k: v["sha"] for k, v in model.files.items()}
        for shape in FIXED:
            data.extend(model.audit(shape))
        print(subject, "contacts", len(model.pads), "junction union", check_blocks(model, planned),
              flush=True)
        del model
    require(len(data) == 60, "incomplete LR")
    require(version_inputs() == repo, "code changed while preparing")
    plan = dict(stage="III_geometry_only", status=STATUS, device="Scorpion", frequency=100000,
                level=0, release=MANIFEST, inputs=sources, tables=TABLES, code=repo,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                shapely=shapely.__version__, profile=series.PROFILE, registry=series.SHA,
                materials=PARTS, rho={mode: densities(mode) for mode in MODES},
                steps={"base": 0, "heart_down": -series.STEP}, base_edge="heart",
                external_required=["I_verified", "II_matched_refinement", "CT_review", "III_authorization"],
                trials=links, tasks=planned, geometry=digest(encode(data)))
    return plan, data


def prepare(export=False):
    plan, rows = inputs()
    geo = {(r["subject"], r["shape"], r["material"]): r for r in rows}
    require(len(geo) == len(rows), "duplicate geometry")
    version = queue.validate_plan(plan)
    print("III preparation", version, flush=True)
    old = historical()
    results = {"volumes": rows, "contrasts": list(contrasts()), "volume_effects": list(volume_effects(rows)),
               "pair_matches": list(matched_pairs(leads())),
               "prior": old}
    out, state = dry(PRIVATE / "dry", plan, geo)
    print("preparation", dict(Counter(state.values())), "new electrical solutions", 0, flush=True)
    expected = {t["id"]: "excluded" if t["hold"] else "ok" for t in plan["tasks"]}
    if state != expected:
        # queue_ctl already preserved failures / blocked dependents and specific exceptions.
        raise RuntimeError("incomplete preparation, see private dry status")
    results["design"] = list(design_rows(plan, state))
    products = {name + ".csv": csv_bytes(items) for name, items in results.items()}
    for name, payload in products.items():
        queue.write(out / name, payload)
        require((out / name).read_bytes() == payload, "local output")
    queue.write(out / "summary.json", encode(dict(version=version, status=STATUS,
                counts=dict(Counter(state.values())), new_electrical_solutions=0,
                products={k: digest(v) for k, v in products.items()})))
    if export:
        dst = HERE / "tables"
        dst.mkdir(exist_ok=True)
        for name, payload in products.items():
            require(not (dst / name).exists() or normalized(dst / name) == payload,
                    "table already exists with different contents")
        for name, payload in products.items():
            if not (dst / name).exists():
                queue.write(dst / name, payload)
    return version


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export", action="store_true", help="copy checked anonymous CSVs once")
    prepare(cli.parse_args().export)
