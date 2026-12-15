"""Check or emit de-identified aggregate tables from accepted local products."""
import csv
import io
import sys
import grids as g
import parts


def table(name, rows, check):
    stream = io.StringIO(newline="")
    out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow({k:f"{v:.12g}" if isinstance(v, float) else v for k,v in row.items()})
    path = g.HERE / name
    if check or path.exists():
        g.require(path.read_text(encoding="utf-8") == stream.getvalue(), "mismatch " + name)
    else:
        g.write(path, stream.getvalue().encode())


def main(check=True):
    accepted = parts.main()
    meshes, operators, changes = [], [], []
    for (s, level), group in zip(g.LEVELS, accepted, strict=True):
        folder = g.folder(s, level)
        m = g.read(folder / "ready.json")
        q = m["quality"]
        key = dict(subject=s, level=level)
        meshes.append(dict(**key, contacts=4*len(m["leads"]), flags="|".join(m["flags"]),
                           selected=m["selected_union"], attempts=m["attempts"],
                           nodes=m["nodes"], elements=m["elements"], changed=m["changed"],
                           min_volume_mm3=q["minimum_volume_mm3"], min_ratio=q["mean_ratio_minimum"],
                           max_condition=q["edge_condition_maximum"],
                           max_parent_volume_rel=m["parent_volume_rel"],
                           max_root_volume_rel=m["root_volume_rel"],
                           max_area_rel=m["surface"]["maximum_relative_area_difference"],
                           max_root_area_rel=m["root_surface"]["maximum_relative_area_difference"],
                           max_centroid_mm=m["surface"]["maximum_centroid_difference_mm"],
                           max_root_centroid_mm=m["root_surface"]["maximum_centroid_difference_mm"],
                           split=group["amounts"]["split"], changed_fractions=group["amounts"]["changed_fractions"],
                           inherit_error_ml=group["amounts"]["inherited_error_ml"]))
        for mode, marker in group["markers"].items():
            qc = marker["qc"]
            operators.append(dict(**key, mode=mode, matrices=len(qc["nonzeros"]),
                                  nonzeros=sum(qc["nonzeros"]), row_sum_m=qc["row_sum"],
                                  asymmetry_m=qc["asymmetry"], moment_error_ml=qc["moment_error_ml"]))
        for k, part in enumerate(g.series.PARTS):
            a = group["amounts"]
            changes.append(dict(**key, operator=f"k{k+1}", region=part,
                                fresh_minus_inherit_ml=a["delta_ml"][k],
                                inherit_minus_previous_ml=a["inherit"][k]-a["previous"][k]))
    table("grids.csv", meshes, check)
    table("operators.csv", operators, check)
    table("composition.csv", changes, check)
    print("verified", len(meshes), len(operators), len(changes))


if __name__ == "__main__":
    g.require(sys.argv[1:] in ([], ["--emit"]), "use --emit only for new tables")
    main(check=len(sys.argv) == 1)
