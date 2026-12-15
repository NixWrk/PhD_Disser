"""Read-only scoring-side audit of the geometric IV release, never imported by the fit."""
from catalog import CT, STATUS, checksum, read, require
from audit import close, key, references


def verify_geometry():
    labels = references()
    folder = CT / "motion_series"
    boundary = folder / "boundary.csv"
    fractions = folder / "fractions.csv"
    stamps = [checksum(p) for p in (boundary, fractions)]
    changes = {(key(r), r["version"]): r for r in read(CT / "exchange/changes.csv")
               if r["scope"] == "inside"}
    seen = set()
    for row in read(boundary):
        k = key(row)
        require(k not in seen and row["status"] == STATUS, "IV geometry key")
        seen.add(k)
        close(labels[k]["dt_ms"], row["dt_ms"])
        close(labels[k]["H"], row["dH_ml"])
        close(float(row["occupied_ml"])-float(row["released_ml"]), row["dH_ml"])
    require(seen == set(labels), "missing transition")
    seen.clear()
    for row in read(fractions):
        k = key(row), row["version"]
        require(k not in seen and row["status"] == STATUS, "IV fraction key")
        seen.add(k)
        close(changes[k]["df_all"], row["residual_blood"])
        close(changes[k]["df_none"], row["residual_nonblood"])
    require(seen == set(changes) and len(seen) == 20, "incomplete fractions")
    require(stamps == [checksum(p) for p in (boundary, fractions)], "changed IV geometry")
    return stamps


if __name__ == "__main__":
    print("IV geometry 10, fractions 20, no electrical inputs", *verify_geometry())
