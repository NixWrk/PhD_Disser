"""Приёмка уже проверенного входа VI У1. Никаких запусков или изменений исходного запроса."""
from copy import deepcopy
from pathlib import Path

from .source6 import (p, kernel, check, source, target, original_registry, codes, PARTS, READY)

RECEIPTS = {
    1: "c4a91163e9cd45e404133d57fabbec30c81e715de93b43e89b49a02276cf5853",
    2: "54c633755bab66004c53fa2971f845d85876f388d653384a75039a196758fe58",
}


def receipt(level):
    root = target(level)
    obj = p.pinned(root / "receipt.json", RECEIPTS[level])
    data = obj["payload"]
    check(p.digest(data) == obj["sha"] and data["level"] == level and data["codes"] == codes()
          and data["reference"] == PARTS[level] and data["grid"] == READY[level]
          and data["status"] == p.STATUS and data["variant"] == "immediate_parent", "receipt")
    return data


def identity(r):
    check(isinstance(r, dict) and r.get("study") == "VI" and r.get("confirmed") is True
          and r.get("subject") == "U1" and r.get("anchor") in ("U1_R1", "U1_R2")
          and r.get("points") in p.POINTS and r.get("device") == "Scorpion"
          and r.get("frequency") == 100000 and r.get("rho") == kernel.RHO
          and r.get("steps") == list(p.STEPS) and r.get("status") == p.STATUS, "scope")
    check(r.get("id") == p.digest({k: v for k, v in r.items() if k != "id"}), "request_id")
    check(r["kernel"] == p.CORE_SHA == p.sha(p.CORE) and r["driver"] == p.sha(kernel.DRIVER)
          and r["adapter"] == p.sha(kernel.__file__) and Path(r["root"]) == p.ROOT, "size6")
    _, verified = original_registry()
    stamp = p.digest(r)
    check(any(row["input"] == stamp for row in verified["packets"].values()), "unverified_VI")


def request6(original):
    """Вернуть новый dict для size6, меняя только files.parts и id. Не пишет на диск."""
    identity(original)
    level = original["level"]
    meta, ref = source(level)
    record = receipt(level)
    region = record["regions"][original["anchor"]]
    files = original["files"]
    check(original["nodes"] == meta["nodes"] and
          files["mesh"]["sha"] == ref["mesh_sha"] == record["mesh_sha"] and
          files["parts"]["sha"] == ref["parts_sha"] == record["original_sha"] and
          record["parent"] == (PARTS[1] if level == 2 else ref["parent_sha"]), "mesh_lineage")
    check(original["geometry"] == region["geometry"] and files["region"]["sha"] == region["region"]
          and [files[f"step{i}"]["sha"] for i in range(len(p.STEPS))]
          == region["steps"][str(original["points"])], "heart_identity")
    for item in files.values():
        kernel.file_info(item["path"], item["sha"])
    result = deepcopy(original)
    result["files"]["parts"] = kernel.file_info(target(level) / "parts.mat", record["parts_sha"])
    result.pop("id")
    result["id"] = p.digest(result)
    return result
