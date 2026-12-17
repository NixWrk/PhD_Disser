"""ЭС3.3. Фиксированные источники VI. Нет импорта программ запуска."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VI = HERE.parent
PRIVATE = HERE / "private"
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VTK_SMP_MAX_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
    os.environ[key] = "1"
if str(VI) not in sys.path:
    sys.path.insert(0, str(VI))

from size import kernel, protocol6 as p  # noqa: E402

check = p.check
check(p.HERE == VI / "size", "size6_origin")
PROOF = "5f8ad2e6244e5a4eba52d3a291a665fdb10d37c7c9f3f01a3e8836c2cb6a18c1"
READY = {
    1: "987eddc7d0e7ca3df3e014e3929e70f1e191a9b179c2da2c68709fb66c4689ae",
    2: "050796a936e885eedfb70590d257f41c822a797a0415e14aa137663bea9f25d2",
}
PARTS = {
    1: "070a4721c61e0b89a607a3ef48a5d202cca026854b0263ed4be17e1b93e5ffed",
    2: "cc82bf96f755b6253338942a2e0c815ccd38220278ad72bb7dc4213c2454e4a7",
}


def source(level):
    check(type(level) is int and level in (1, 2), "level")
    loc = VI / "private/nested" / f"U1_all_L{level}"
    meta = p.pinned(loc / "ready.json", READY[level])
    info = p.pinned(loc / "parts.json", PARTS[level])
    spec = meta["spec"]
    check((spec["person"], spec["group"], spec["level"]) == ("U1", "all", level)
          and info["ready"] and info["subject"] == "U1" and info["level"] == level
          and info["variant"] == "fresh" and info["nodes"] == meta["nodes"]
          and info["mesh_sha"] == meta["sha"] and spec["root"] == info["parent_sha"]
          and meta["quality"]["passed"] and meta["quality"]["all_positive"]
          and meta["surface"]["passed"] and meta["root_surface"]["passed"], "grid_origin")
    for field in ("mesh", "parts"):
        check(Path(info[field]) == loc / (field + ".mat"), "file_location")
    return meta, info


def target(level):
    check(type(level) is int and level in (1, 2), "level")
    return PRIVATE / f"L{level}_from_L{level-1}"


def original_registry():
    candidates = [file for file in (VI / "electric/private/runs").glob("*/verified.json")
                  if p.sha(file) == PROOF]
    check(len(candidates) == 1, "verified_VI")
    path = candidates[0]
    proof = p.pinned(path, PROOF)
    check(proof["version"] == path.parent.name and len(proof["packets"]) == 1728, "verification")
    return path.parent, proof


def codes():
    return {f: p.sha(HERE / f) for f in ("source6.py", "inherit.py")}
