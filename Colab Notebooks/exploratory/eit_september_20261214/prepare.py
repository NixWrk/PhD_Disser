"""Pin the two MATLAB modules and eight local inputs in an empty private run directory."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from replay import CODE, WORK

sys.path.insert(0, str(CODE.parents[1]))
from tools.study_cache import resolve

MODULES = {"PrepareSTLModel": "ce07e0f09a7f7937e69bb0f40e7e9af99f55f50d",
           "CompartmentReconstruction": "b3287e666b2398e40874fcb39aaf6018bbca8573"}
INPUTS = {"rec06.eit", "rec08.eit", "belt06.csv", "belt08.csv", "torso.stl", "lungs.stl",
          "blood.stl", "bones.stl"}


def prepare(pipeline, manifest, work, offline):
    inputs = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if set(inputs) != INPUTS:
        raise ValueError(f"Expected {sorted(INPUTS)}")
    if work.exists():
        raise FileExistsError("Use a new private run directory")
    work.mkdir(parents=True)
    for project, revision in MODULES.items():
        data = subprocess.check_output(["git", "--no-lazy-fetch", "-C", str(pipeline / project),
                                        "archive", "--format=zip", revision])
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for name in archive.namelist():
                if name.endswith((".m", ".py")):
                    archive.extract(name, work / project)
    paths = {}
    for alias, item in inputs.items():
        src = Path(item["source"])
        local = [Path(p) for p in item.get("local", [])]
        key = item["sha256"]
        path = resolve(src, key, work.parent / "cache", local, offline=offline)
        # STL stays at the verified local path. MATLAB needs canonical names
        # only for the tiny belt CSVs and voltage records.
        if not alias.endswith(".stl"):
            path = shutil.copyfile(path, work / alias)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != key:
                raise ValueError(alias)
        paths[alias] = [str(path.absolute()), path.stat().st_size, key]
    (work / "sources.local.json").write_text(json.dumps(paths, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(**vars(args))
