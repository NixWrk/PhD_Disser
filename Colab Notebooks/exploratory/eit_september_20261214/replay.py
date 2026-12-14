"""Replay in a private working directory. Inputs and runtime products never enter Git."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

CODE = Path(__file__).resolve().parent
WORK = CODE.parents[1] / ".notebook-runs" / CODE.name


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["mesh", "frames", "solo", "solve", "check", "export", "damping"])
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    work = args.work.resolve(strict=True)
    env = os.environ.copy()
    for name, (path, size, sha) in json.loads((work / "sources.local.json").read_text("utf8")).items():
        target = work / name
        if name.endswith(".stl"):
            if not target.is_file():
                target = Path(path)
            env["EIT_" + Path(name).stem.upper()] = str(target)
        with target.open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        if target.stat().st_size != size or digest != sha:
            raise ValueError(f"input changed: {name}")
    prefs = work / ("prefs_" + args.stage)
    prefs.mkdir(exist_ok=True)
    env.update(EIT_CODE=str(CODE), EIT_PYTHON=sys.executable, EIT_WORK=str(work),
               MATLAB_PREFDIR=str(prefs))
    env["EIT_EIDORS"] = str(Path(env["EIT_EIDORS"]).resolve(strict=True))
    cmd = ("addpath(getenv('EIT_CODE'));cd(getenv('EIT_WORK'));maxNumCompThreads(6);"
           "set(0,'DefaultFigureVisible','off');addpath(fullfile(pwd,'PrepareSTLModel'));"
           "pstl_setup_eidors(getenv('EIT_EIDORS'));addpath(fullfile(pwd,'CompartmentReconstruction'),'-begin');"
           "eidors_msg('log_level',1);replay_" + ("frames(8)" if args.stage=="solo" else args.stage+"()") + ";")
    result = subprocess.run([shutil.which("matlab"), "-wait", "-logfile", str(work / (args.stage + ".log")),
                             "-batch", cmd], cwd=work, env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    sys.exit(result.returncode)


if __name__ == "__main__":
    run()
