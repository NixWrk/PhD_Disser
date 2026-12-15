import shutil
import subprocess
from inputs import os, sys, ROOT, WORK, RUN, inventory


def matlab(stage):
    assert stage in ("audit", "primary", "variation", "check", "pair", "second")
    if os.name == "nt":
        checked = subprocess.check_output(
            ["tasklist.exe", "/FI", "IMAGENAME eq MATLAB.exe", "/FO", "CSV", "/NH"]
        )
        if b'"matlab.exe"' in checked.lower():
            raise RuntimeError("Wait for the other MATLAB job")

    def quote(path):
        return "'" + str(path).replace("'", "''") + "'"

    cmd = f"addpath({quote(RUN)});cem_skt({quote(WORK)},{quote(stage)});"
    subprocess.run(
        [shutil.which("matlab"), "-wait", "-logfile", str(WORK / (stage + ".log")), "-batch", cmd],
        cwd=ROOT,
        check=True,
        env=os.environ,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


if __name__ == "__main__":
    inventory()
    for stage in sys.argv[1:]:
        matlab(stage)
