"""Bounded restart of the same version. No scheduler installation, no network."""
from pathlib import Path
import argparse
import os
import re
import sys
import time

from queue_ctl import lock, supervised

HERE=Path(__file__).resolve().parent
BASE=HERE/"private"
DEADLINE=7*3600


def run(stage,version,*,spawn=supervised,sleep=time.sleep,base=BASE):
    if stage not in ("pilot","base","factors","replay"):
        raise ValueError("invalid scope")
    args=[sys.executable,"-B","-u","-X","utf8",str(HERE/"batch.py"),stage]
    if stage!="replay":
        if not re.fullmatch("[a-f0-9]{64}",version or ""):raise ValueError("explicit plan digest")
        args.extend(["--version",version])
    stop=base/"runs/STOP"
    with lock(base/"supervisor"):
        for restart in range(3):
            if stop.exists():return 3
            if restart:
                sleep(60*restart)
                if stop.exists():return 3
            try:
                code=spawn(args,HERE,dict(os.environ),DEADLINE,lambda:None)
            except TimeoutError:
                code=124
            with (base/"supervisor/history.log").open("a",encoding="utf-8") as f:
                f.write(f"{time.time():.0f} {stage} {version or '-'} {restart+1} {code}\n")
            if code in (0,2):return code
        return code


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["replay","pilot","base","factors"])
    p.add_argument("--version")
    a=p.parse_args()
    sys.exit(run(a.stage,a.version))
