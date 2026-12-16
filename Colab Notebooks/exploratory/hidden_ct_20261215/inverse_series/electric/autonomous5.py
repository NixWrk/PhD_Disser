"""Persist across the completion of IV. A closed gate permits no electrical work."""
from pathlib import Path
import sys
import argparse
import time
import subprocess
from collections import Counter

import field5 as f
import bridge5 as b
from field5 import (HERE, PRIVATE, Fields, check, sha, read, write, digest, encode, q, WORK,
                    CT, spec, STEPS, BASES, ROOT, resources, II_QC, two, II)
import inverse5 as inv
import report5 as report

STATE = PRIVATE / "controller"


def signature(fields):
    files = [HERE/name for name in ("autonomous5.py","report5.py","inverse5.py","test5.py")]
    files += sorted(HERE.parent.glob("*.py"))
    return dict(iv=b.V4,fields=fields.version,programs={f.name:sha(f) for f in files},
                dependencies=sha(HERE.parent/"inputs.sha256"),profiles=inv.MODES,
                extra_stages=inv.ISOLATED,trials=inv.TRIALS,python=sys.version,
                numpy=f.np.__version__)


def tests():
    for path in (HERE.parent/"test_series_v.py", HERE/"test5.py"):
        subprocess.run([sys.executable,"-B","-X","utf8",path.name],cwd=path.parent,check=True,timeout=600)


def stop():
    return any(p.exists() for p in (STATE/"STOP", WORK/"STOP", inv.OUT/"STOP", b.INPUT.parent/"STOP"))


def wait_for_iv(version,folder,timeout=14*86400):
    deadline=time.monotonic()+timeout
    initial=None
    while True:
        check(not stop() and time.monotonic()<deadline, "manual stop or deadline")
        state = read(b.INPUT/"status.json")
        check(sha(b.INPUT/"plan.json")==state["version"]==b.V4, "IV changed")
        counts=Counter(state["jobs"].values())
        if counts!=initial:
            initial=counts
            print("IV",time.ctime(),dict(counts),flush=True)
            write(folder/"waiting.json",encode(dict(version=version,iv=b.V4,
                  progress=dict(counts),latest=state["latest"])),replace=True)
        age=time.time()-state["latest"]["time"]
        if counts["paused"] and state["latest"]["detail"] in ("disk","memory","other_matlab"):
            time.sleep(60)
            continue
        if b.status():
            return
        check(age<3*3600, "inactive IV worker")
        time.sleep(30)


def start(action,target):
    fields=Fields()
    sig=signature(fields)
    version=digest(encode(sig))
    print("V",version,"fields",fields.version,"IV",b.V4,flush=True)
    if action=="plan":
        print(len(fields.jobs),"packets",len(inv.TRIALS)*len(fields.cases),"inverse groups",flush=True)
        return
    check(target==version, "different protocol")
    folder=STATE/version
    with q.lock(STATE):
        folder.mkdir(exist_ok=True)
        write(folder/"plan.json",encode(sig))
        try:
            if action=="follow":
                wait_for_iv(version,folder)
            check(b.status(),"IV not ready")
            tests()
            check(not stop() and digest(encode(signature(Fields())))==target, "stale protocol")
            write(folder/"checkpoint.json",encode(dict(iv=b.V4,version=version,stage="audit")),replace=True)
            if action=="audit":
                b.audit()
                return
            # The full receipt, fields, coverage and arithmetic are verified in Fields.unlock().
            # A second launch cannot bypass the audit by reusing the marker above.
            solutions=fields.run()
            check(not stop() and digest(encode(signature(Fields())))==target,"operator or program changed")
            write(folder/"checkpoint.json",encode(dict(version=version,stage="inverse")),replace=True)
            closed=inv.solve(fields,solutions)
            check(digest(encode(signature(Fields())))==target,"revision changed")
            result=report.complete(fields,solutions,closed)
            write(folder/"complete.json",encode(result))
            write(folder/"checkpoint.json",encode(dict(version=version,stage="complete")),replace=True)
        except BaseException as exc:
            write(folder/"checkpoint.json",encode(dict(version=version,stage="stopped",
                reason=type(exc).__name__,time=time.time())),replace=True)
            raise


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("plan","follow","audit","resume"))
    cli.add_argument("--version")
    a=cli.parse_args()
    start(a.action,a.version)
