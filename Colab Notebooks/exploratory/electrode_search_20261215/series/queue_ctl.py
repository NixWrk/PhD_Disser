"""Single local writer. A committed result must pass both identity and domain checks."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import uuid

import psutil


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(x):
    return (json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",",":"))+"\n").encode()


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data, replace=False):
    """Flush before a same-volume rename. Single writer required for updates."""
    if path.exists() and not replace:
        require(path.read_bytes()==data, "changed immutable file "+path.name)
        return
    tmp=path.with_name(path.name+"."+uuid.uuid4().hex+".part")
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


@contextlib.contextmanager
def lock(root):
    root.mkdir(exist_ok=True,parents=True)
    with (root/"writer.lock").open("a+b") as f:
        if f.tell()==0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def supervised(argv, cwd, env, seconds, tick, interval=15):
    """Only descendants of this attempt are stopped. No global process termination."""
    until=time.monotonic()+seconds
    if os.name=="nt":
        import win32job as job
        import win32process as proc
        import win32event as event
        group=job.CreateJobObject(None,"")
        child=thread=None
        try:
            k=job.JobObjectExtendedLimitInformation
            info=job.QueryInformationJobObject(group,k)
            info["BasicLimitInformation"]["LimitFlags"] |= job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            job.SetInformationJobObject(group,k,info)
            flags=subprocess.CREATE_NO_WINDOW | 4 | 0x400  # suspended, Unicode environment
            child,thread,_,_=proc.CreateProcess(None,subprocess.list2cmdline(argv),None,None,
                                                False,flags,env,str(cwd),proc.STARTUPINFO())
            try:
                job.AssignProcessToJobObject(group,child)
            except BaseException:
                import win32api
                win32api.TerminateProcess(child,1)
                raise
            proc.ResumeThread(thread)
            while True:
                left=until-time.monotonic()
                if left<=0:
                    raise TimeoutError("deadline")
                result=event.WaitForSingleObject(child,max(1,int(1000*min(interval,left))))
                if result==event.WAIT_OBJECT_0:
                    return proc.GetExitCodeProcess(child)
                require(result==event.WAIT_TIMEOUT,"wait failed")
                tick()
        finally:
            group.Close()
            if thread is not None:thread.Close()
            if child is not None:child.Close()
    p=subprocess.Popen(argv,cwd=cwd,env=env,start_new_session=True)
    try:
        while True:
            left=until-time.monotonic()
            if left<=0:raise TimeoutError("deadline")
            try:return p.wait(timeout=min(left,interval))
            except subprocess.TimeoutExpired:tick()
    finally:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()


def room(root):
    if shutil.disk_usage(root).free < 10*1024**3:
        return "disk"
    if psutil.virtual_memory().available <= 19*1024**3:
        return "memory"
    if any((p.info["name"] or "").casefold() in {"matlab","matlab.exe"} for p in psutil.process_iter(["name"])):
        return "other_matlab"
    return ""


def validate_plan(plan):
    seen=set()
    for task in plan["tasks"]:
        key=task["id"]
        require(re.fullmatch(r"[a-zA-Z0-9_-]+",key) and key not in seen,"bad task id")
        require(set(task.get("after",[])) <= seen,"dependency missing or not earlier")
        seen.add(key)
    require(seen,"empty plan")
    return digest(encode(plan))


def execute(root,plan,work,accept,*,resource=None,wait_s=900,attempts=2,limit_s=21600,select=None):
    """Use a lock across packages, including the final validation/commit window."""
    with lock(root):
        return run_locked(root,plan,work,accept,resource,wait_s,attempts,limit_s,select)


def run_locked(root,plan,work,accept,resource,wait_s,attempts,limit_s,select):
    version=validate_plan(plan)
    out=root/version
    out.mkdir(exist_ok=True)
    write(out/"plan.json",encode(plan))
    tasks=[q for q in plan["tasks"] if select is None or q["id"] in select]
    state={q["id"]:"pending" for q in tasks}
    require(len(tasks)>0 and (select is None or set(state)==set(select)) and
            all(d in state for t in tasks for d in t.get("after",[])),"incomplete subset")
    end=time.monotonic()+limit_s

    def note(key,stage,why=""):
        state[key]=stage
        item=dict(time=time.time(),id=key,state=stage,detail=why)
        with (out/"events.jsonl").open("ab") as f:f.write(encode(item))
        write(out/"status.json",encode(dict(version=version,latest=item,jobs=state)),True)

    def verify(q,file):
        value=read(file)
        require(value["version"]==version and value["id"]==q["id"],"wrong identity")
        require(digest(encode(value["payload"]))==value["sha256"],"invalid checksum")
        accept(q,value["payload"])
        return value

    for task in tasks:
        key=task["id"]
        folder=out/key
        folder.mkdir(exist_ok=True)
        dst=folder/"accepted.json"
        if task.get("hold"):
            note(key,"excluded",task["hold"])
            continue
        if any(state[dep]!="ok" for dep in task.get("after",[])):
            note(key,"blocked","prerequisite")
            continue
        if dst.exists():
            try:
                verify(task,dst)
            except Exception as exc:
                note(key,"invalid",str(exc))
            else:note(key,"ok","verified cache")
            continue
        if (folder/"rejected.json").exists():
            note(key,"rejected","previous scientific rejection")
            continue
        last=0
        while (folder/f"try{last+1}").exists():
            last+=1
        # A completed, durable payload can be recovered after interruption before final rename.
        saved=folder/f"try{last}"/"checked.json"
        if last and saved.is_file():
            try:
                verify(task,saved)
                write(dst,saved.read_bytes())
            except Exception as exc:note(key,"invalid",str(exc))
            else:note(key,"ok","recovered")
            continue
        if last>=attempts:
            note(key,"failed","attempt limit")
            continue
        for n in range(last+1,attempts+1):
            if (root/"STOP").exists() or time.monotonic()>=end:
                note(key,"paused","stop or series deadline")
                return out,state
            if resource:
                start=time.monotonic()
                while problem:=resource(root):
                    note(key,"waiting",problem)
                    if time.monotonic()-start>=wait_s or time.monotonic()>=end or (root/"STOP").exists():
                        note(key,"paused",problem)
                        return out,state
                    time.sleep(min(15,wait_s))
                if (root/"STOP").exists() or time.monotonic()>=end:
                    note(key,"paused","stop or series deadline")
                    return out,state
            tmp=folder/f"try{n}"
            tmp.mkdir()
            note(key,"running",str(n))
            try:
                payload=work(task,tmp,lambda:note(key,"running",str(n)))
                accept(task,payload)
                row=dict(version=version,id=key,payload=payload,sha256=digest(encode(payload)))
                write(tmp/"checked.json",encode(row))
                verify(task,tmp/"checked.json")
                write(dst,encode(row))
                note(key,"ok")
                break
            except (TimeoutError,ConnectionError) as exc:
                note(key,"retry" if n<attempts else "failed",str(exc))
            except OSError as exc:
                note(key,"paused",str(exc))
                return out,state
            except Exception as exc:
                write(folder/"rejected.json",encode(dict(reason=str(exc),attempt=n)))
                note(key,"rejected",str(exc))
                break
    return out,state
