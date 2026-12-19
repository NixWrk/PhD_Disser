"""СКТ3.6. Изолированная повторная проверка принятых состояний на CPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
RUN="4de91dbb1ed3f7859a07"
LEDGER=BASE/"weekend/private"/RUN
FIELD=BASE/"field7/private"/RUN
QUEUE="943108b022efbe7eeb7efefe611713c8d56cd24c8b8a1d6c3df4c021d20a1241"
DRIVER="63d12924a4f1e419cd9f18c951a7be1315bac6892b33fe86f72c3ce054827be4"
OUT=HERE/"private"
PILOTS=(180,181,182,183)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path,sha=None):
    if sha is not None and digest(path)!=sha:
        raise ValueError(path.name)
    return json.loads(path.read_bytes())

def make_driver():
    path=FIELD/"batch7.m"
    if digest(path)!=DRIVER:
        raise ValueError("driver")
    src=path.read_text(encoding="utf-8")
    initial=src[:src.index("card=str2double")]
    initial=initial.replace("function batch7(file)","function bench(file)")
    initial=initial.replace("U0(perm,:)=L'\\(L\\rhs(perm,:));",
                            "forward=L\\rhs(perm,:); U0(perm,:)=L'\\forward;")
    initial+="""
tail=forward(inside,:);
r=H*U0-rhs;
r0.inside=r(id,:);
r0.outside=norm(r(outer,:),'fro')^2;
norm_rhs=norm(rhs,'fro');
clear forward r
"""
    loop=src[src.index("for k=1:numel(requests)",src.index("counter=0;")):src.index("        found=0;")]
    loop=loop.replace("    for j=1:numel(p.steps)", """
    answer=jsondecode(fileread(fullfile(fileparts(job.file),'response.json')));
    assert(strcmp(answer.input_sha,job.sha) && strcmp(answer.group_sha,state.code));
    keys=string({p.steps.key});
    pick=[1,2,find(endsWith(keys,'__native_VTRD'),1),...
        find(endsWith(keys,'__ellipsoid_VTRD'),1),find(endsWith(keys,'__sphere_VT'),1)];
    assert(numel(pick)>=4);
    for j=pick
        ts=tic;""")
    return initial+loop+(HERE/"port_tail.m.in").read_text(encoding="utf8")+"\n"+src[src.index("function [G,id]=regionGradient"):]

def approved(i,gid,unit):
    cp=read(LEDGER/f"case{i:04d}.json")
    if not (cp["passed"] and unit["group"]=="approx" and unit["control"]):
        raise ValueError("not a control")
    for path in (FIELD/"_jobs"/gid).glob("*/bundle.json"):
        bundle=read(path)
        if len(bundle["jobs"])!=4:
            continue
        if not all(Path(j["file"]).with_name("response.json").exists() for j in bundle["jobs"]):
            continue
        for j in bundle["jobs"]:
            p=Path(j["file"])
            request=read(p,j["sha"])
            k=request["batch_id"]
            if k not in unit["ids"]:
                raise ValueError("unit")
            saved=read(FIELD/k/"approx/accepted.json",cp["answers"][k])
            if (saved["request_sha"]!=j["sha"] or saved["response_sha"]!=digest(p.with_name("response.json"))
                or saved["driver_sha"]!=DRIVER):
                raise ValueError("signature")
        return path
    raise ValueError(gid)

def run():
    queue=read(LEDGER/"queue.json",QUEUE)
    out=OUT/sys.argv[1]
    out.mkdir(parents=True,exist_ok=False)
    (out/"bench.m").write_text(make_driver(),encoding="utf8")
    groups=[]
    for i in PILOTS:
        unit=queue["units"][i]
        for gid in unit["jobs"]:
            path=approved(i,gid,unit)
            groups.append((i,gid,path))
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for i,gid,path in groups:
        while psutil.virtual_memory().available<15*2**30:
            time.sleep(4)
        folder=out/gid
        folder.mkdir()
        env=dict(os.environ,MATLAB_PREFDIR=str(folder/"pref"),TEMP=str(folder),TMP=str(folder))
        (folder/"pref").mkdir()
        def quote(p):
            return "'"+str(p).replace("'","''")+"'"
        line=f"addpath({quote(FIELD)});addpath({quote(out)});bench({quote(path)})"
        with (folder/"trace.txt").open("xb") as log:
            proc=subprocess.run(["matlab","-wait","-singleCompThread","-batch",line],
                    env=env,cwd=folder,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        if proc.returncode or "DONE" not in (folder/"trace.txt").read_text(errors="ignore"):
            raise RuntimeError(gid)
        print(i,gid,"ok",flush=True)

if __name__=="__main__":
    if len(sys.argv)!=2 or not sys.argv[1].isalnum():
        raise ValueError("new run name")
    run()
