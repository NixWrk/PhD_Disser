"""Предварительная проверка частей, возобновление и общая приёмка штатным runner."""
from pathlib import Path
import sys, os, time, subprocess, shutil, uuid, psutil
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
from probe import FIELD, DRIVER, LEDGER, QUEUE, read
from kernel import kernel
from pair import verify

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/"weekend")]
import field_unlimited as original
from field7 import runner as r
from field7.runner import check, sha, digest, snapshot, write_once


def validate_part(path,req,ksha):
    ans,stamp=snapshot(path)
    verify(req,ans,digest(req),ksha)
    check(sha(path.parent/"request.json")==digest(req),"request")
    check(not path.with_name("response.json.pending").exists(),"pending")
    return stamp


def receipt(path,req,ksha,approval,gid):
    stamp=validate_part(path,req,ksha)
    data=dict(response=stamp,request=digest(req),kernel=ksha,plan=approval,group=gid)
    write_once(path.with_name("part.json"),data)
    return data


def previous(folder,requests,ksha,approval,gid):
    found={}
    for part in folder.glob("*/*/part.json"):
        rec,_=snapshot(part)
        if rec.get("kernel")!=ksha or rec.get("plan")!=approval: continue
        path=part.with_name("response.json")
        key=snapshot(part.with_name("request.json"))[0]["batch_id"]
        if key not in requests:continue
        check(receipt(path,requests[key],ksha,approval,gid)==rec,"receipt")
        if key in found:check(sha(found[key])==sha(path),"divergent parts")
        found[key]=path
    return found


def launch(home,plan,group_id,approval,requests,matlab_sha):
    slot=list(map(int,os.environ["CT_CORES"].split(",")))
    r.authorize(home,plan,approval,group_id)
    block,=[b for b in plan["groups"] if b["id"]==group_id]
    check(home==FIELD and block["group"]=="approx" and approval==read(LEDGER/"queue.json",QUEUE)["plan"],"scope")
    exe=shutil.which("matlab")
    code=home/"batch7.m"
    check(exe and sha(exe)==matlab_sha and sha(code)==DRIVER==plan["versions"]["driver_sha"]
          and code.read_bytes()==r.driver(),"version")
    check(psutil.virtual_memory().available>=10*2**30 and shutil.disk_usage(home).free>20*2**30,"resources")
    folder=home/"_jobs"/group_id
    work=folder/uuid.uuid4().hex[:12]
    check(work.resolve().is_relative_to(home),"scope")
    fast=kernel()
    ksha=r.h(fast)
    check(ksha==os.environ["CT_KERNEL"],"kernel changed")
    for key,req in requests.items():
        check(key in block["batch_ids"] and block["requests"][key]==digest(req)
              and r.grouped(req)[:20]==group_id,"job")
    results=previous(folder,requests,ksha,approval,group_id)
    jobs=[]
    fresh={}
    for key,req in requests.items():
        if key in results:continue
        p=work/str(len(jobs))/"request.json"
        write_once(p,req)
        jobs.append(dict(file=str(p),sha=digest(req)))
        fresh[key]=p.with_name("response.json")
    if not fresh:return results
    write_once(work/"local7.m",fast)
    bundle=work/"bundle.json"
    spec=dict(jobs=jobs,code=DRIVER,kernel_sha=ksha,paired=False,core=r.p.CORE_SHA,
              driver=sha(r.a.DRIVER),driver6=sha(r.k.DRIVER),root=str(r.p.ROOT),version="field7.1",
              plan=str(home/"plan.json"),authorized=True,approved_sha=approval)
    write_once(bundle,spec)
    env=dict(os.environ)
    for name in ("MATLAB_PREFDIR","TEMP","TMP"):
        d=work/name
        d.mkdir()
        env[name]=str(d)
    def quote(path):return "'"+str(path).replace("'","''")+"'"
    line=f"addpath({quote(home)});addpath({quote(work)});local7({quote(bundle)});"
    args=[exe,"-wait","-singleCompThread","-logfile",str(work/"matlab.log"),"-batch",line]
    def collect():
        for key,p in fresh.items():
            if key not in results and p.exists():
                check(sha(work/"local7.m")==ksha and sha(bundle)==digest(spec),"source")
                receipt(p,requests[key],ksha,approval,group_id)
                results[key]=p
    with (work/"console.log").open("xb") as log:
        proc=subprocess.Popen(args,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            while proc.poll() is None:
                collect()
                try:
                    owner=psutil.Process(proc.pid)
                    procs=[owner,*owner.children(recursive=True)]
                    for child in procs:
                        if child.name().lower()=="matlab.exe" and child.memory_info().rss>100e6:
                            if child.cpu_affinity()!=slot:child.cpu_affinity(slot)
                            check(child.cpu_affinity()==slot,"child affinity")
                    used=sum(x.memory_info().rss for x in procs)
                    check(used<14*2**30 and psutil.virtual_memory().available>3*2**30,"memory")
                except psutil.NoSuchProcess:pass
                time.sleep(2)
            collect()
        except BaseException:
            if proc.poll() is None:
                for x in reversed(psutil.Process(proc.pid).children(recursive=True)):
                    try:x.terminate()
                    except psutil.NoSuchProcess:pass
                proc.terminate()
                proc.wait(timeout=30)
            raise
    check(proc.returncode==0 and set(results)==set(requests) and sha(bundle)==digest(spec)
          and sha(code)==DRIVER and sha(work/"local7.m")==ksha and sha(home/"plan.json")==approval,"job")
    for key,path in results.items():receipt(path,requests[key],ksha,approval,group_id)
    return results

if __name__=="__main__":
    slot=list(map(int,os.environ["CT_CORES"].split(",")))
    psutil.Process().cpu_affinity(slot)
    check(psutil.Process().cpu_affinity()==slot,"affinity")
    r.launch=launch
    original.field()
