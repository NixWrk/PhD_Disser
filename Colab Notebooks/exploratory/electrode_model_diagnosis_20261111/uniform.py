"""Matched finite-electrode diagnostic on the previously accepted CT meshes."""
import argparse
import os
import shutil
import subprocess
import time
from common import ROOT,PIPE,WORK,BACK,BACK_SUBDIR,read,write,sha


def run(subject):
    folder=WORK/subject/'uniform';folder.mkdir(parents=True,exist_ok=True)
    planfile=BACK/subject/BACK_SUBDIR[subject]/'plan.local.json';p=read(planfile)
    scenarios=list(p['scenarios'])
    for mode in ['fat_contrast_removed','nonlung_homogeneous']:
        for s in p['scenarios'][:3]:
            rho=s['rho_ohm_m'].copy();rho[4]=rho[0]
            if mode=='nonlung_homogeneous':rho[2]=rho[3]=rho[0]
            scenarios.append(dict(name=mode+'_'+s['name'],rho_ohm_m=rho,
                interpretation='controlled forward contrast removal; not the inverse soft/fat merging hypothesis'))
    jobfile=folder/'job.local.json'
    job=dict(plan_file=str(planfile),plan_sha256=sha(planfile),work=str(folder),scenarios=scenarios)
    if jobfile.exists():assert read(jobfile)==job
    else:write(jobfile,job)
    env=os.environ.copy()
    for sub in ['preferences','temp']:(folder/sub).mkdir(exist_ok=True)
    env.update(MATLAB_PREFDIR=str(folder/'preferences'),TEMP=str(folder/'temp'),TMP=str(folder/'temp'))
    quote=lambda x:"'"+str(x).replace("'","''")+"'"
    command=f"addpath({quote(PIPE/'src')}); trkg4_back_uniform_flux({quote(jobfile)});"
    attempt=len(list(folder.glob('launcher_*.log')))+1;start=time.monotonic()
    with (folder/f'launcher_{attempt}.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen([shutil.which('matlab'),'-wait','-logfile',str(folder/f'matlab_{attempt}.log'),'-batch',command],
            env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        write(folder/'process.local.json',dict(pid=process.pid,attempt=attempt));print(subject,'uniform',process.pid,flush=True)
        code=process.wait()
    write(folder/'exit.local.json',dict(exit_code=code,seconds=time.monotonic()-start));print(subject,'exit',code,flush=True)
    if code:raise RuntimeError((folder/f'matlab_{attempt}.log').read_text(encoding='utf-8',errors='replace')[-2000:])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('subject',choices=['nik','georg']);a=p.parse_args();run(a.subject)
