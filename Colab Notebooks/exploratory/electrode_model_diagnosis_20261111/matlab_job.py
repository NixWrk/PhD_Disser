"""Bounded canonical MATLAB job launcher; no detached computations."""
import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path
from common import ROOT,PIPE,read,write


def launch(function,jobfile):
    jobfile=Path(jobfile).resolve();j=read(jobfile);folder=Path(j['work']);folder.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    for sub in ['preferences','temp']:(folder/sub).mkdir(exist_ok=True)
    env.update(MATLAB_PREFDIR=str(folder/'preferences'),TEMP=str(folder/'temp'),TMP=str(folder/'temp'))
    quote=lambda x:"'"+str(x).replace("'","''")+"'"
    command=f"addpath({quote(PIPE/'src')}); {function}({quote(jobfile)});"
    attempt=len(list(folder.glob('launcher_*.log')))+1;start=time.monotonic()
    with (folder/f'launcher_{attempt}.log').open('w',encoding='utf-8') as log:
        proc=subprocess.Popen([shutil.which('matlab'),'-wait','-logfile',str(folder/f'matlab_{attempt}.log'),'-batch',command],
            env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        write(folder/'process.local.json',dict(pid=proc.pid,attempt=attempt));print(function,proc.pid,flush=True);code=proc.wait()
    write(folder/'exit.local.json',dict(exit_code=code,seconds=time.monotonic()-start));print('exit',code,flush=True)
    if code:raise RuntimeError((folder/f'matlab_{attempt}.log').read_text(encoding='utf-8',errors='replace')[-2500:])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('function');p.add_argument('jobfile');a=p.parse_args();launch(a.function,a.jobfile)
