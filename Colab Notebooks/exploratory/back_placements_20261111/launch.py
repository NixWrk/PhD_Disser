"""Launch one bounded MATLAB stage, with private local preferences and logs."""
import argparse
import os
import shutil
import subprocess
import time
from prepare import ROOT,PIPE,WORK,write


def launch(subject,stage,subdir=None):
    folder=WORK/subject
    if subdir:folder/=subdir
    for sub in ('preferences','temp'):(folder/sub).mkdir(exist_ok=True)
    env=os.environ.copy();env.update(MATLAB_PREFDIR=str(folder/'preferences'),TEMP=str(folder/'temp'),TMP=str(folder/'temp'))
    quote=lambda x:"'"+str(x).replace("'","''")+"'"
    command=(f"addpath({quote(PIPE/'src')}); trkg4_back_controls({quote(folder/'plan.local.json')});" if stage=='controls' else
        f"addpath({quote(PIPE/'src')}); trkg4_back_comparison({quote(folder/'plan.local.json')},{quote(stage)});")
    attempt=len(list(folder.glob(stage+'_launcher_*.log')))+1
    start=time.monotonic()
    with (folder/f'{stage}_launcher_{attempt}.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen([shutil.which('matlab'),'-wait','-logfile',str(folder/f'{stage}_matlab_{attempt}.log'),'-batch',command],
            stdout=log,stderr=subprocess.STDOUT,env=env,cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
        write(folder/f'{stage}_process.local.json',dict(pid=process.pid,attempt=attempt,command=command))
        print(subject,stage,'PID',process.pid,flush=True);code=process.wait()
    write(folder/f'{stage}_exit.local.json',dict(exit_code=code,seconds=time.monotonic()-start))
    print(subject,stage,'exit',code,flush=True)
    if code:raise RuntimeError((folder/f'{stage}_matlab_{attempt}.log').read_text(encoding='utf-8',errors='replace')[-2000:])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('subject',choices=['nik','georg']);p.add_argument('stage',choices=['contacts','all','controls']);p.add_argument('--subdir');a=p.parse_args();launch(a.subject,a.stage,a.subdir)
