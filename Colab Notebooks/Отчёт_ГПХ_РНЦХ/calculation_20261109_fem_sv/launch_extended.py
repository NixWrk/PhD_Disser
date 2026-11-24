"""Run direct extended-volume checks sequentially, isolated inside this packet."""
from pathlib import Path
import os,sys,json,time,subprocess
HERE=Path(__file__).resolve().parent
sub=sys.argv[1]
if sub not in ['nik','georg']:raise ValueError('Expected nik or georg')
out=HERE/'exploratory';plan=out/'extended_volume'/sub/'plan.local.json'
assert plan.exists()
env=dict(os.environ);env.update(MATLAB_PREFDIR=str(out/'prefs'),TEMP=str(out/'temp'),TMP=str(out/'temp'))
q=lambda p:str(p).replace('\\','/').replace("'","''")
command=['C:/PC/Matlab/2025b/bin/matlab.exe','-batch',f"cd('{q(HERE)}');run_extended('{q(plan)}');"]
state=dict(subject=sub,command=command,started_unix_s=time.time(),status='running')
with (out/f'extended_{sub}.log').open('a',encoding='utf-8') as log:
    p=subprocess.Popen(command,cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    state['pid']=p.pid;(out/f'extended_{sub}_process.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
    rc=p.wait()
state.update(exit_code=rc,finished_unix_s=time.time(),status='completed' if rc==0 else 'failed')
(out/f'extended_{sub}_process.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
print(state,flush=True);sys.exit(rc)
