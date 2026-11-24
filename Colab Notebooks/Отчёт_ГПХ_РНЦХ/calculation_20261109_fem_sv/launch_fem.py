"""Isolated preferences/temp, canonical solver, logs confined to this packet."""
from pathlib import Path
import os,sys,subprocess,time,json
import hashlib
HERE=Path(__file__).resolve().parent
out=HERE/'exploratory'
# Read-only binding check precedes reuse inside MATLAB. Physics driver is frozen.
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
binding=out/'verified_input_binding.json'
if binding.exists():
    for item in json.loads(binding.read_text(encoding='utf-8')):
        if sha(item['path'])!=item['sha256']:raise ValueError('Bound input changed: '+item['path'])
elif list((out/'fem').glob('*.json')):
    raise ValueError('Run verify.py to bind current inputs before reusing existing results')
env=dict(os.environ)
for n in ['prefs','temp']:(out/n).mkdir(exist_ok=True)
env.update(MATLAB_PREFDIR=str(out/'prefs'),TEMP=str(out/'temp'),TMP=str(out/'temp'))
q=lambda p:str(p).replace('\\','/').replace("'","''")
command=['C:/PC/Matlab/2025b/bin/matlab.exe','-batch',f"cd('{q(HERE)}');run_fem('{q(out/'jobs.json')}');"]
started=time.time()
with (out/'matlab.log').open('a',encoding='utf-8') as log:
    p=subprocess.Popen(command,cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    state=dict(command=command,pid=p.pid,started_unix_s=started,status='running')
    (out/'process.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
    rc=p.wait()
state.update(exit_code=rc,finished_unix_s=time.time(),status='completed' if rc==0 else 'failed')
(out/'process.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
print(state,flush=True)
sys.exit(rc)
