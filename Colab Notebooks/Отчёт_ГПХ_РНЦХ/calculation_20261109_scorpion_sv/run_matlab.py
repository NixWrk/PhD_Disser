"""Launch the canonical CEM wrapper with preferences/temp/logs inside this run."""
from pathlib import Path
import os, subprocess, json, time, hashlib, sys
import numpy as np
HERE=Path(__file__).resolve().parent
out=HERE/'exploratory'
# Public launcher checks cached results before the historical, SHA-bound driver
# can reuse them. This does not alter the driver that produced the current run.
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
jobs=read(out/'forward_jobs.json')
prep=read(out/'prepared.json')
kernel=Path(jobs['root'])/'MATLAB_TRKG4_real_subjects/src/trkg4_lateral_cem_response.m'
for job in jobs['jobs']:
    existing=out/'fem'/(job['id']+'.json')
    if not existing.is_file():continue
    saved=read(existing)
    if saved['identity']['kernel_sha256']!=sha(kernel):
        raise ValueError('Canonical CEM kernel changed; use a fresh experiment directory')
    if saved['job']!=job:
        raise ValueError('Forward job changed; use a fresh experiment directory')
    for block in job['material_blocks']:
        if sha(Path(block['parts_file']))!=block['sha256']:
            raise ValueError('Material block changed; do not reuse result')
    if sha(Path(job['cem_file']))!=job['cem_sha256']:
        raise ValueError('CEM contacts changed; do not reuse result')
    tissue=next(t for t in prep['tissue_scenarios'] if t['id']==job['tissue_scenario'])
    if not np.allclose(job['rho_ohm_m'][:2],tissue['rho_ohm_m'],rtol=0,atol=1e-12):
        raise ValueError('Prepared baseline changed; regenerate jobs in a fresh directory')
    controls=saved['property_controls'];controls=[controls] if isinstance(controls,dict) else controls
    for control in controls:
        index=int(np.argmin(abs(np.array(prep['phase_rr'])-control['phase_rr'])))
        dl=np.array(tissue['dlogrho'])[:,index]
        expected=np.array(job['rho_ohm_m'],dtype=float)
        expected[[0,4]]*=np.exp(dl[0]);expected[1]*=np.exp(dl[1])
        if not np.allclose(expected,control['rho_ohm_m'],rtol=1e-12,atol=1e-12):
            raise ValueError('Prepared pulse state changed; do not reuse property checks')
if '--check-only' in sys.argv:
    print('Cached CEM inputs, kernel and property states match current preparation')
    raise SystemExit(0)
env=dict(os.environ)
for name in ['prefs','temp']:
    (out/name).mkdir(exist_ok=True)
env.update(MATLAB_PREFDIR=str(out/'prefs'),TEMP=str(out/'temp'),TMP=str(out/'temp'))
quote=lambda p:str(p).replace('\\','/').replace("'","''")
expression=f"cd('{quote(HERE)}');run_forward('{quote(out/'forward_jobs.json')}');"
command=['C:/PC/Matlab/2025b/bin/matlab.exe','-batch',expression]
started=time.time()
with (out/'matlab.log').open('a',encoding='utf-8') as stream:
    proc=subprocess.Popen(command,env=env,stdout=stream,stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),cwd=HERE)
    (out/'matlab_job.json').write_text(json.dumps(dict(command=command,pid=proc.pid,started_unix_s=started,status='running'),indent=2),encoding='utf-8')
    code=proc.wait()
(out/'matlab_job.json').write_text(json.dumps(dict(command=command,started_unix_s=started,finished_unix_s=time.time(),exit_code=code,status='completed' if code==0 else 'failed'),indent=2),encoding='utf-8')
print('MATLAB exit',code,flush=True)
raise SystemExit(code)
