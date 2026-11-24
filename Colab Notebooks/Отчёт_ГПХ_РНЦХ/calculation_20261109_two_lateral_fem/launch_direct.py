"""Новые прямые отклики при прежних геометрических матрицах и новой базе ρ."""
from pathlib import Path
import json,os,subprocess,sys,time
from prepare_two_lateral import HERE,ROOT,OLD,OUT,read,write,sha
sub=sys.argv[1];assert sub in ['nik','georg']
job=read(OUT/f'jobs_{sub}.json')['jobs'][0]
baseline=OUT/'fem'/(job['id']+'.json');assert baseline.exists()
variants=[]
for result in sorted((OLD/'exploratory/extended_volume'/sub).glob('checked_*/result.json')):
    d=read(result);p=result.with_name('parts.mat')
    actual=sha(p);assert actual==d['parts_sha256']
    variants.append(dict(id=d['variant']['id'],volume_factor=d['variant']['factor'],parts_file=str(p),parts_sha256=actual,
        evidence=dict(source_result=str(result),source_result_sha256=sha(result))))
assert len(variants)==4
out=OUT/'direct_nodes'/sub;out.mkdir(exist_ok=True)
cfg=out/'config.local.json';write(cfg,dict(root=str(ROOT),job=job,baseline_file=str(baseline),output=str(out),variants=variants))
env=dict(os.environ,MATLAB_PREFDIR=str(OUT/('prefs_'+sub)),TEMP=str(OUT/('temp_'+sub)),TMP=str(OUT/('temp_'+sub)))
q=lambda p:str(p).replace('\\','/').replace("'","''")
command=['C:/PC/Matlab/2025b/bin/matlab.exe','-batch',f"cd('{q(HERE)}');run_saved_nodes('{q(cfg)}');"]
state=dict(participant=job['participant_code'],started_unix_s=time.time(),status='running',command=command)
with (OUT/('direct_'+sub+'.log')).open('a',encoding='utf-8') as log:
    p=subprocess.Popen(command,cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    state['pid']=p.pid;write(OUT/f'direct_process_{sub}.json',state)
    print('Прямые узлы:',job['participant_code'],'PID',p.pid,flush=True);rc=p.wait()
state.update(status='completed' if rc==0 else 'failed',exit_code=rc,finished_unix_s=time.time());write(OUT/f'direct_process_{sub}.json',state)
print(state['participant'],state['status'],flush=True);sys.exit(rc)
