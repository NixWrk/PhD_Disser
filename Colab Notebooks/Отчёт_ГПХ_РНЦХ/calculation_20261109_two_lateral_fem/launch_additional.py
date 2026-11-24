"""Прямые проверки меньших объёмов и нулевого предела после основной задачи."""
import os,subprocess,sys,time
from prepare_two_lateral import HERE,ROOT,OUT,read,write,sha
sub=sys.argv[1];assert sub in ['nik','georg']
job=read(OUT/f'jobs_{sub}.json')['jobs'][0]
baseline=OUT/'fem'/(job['id']+'.json');assert baseline.exists()
plan=OUT/'additional_geometry'/sub/'plan.local.json';assert plan.exists()
source=ROOT/'Experiments/scorpion_20261022/derived/exploratory/fem_smart_20261026'/sub/'heart_pilot/assemble_wholeheart_ct_q4096/parts.mat'
zero=OUT/f'zero_config_{sub}.json'
write(zero,dict(root=str(ROOT),job=job,baseline_file=str(baseline),original_CT_parts=str(source),
    original_CT_parts_sha256=sha(source),output=str(OUT/'direct_nodes'/sub/'zero_volume_limit.json')))
env=dict(os.environ,MATLAB_PREFDIR=str(OUT/('prefs_'+sub)),TEMP=str(OUT/('temp_'+sub)),TMP=str(OUT/('temp_'+sub)))
q=lambda p:str(p).replace('\\','/').replace("'","''")
command=['C:/PC/Matlab/2025b/bin/matlab.exe','-batch',f"cd('{q(HERE)}');run_additional_geometry('{q(plan)}');run_zero_limit('{q(zero)}');"]
state=dict(participant=job['participant_code'],started_unix_s=time.time(),status='running',command=command)
with (OUT/f'additional_{sub}.log').open('a',encoding='utf-8') as log:
    p=subprocess.Popen(command,cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    state['pid']=p.pid;write(OUT/f'additional_process_{sub}.json',state)
    print('Дополнительные узлы:',job['participant_code'],'PID',p.pid,flush=True);rc=p.wait()
state.update(status='completed' if rc==0 else 'failed',exit_code=rc,finished_unix_s=time.time());write(OUT/f'additional_process_{sub}.json',state)
print(state['participant'],state['status'],flush=True);sys.exit(rc)
