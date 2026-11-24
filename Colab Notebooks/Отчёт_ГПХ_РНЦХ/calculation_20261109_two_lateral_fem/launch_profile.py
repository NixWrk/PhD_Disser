"""Профиль невязки у достигнутой границы сопротивления лёгкого."""
import os,subprocess,sys,time
from prepare_two_lateral import HERE,ROOT,OUT,read,write
sub=sys.argv[1];assert sub in ['nik','georg']
job=read(OUT/f'jobs_{sub}.json')['jobs'][0];baseline=OUT/'fem'/(job['id']+'.json')
d=read(baseline)
assert abs(d['fit']['rho_ohm_m'][1]-100)<.01,'Profile nodes must be revised for another active bound'
path=OUT/f'profile_config_{sub}.json'
write(path,dict(root=str(ROOT),job=job,baseline_file=str(baseline),output=str(OUT/f'bound_profile_{sub}.json'),lung_nodes_ohm_m=[12,50]))
env=dict(os.environ,MATLAB_PREFDIR=str(OUT/('prefs_'+sub)),TEMP=str(OUT/('temp_'+sub)),TMP=str(OUT/('temp_'+sub)))
q=lambda p:str(p).replace('\\','/').replace("'","''")
command=['C:/PC/Matlab/2025b/bin/matlab.exe','-batch',f"cd('{q(HERE)}');run_bound_profile('{q(path)}');"]
state=dict(participant=job['participant_code'],started_unix_s=time.time(),status='running',command=command)
with (OUT/f'profile_{sub}.log').open('a',encoding='utf-8') as log:
    p=subprocess.Popen(command,cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    state['pid']=p.pid;write(OUT/f'profile_process_{sub}.json',state)
    print('Профиль:',job['participant_code'],'PID',p.pid,flush=True);rc=p.wait()
state.update(status='completed' if rc==0 else 'failed',exit_code=rc,finished_unix_s=time.time());write(OUT/f'profile_process_{sub}.json',state)
print(state['participant'],state['status'],flush=True);sys.exit(rc)
