"""Две записи, прежние диапазоны: самостоятельное нелинейное FEM-решение."""
import os,subprocess,sys,time
from prepare_two_lateral import HERE,OUT,OLD,read,write
sub=sys.argv[1];assert sub in ['nik','georg']
cfg=read(OUT/f'jobs_{sub}.json');job=cfg['jobs'][0]
job['id']=f'{sub}_two_lateral_narrow_H1.35'
job['lower_rho_ohm_m']=[2,2];job['upper_rho_ohm_m']=[3,12]
prior=read(OLD/'exploratory/fem'/f'{sub}_F2_H1.35.json')
job['initial_rho_ohm_m']=prior['fit']['rho_ohm_m'][:2]
job['initial_source']='Прежняя оценка используется только как начальная точка; целевая функция включает ровно две записи'
job['bound_source']='Контрольный сценарий прежних диапазонов [2,3] и [2,12] Ом·м; не индивидуальные ограничения'
path=OUT/f'jobs_narrow_{sub}.json';write(path,cfg)
env=dict(os.environ,MATLAB_PREFDIR=str(OUT/('prefs_'+sub)),TEMP=str(OUT/('temp_'+sub)),TMP=str(OUT/('temp_'+sub)))
q=lambda p:str(p).replace('\\','/').replace("'","''")
command=['C:/PC/Matlab/2025b/bin/matlab.exe','-batch',f"cd('{q(HERE)}');run_two_lateral('{q(path)}');"]
state=dict(participant=job['participant_code'],started_unix_s=time.time(),status='running',command=command)
with (OUT/f'narrow_{sub}.log').open('a',encoding='utf-8') as log:
    p=subprocess.Popen(command,cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    state['pid']=p.pid;write(OUT/f'narrow_process_{sub}.json',state)
    print('Прежние диапазоны:',job['participant_code'],'PID',p.pid,flush=True);rc=p.wait()
state.update(status='completed' if rc==0 else 'failed',exit_code=rc,finished_unix_s=time.time());write(OUT/f'narrow_process_{sub}.json',state)
print(state['participant'],state['status'],flush=True);sys.exit(rc)
