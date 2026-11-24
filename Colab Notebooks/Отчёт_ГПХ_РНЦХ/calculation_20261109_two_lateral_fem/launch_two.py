"""Локальный запуск MATLAB с изолированными журналами и временными файлами."""
from pathlib import Path
import json,os,subprocess,sys,time
HERE=Path(__file__).resolve().parent
OUT=HERE/'exploratory'
sub=sys.argv[1]
assert sub in ['nik','georg']
for name in ['prefs_'+sub,'temp_'+sub]:(OUT/name).mkdir(exist_ok=True)
env=dict(os.environ,MATLAB_PREFDIR=str(OUT/('prefs_'+sub)),TEMP=str(OUT/('temp_'+sub)),TMP=str(OUT/('temp_'+sub)))
q=lambda p:str(p).replace('\\','/').replace("'","''")
command=['C:/PC/Matlab/2025b/bin/matlab.exe','-batch',f"cd('{q(HERE)}');run_two_lateral('{q(OUT/('jobs_'+sub+'.json'))}');"]
state=dict(command=command,started_unix_s=time.time(),status='running',participant={'nik':'У1','georg':'У2'}[sub])
with (OUT/('baseline_'+sub+'.log')).open('a',encoding='utf-8') as log:
    proc=subprocess.Popen(command,cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    state['pid']=proc.pid
    (OUT/('process_'+sub+'.json')).write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Запущен',state['participant'],'PID',proc.pid,flush=True)
    rc=proc.wait()
state.update(exit_code=rc,finished_unix_s=time.time(),status='completed' if rc==0 else 'failed')
(OUT/('process_'+sub+'.json')).write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
print(state['participant'],state['status'],flush=True)
sys.exit(rc)
