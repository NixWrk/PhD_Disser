"""Зависимые дополнительные узлы после профиля одного участника."""
import subprocess,sys,time
from prepare_two_lateral import HERE,OUT,read
sub=sys.argv[1];start=time.time()
while time.time()-start<7200:
    try:
        d=read(OUT/f'profile_process_{sub}.json')
        if d['status']=='failed':raise RuntimeError('Profile failed')
        if d['status']=='completed':break
    except (FileNotFoundError,ValueError):pass
    time.sleep(2)
else:raise TimeoutError('Profile did not complete')
subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/'launch_additional.py'),sub],cwd=HERE,check=True)
subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/'refresh_status.py'),'Дополнительные малые объёмы и нулевой предел завершены.'],cwd=HERE,check=True)
