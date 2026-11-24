"""Последовательные зависимые этапы для одного участника; другие участники независимы."""
import subprocess,sys,time
from prepare_two_lateral import HERE,OUT,read
sub=sys.argv[1];assert sub in ['nik','georg']
def await_state(path):
    started=time.time()
    while time.time()-started<7200:
        try:
            d=read(path)
            if d['status']=='completed':return
            if d['status']=='failed':raise RuntimeError(str(path))
        except (FileNotFoundError,ValueError):pass
        time.sleep(2)
    raise TimeoutError(str(path))
def run(name,*args):subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/name),*args],cwd=HERE,check=True)
await_state(OUT/f'process_{sub}.json')
direct=OUT/f'direct_process_{sub}.json'
if direct.exists():await_state(direct)
else:run('launch_direct.py',sub)
run('refresh_status.py','Расширенные прямые узлы текущего участника завершены; сравнение прежних диапазонов запускается отдельно.')
narrow=OUT/f'narrow_process_{sub}.json'
if narrow.exists():await_state(narrow)
else:run('launch_narrow.py',sub)
run('refresh_status.py','Контроль двух записей при прежних диапазонах завершён; далее профиль невязки у технической границы.')
profile=OUT/f'profile_process_{sub}.json'
if profile.exists():await_state(profile)
else:run('launch_profile.py',sub)
run('refresh_status.py','Прямые узлы, контроль прежних диапазонов и профиль невязки текущего участника завершены.')
print('Все зависимые FEM-этапы завершены:',{'nik':'У1','georg':'У2'}[sub],flush=True)
