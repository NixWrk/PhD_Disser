"""Run one stage in an isolated workspace. No changes to the earlier simulations."""
from pathlib import Path
import os
import json
import subprocess
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'geometry'))
from landmarks import read, sha, PRIVATE, SAVED, ROOT, check_reference, require
sys.path.insert(0,str(HERE.parents[1]/'scorpion_20261214'))
from limits import anchor, classify, PROFILE, SHA

WORK = PRIVATE / 'paired'
KERNEL = ROOT / 'MATLAB_TRKG4_real_subjects/src/trkg4_lateral_cem_response.m'


def config():
    classify(anchor, mode="primary", frequency_hz=100000, device="Scorpion")
    jobs = []
    for name,subj in [('georg','U2'),('nik','U1')]:
        base = SAVED/name
        audit = read(PRIVATE/(name+'.local.json'))
        check_reference(name,audit["source_lps_mm"],audit["arm_lps_mm"],audit["roles"])
        folder = base/'materials'
        prep = read(folder/'preparation.local.json')
        require(sha(folder/'preparation.local.json') == audit["preparation"], "source changed")
        cfg = read(folder/'contacts.local.json')
        tt, = [e for e in cfg['scenarios'] if e['id']=='L60_TT1x1_ttrkg']
        i,j = tt['drive_groups']
        v,w = tt['measure_groups']
        require([tt['groups'][key][0] for key in [i,v,w,j]] == audit['arm_ids'], "arm sign")
        job = dict(subject=subj,groups=[i,v,w,j,"A","M","N","B"],placement=audit["placement_sha256"])
        for k,f in [('mesh',folder/'mesh.mat'),('cem',base/'cem/cem_contacts.mat'),
                    ('parts',base/'electrical/prepared_materials.mat'),
                    ('frac',folder/'fractions_q4096.mat'),('frac_low',folder/'fractions_q1024.mat')]:
            job[k]=str(f)
            job[k+'_sha']=sha(f)
            if k in ('mesh','frac','frac_low'):
                require(prep['products'][f.name]==job[k+'_sha'], k)
        job['answers']=[str(base/f'electrical/answer_L60_TT1x1_q{q}_inhale.local.json') for q in (1024,4096)]
        job['answer_sha']=[sha(Path(f)) for f in job['answers']]
        jobs.append(job)
    return dict(root=str(ROOT),work=str(WORK),rho=list(anchor),profile=PROFILE,registry=SHA,
                kernel=sha(KERNEL),jobs=jobs)


def matlab(stage, plan):
    import psutil
    require(psutil.virtual_memory().available > 19*1024**3, 'insufficient free memory')
    scope=WORK/('runtime_'+plan.stem)
    for folder in ('temp','prefs'):
        (scope/folder).mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,MATLAB_PREFDIR=str(scope/'prefs'),TEMP=str(scope/'temp'),TMP=str(scope/'temp'))
    quote=lambda p:"'"+str(p).replace("'","''")+"'"
    cmd=f"addpath({quote(HERE)});{stage}({quote(plan)});"
    log=WORK/(stage+'_'+str(time.time_ns())+'.log')
    print(log,flush=True)
    subprocess.run([shutil.which("matlab"),"-wait","-logfile",str(log),"-batch",cmd],
                   cwd=ROOT,check=True,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))


def freeze(p,obj):
    data=json.dumps(obj,ensure_ascii=False,indent=1).encode('utf-8')
    if not p.exists():
        with p.open('xb') as f:
            f.write(data)
    require(p.read_bytes()==data, "changed run definition: "+p.name)


if __name__=="__main__":
    WORK.mkdir(exist_ok=True,parents=True)
    plan=WORK/'control.local.json'
    freeze(plan,config())
    matlab("replay_arms",plan)
