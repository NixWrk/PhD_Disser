"""Ограниченное прямое продолжение: новые положительные узлы на прежней сетке.

Узлы задаются явно по электрическому результату; КТ-УО не читается.
"""
import argparse,copy,importlib.util,json,os,subprocess,sys
from ecg_pipeline import HERE,ROOT,OLDER,OUT,read,write,sha,parent,runpath

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_id');p.add_argument('participant',choices=['У1','У2'])
    p.add_argument('--factors',nargs='+',type=float,required=True);p.add_argument('--reason',required=True)
    p.add_argument('--matlab',default='C:/PC/Matlab/2025b/bin/matlab.exe');args=p.parse_args()
    if not 1<=len(args.factors)<=3 or any(not 0<f<=8 for f in args.factors):raise ValueError('От 1 до 3 положительных узлов; граница тела проверяется производителем')
    parent();run=runpath(args.run_id);basecfg=read(run/'fem_config.local.json')
    original=next(j for j in basecfg['subjects'] if j['participant_code']==args.participant)
    if any(abs(f-n['volume_factor'])<1e-10 for f in args.factors for n in original['nodes']):raise ValueError('Узел уже имеется в основной проверке')
    key=__import__('hashlib').sha256(json.dumps(args.factors).encode()).hexdigest()[:10]
    rounddir=run/args.participant/'continuation'/key
    if rounddir.exists():raise FileExistsError('Продолжение уже существует; не перезаписывать')
    rounddir.mkdir(parents=True);geometry=rounddir/'geometry';geometry.mkdir()
    producer=OLDER/'exploratory/extended_volume/extend_prepare.py'
    spec=importlib.util.spec_from_file_location('ecg_geometry_reuse',producer);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.HERE=geometry;source_subject=original['evidence']['source_subject']
    write(rounddir/'reason.json',dict(reason=args.reason,factors=args.factors,CT_targets_used=False,producer_sha256=sha(producer)))
    module.prepare(source_subject,args.factors)
    plan=geometry/source_subject/'plan.local.json';meta=read(plan)
    for name in ['prefs','temp']:(rounddir/name).mkdir()
    env=dict(os.environ,MATLAB_PREFDIR=str(rounddir/'prefs'),TEMP=str(rounddir/'temp'),TMP=str(rounddir/'temp'))
    q=lambda v:str(v).replace('\\','/').replace("'","''")
    def matlab(command,log):
        with log.open('w',encoding='utf-8') as stream:
            r=subprocess.run([args.matlab,'-batch',command],cwd=HERE,env=env,stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if r.returncode:raise RuntimeError('Продолжение не завершено: '+str(log))
    matlab(f"cd('{q(HERE)}');assemble_ecg_fractions('{q(plan)}','{q(ROOT)}');",rounddir/'assembly.log')
    job=copy.deepcopy(original);job['nodes']=[];job['output']=str(rounddir/'direct')
    for v in meta['variants']:
        if v['q']!=4096:continue
        report=plan.parent/('assembled_'+v['id'])/'assembly.json';result=read(report)
        row=next(r for r in meta['geometry']['rows'] if r['id']==v['id'])
        job['nodes'].append(dict(id=v['id'],volume_factor=v['factor'],V_ml=row['target_heart_volume_ml'],V_integrated_FEM_ml=row['integrated_heart_volume_ml'],
            kind='matrix',parts_file=str(report.with_name('parts.mat')),parts_sha256=result['parts_sha256']))
    cfg=rounddir/'fem_config.local.json';write(cfg,dict(root=str(ROOT),threads=2,subjects=[job],parent_config_sha256=sha(run/'fem_config.local.json')))
    matlab(f"cd('{q(HERE)}');run_ecg_nodes('{q(cfg)}','{args.participant}');",rounddir/'direct.log')
    write(rounddir/'completed.json',dict(config=str(cfg),config_sha256=sha(cfg),parent_config_sha256=sha(run/'fem_config.local.json')))
    print('Продолжение завершено; повторите collect:',args.run_id)

if __name__=='__main__':main()
