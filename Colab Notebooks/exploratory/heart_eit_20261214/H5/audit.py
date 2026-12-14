"""Read-only comparison with historical fits and source manifests."""
from evaluate import *

def csvrows(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

def archive():
    old=NB/'exploratory/eit_september_20261214'
    hist=[]
    for row in csvrows(old/'quality.csv'):
        r=row['record']; stage=int(row['step']); key=(r,str(stage))
        prev=next(x for x in csvrows(old/'layouts.csv') if (x['record'],x['step'])==key)
        current=next(x for x in csvrows(old/'e04/quality.csv') if
                     (x['record'],x['step'])==key and x['variant']=='fat_box')
        fixed=next(x for x in csvrows(old/'e05/sweep.csv') if
                   (x['record'],x['step'])==key and x['mode']=='box' and x['fat_set']=='20')
        f=read_mat(E/f'e05/box/s{stage}_f20.mat')['f']
        ref=read_mat(E/f'frames{r}.mat')
        assert f['frame']==int(row['frame'])
        assert np.array_equal(f['y'],ref['vv'][:,int(f['frame'])-1])
        assert abs(error(f['V_pred'],f['y'])-float(fixed['base_pct']))<1e-8
        hist.append(dict(record='A'+r,step=stage,frame=f['frame'],e03_pct=row['gn_residual_pct'],
                         e03_converged=row['converged'],e03_layout06_pct=prev['layout06_fit_res_pct'],
                         e04_box_pct=current['base_pct'],e04_limits=current['at_bound'],
                         e05_f20_pct=fixed['base_pct'],e05_limits=fixed['active']))
    write('previous.csv',hist)
    coords=[np.loadtxt(E/'arc'/f'belt{r}.csv',delimiter=',') for r in ['06','08']]
    shift=1000*norm(coords[0]-coords[1],axis=1)
    assert np.max(abs(coords[0][:,2]-coords[1][:,2]))<1e-9
    print('A calibration shift (mm) min/median/max',np.percentile(shift,[0,50,100]))
    print('A landmarks x16/x1 error (mm)',[a[[15,0],0]*1e3-[-27.8,31.6] for a in coords])
    log=(B/'belt_calibration_20261209_run3/progress.log').read_text(encoding='utf-8',errors='replace')
    trials=re.findall(r'BELT_CANDIDATE n=(\d+) dz_mm=([+-]\d+) rotation_mm=([+-]\d+) residual_pct=([\d.Inf]+)',log)
    assert len(trials)==66 and 'BELT_COMPLETE' not in log
    print('B run3',len(trials),sum(t[-1]=='Inf' for t in trials))
    for z in ('+0','-20'):
        print('B',z,min((float(cost),int(r)) for _,level,r,cost in trials if level==z))
    base=read_mat(B/'patient_v3/reference_prediction.mat')
    d=read_mat(W/'signals.mat')
    assert norm(base['Vref']-d['B02'].mean(1))<1e-13
    print('B archives',*[error(base['Vpred'],d[name].mean(1)) for name in ['B02','B04']])
    files=[B/'patient_v3'/p for p in ['eit_model.mat','reference_prediction.mat','materials_centroid.mat']]
    files+=[B/'measurement_audit_v1/operators.mat',B/'patient_config_v3.local.json',
            B/'belt_calibration_20261209_run3/progress.local.mat',E/'e04fat/fat.mat']
    files+=[E/'arc'/p for p in ['model06.mat','model08.mat','clean.mat','belt06.csv','belt08.csv',
                                  'PrepareSTLModel/pstl_attach_electrodes.m']]
    files+=[old/'replay_assemble.m',old/'replay_sensitivity.m',old/'e04/e04_fit.m',old/'e04/e04_fat.m',
            NB/'exploratory/scorpion_20261214/eit/belt.py',NB.parent/'MATLAB_TRKG4_real_subjects/tools/pulmovista_measurement_audit.py']
    receipt={str(path):sha(path) for path in files}
    file=W/'sources.local.json'
    if file.exists():
        assert receipt==json.loads(file.read_text(encoding='utf-8'))
    else:
        file.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__': archive()
