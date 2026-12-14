"""HEIT-R2-H1. Read pinned inputs, never call a fitting pipeline. Run with python -B."""
import os
for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[k] = '1'
import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.io import loadmat

if not __debug__:
    raise RuntimeError('Assertions required')
HERE = Path(__file__).resolve().parent
R = HERE.parent
FIRST = R.parent/'H1'
RUNS = R.parents[2]/'.notebook-runs'
P = RUNS/R.parent.name/'round2'
OUT = P/'H1'
E05 = RUNS/'eit_september_20261214/e05'
OLD = P.parent/'H1'
PUBLIC = {
    "H2": "9b37132c48179e6dc42cf80e8e23679f37baed86c61eab5f0f77e0ab050f9e71",
    "H3": "52104c65bff57ab2095c8c0d0ce10b8db04fc93a343a9e42fabc11b0fecba787",
    "H7": "47340c3ece72b7331051fe5f09100d85590314fd48aa8162ee7a8a6426ca2fd0",
    "H5": "5e66d7d7708165cdc90b7dbedce28bf1a07b93aa57dedaaf527f14b38882cdfe",
    "H6": "04a3d4fdae5d218b5e443639720ff9a8047c11a2b6eff1469322938d7d2d871e",
    "H4": "e9105e8ec3d39f824607cd4054bfe4b667a7f54ce8ce54637f35802c1c4eab77"
}
PRIVATE = {
    'H2':'35dc9758ca68ff75e870bb719312400e87167e31daf095d03b2e27b22154bd59',
    'H3':'83f1b8754ce23e464d46f3e94749549ee8cbae4b3fdf18801f05872d6d09cc64',
    'H7':'847f0ba190d57ff83191f1edf54defebe29a6fdc2500461a61136da1c2665e11',
    'H5':'98b83b97cc01b9550e5789fce457a10bcfba59b7368a9f117acfebeae4d43f65',
    'H6':'545f0e86f5bbf5deaeb95f1a4f859d710d3a365d05a6d58331651ad81ea8340c',
    'H4':'d1ed90c73c230d85ce786a33bae219de7664bf08637541654afa8f80e3ac452a'}
R1 = '69f114ab05f2f38d8a757ca60af1f4e179ea53c997d4b7f8b22a0ecdb40642dd'
OLD_MAP = 'ab7d4febdbc670d9083abdbac17a5f03f8636ceea35007cbb57cbd50555fc21f'
PAIR_SHA = '2be31f602261b36fe11be6c8187d62e482866475f2f290d96afd8e8994795c40'
JUL, SEP = 'EIT_JUL_L','EIT_SEP1_M'
STEPS = (5,7)
LEVELS = (5,10,15,20,25,30,40)


def sha(p):
    with p.open('rb') as src:
        return hashlib.file_digest(src,'sha256').hexdigest()


def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def verify(folder, pin):
    m = folder/'SHA256SUMS.txt'
    assert sha(m)==pin, folder.name
    seen = set()
    for line in m.read_text(encoding='utf8').splitlines():
        target,name = line.split('  ',1)
        assert name==Path(name).name and name not in seen and sha(folder/name)==target, name
        seen.add(name)
    return len(seen)


def module(path):
    spec = importlib.util.spec_from_file_location('r2_h1_'+path.stem,path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def versions():
    rows = []
    job = json.loads((R.parent/'coordinator/jobs.json').read_text(encoding='utf-8-sig'))['H1']
    assert set(job['needs'])==set(PUBLIC)==set(PRIVATE) and job['deliver']=='decision.csv'
    for k in PUBLIC:
        folder = P/k/'private' if k=='H5' else P/k
        n = verify(R/k,PUBLIC[k])
        m = verify(folder,PRIVATE[k])
        result = json.loads((R/k/'RESULT.json').read_text(encoding='utf-8-sig'))
        assert result['task']==k and all(PUBLIC[t]==v for t,v in result['inputs'].items())
        rows.append(dict(task=k,manifest=PUBLIC[k],files=n,private_manifest=PRIVATE[k],
                         private_files=m,verdict=result['verdict']))
    rows.append(dict(task='H1_R1',manifest=R1,files=verify(FIRST,R1),
                     private_manifest=OLD_MAP,private_files='',verdict=''))
    assert sha(OLD/'inputs.local.json')==OLD_MAP and sha(OLD/'pairs_common.csv')==PAIR_SHA
    return rows


def summary(x,rho):
    return float(np.expm1(np.median(x))*rho)


def changes(x,rho):
    return np.expm1(np.asarray(x,float))*rho


def flip(x,y):
    return int(np.sum(np.asarray(x)*np.asarray(y)<0))


def delta_stats(x,rho,y,rho2):
    assert len(x)==len(y)>0
    a,b = changes(x,rho),changes(y,rho2)
    pp = changes(y,100)-changes(x,100)
    return dict(n=len(a),sign_flips=flip(x,y),d_abs_median=np.median(b-a),
                d_abs_min=min(b-a),d_abs_max=max(b-a),d_pp_median=np.median(pp),
                d_pp_min=min(pp),d_pp_max=max(pp),
                d_summary_abs=summary(y,rho2)-summary(x,rho),
                d_summary_pp=summary(y,100)-summary(x,100))


def error(obs,err):
    assert sum(obs)>0
    return 100*np.sqrt(sum(err)/sum(obs))


def acquire():
    # The approved upstream input reader validates channel order, reciprocal exclusion,
    # raw EIT hashes, baseline windows and all 110 combinations of operator and window.
    api = module(R/'H4/read_h4.py')
    a4 = module(R/'H4/analysis_h4.py')
    h7, windows, volts, cuts, blocks, ops = a4.get_inputs()
    keep = {w['window_id']:w for w in windows if w['status']=='primary'
            or (w['source_key']=='A08' and w['condition']=='s5')}
    assert len(keep)==6
    cs = {k:c for k,c in api.cases(kind='real',split_type='drive').items()
          if c['window_id'] in keep and (c['scope']=='H2' or
          (c['scope']=='TRAIN' and c['weight']=='pred' and c['detector']=='BP3'
           and c['variant']=='primary' and c['subset']=='all' and c['signal']=='band'))}
    main, train = api.main_cases(),api.main_cases('TRAIN')
    assert set(main)|set(train)<=set(cs)
    g = {(s['case_id'],s['split_id']):s for s in api.groups(cs)}
    assert len(g)==16*len(cs)
    cat = {(s['window_id'],s['variant']):s for s in read(P/'H4/operators.csv')}
    for k,c in cs.items():
        w = keep[c['window_id']]
        assert c['inv_window']==c['window_id'] and c['swap']=='actual'
        assert all(w[f]==c[f] for f in ('series','method','record','condition','status'))
        q = c['inv_window'],c['variant']
        assert all(c[f]==cat[q][f] for f in ('operator_id','fit_id','fit_window','active'))
        assert all(cat[q][f]==v for f,v in ops[q]['meta'].items())
    pairs = defaultdict(list)
    for p in api.pairs(cs,private=P/'H4'):
        cid,s = p['case_id'],p['split_id']
        assert all(p[f]==g[cid,s][f] for f in ('first_frame','last_frame'))
        pairs[cid,s].append(p)
    assert sum(len(pairs[k,s]) for k,s in pairs if k in main)==688
    assert sum(len(pairs[k,s]) for k,s in pairs if k in train)==679
    for (cid,split),rows in pairs.items():
        c = cs[cid]
        src,pp = a4.get_block(blocks,keep[c['window_id']],c['scope'],split,c['detector'],c['subset'])
        assert len(rows)==len(src)==int(g[cid,split]['n'])
        for p,q,ab in zip(rows,src,pp):
            assert all(p[f]==q[f] for f in ('first_frame','last_frame','pair_id','ordinal','bp3_ordinal'))
            assert (int(p['minimum']),int(p['maximum']))==tuple(ab)
    assert pairs.keys()==g.keys()
    return h7,keep,volts,cuts,ops,cs,pairs


def ordered(rr,mode='exact'):
    # No order-based joins. TRAIN permits a new boundary, never just ordinal.
    out = {}
    for p in rr:
        i,j = int(p['minimum']),int(p['maximum'])
        key = (p['split_id'],)
        if mode!='TRAIN':
            key += (p['first_frame'],p['last_frame'])
        if mode=='common5':
            assert p['bp3_ordinal']
            key += (p['bp3_ordinal'],)
        elif mode=='shift':
            key += (p['pair_id'],)
        else:
            key += (i,j)
        assert key not in out
        out[key] = p
    return out


def link(a,b,mode):
    d,e = ordered(a,mode),ordered(b,mode)
    keys = sorted(d.keys() & e.keys())
    if mode!='TRAIN':
        assert len(d)==len(e)==len(keys)
    assert keys
    return [d[k] for k in keys],[e[k] for k in keys]


def measure(rr,field):
    return np.array([float(x[field]) for x in rr])


def analyze_h4(cs,pairs):
    rows, contrasts = [],[]
    cases = {}
    for k,c in cs.items():
        key = tuple(c[f] for f in ('window_id','scope','detector','subset','signal','variant','weight'))
        assert key not in cases
        cases[key]=k
    def cat(k):
        return [v for i in range(1,17) for v in pairs[k,f'T{i:02}']]
    def main(w,scope='H2',m='BP3',subset='all',signal='band',variant='primary',weight='pred'):
        return cases[w,scope,m,subset,signal,variant,weight]
    for w in sorted(set(k[0] for k in cases)):
        base = main(w)
        p = cat(base)
        c = cs[base]
        r = p[0]['rho_H']
        x = measure(p,'H11')
        y = measure(p,'Hprobe')
        t8 = pairs[base,'T08']
        assert len(p)==int(c['n'])
        cost = {}
        for tag in ('00','10','01','11'):
            val = error(measure(p,'obs'),measure(p,'e'+tag))
            assert abs(val-float(c['E'+tag]))<1e-8
            cost['E'+tag]=val
        assert abs(summary(x,r)-float(c['H11_ohm_m']))<1e-10
        assert abs(summary(x,100)-float(c['H11_pct']))<1e-10
        hit = 0
        for s in range(1,17):
            group = pairs[base,f'T{s:02}']
            hit += int(np.median(measure(group,'H11'))*np.median(measure(group,'Hprobe'))<0)
        assert hit==int(c['H_opposite']) and flip(x,y)==int(c['probe_flipH'])
        if c['status']=='primary':
            assert abs(r-4.6488)<1e-10 and min(x)>0
            assert np.median(measure(t8,'Hprobe'))<0<np.median(measure(t8,'H11'))
        rows.append(dict(window_id=w,status=c['status'],case_id=base,n=len(p),rho_H=r,
                         delta=summary(x,r),pct=summary(x,100),delta_min=min(changes(x,r)),
                         delta_max=max(changes(x,r)),pct_min=min(changes(x,100)),
                         pct_max=max(changes(x,100)),flip_13=flip(x,y),opposite_groups=hit,
                         T08_182=summary(measure(t8,'H11'),100),T08_13=summary(measure(t8,'Hprobe'),100),
                         **cost,price_fixed_H=cost['E01']-cost['E11'],
                         price_fixed_F=cost['E10']-cost['E11'],unit_E11=float(cs[main(w,weight='unit')]['E11'])))
        def compare(kind,left,right,mode='exact',field='H11'):
            a,b = link(cat(left),cat(right),mode)
            if mode=='exact':
                assert all(i['pair_id']==j['pair_id'] for i,j in zip(a,b))
            exact = sum((i['minimum'],i['maximum'])==(j['minimum'],j['maximum']) for i,j in zip(a,b))
            q = delta_stats(measure(a,'H11'),a[0]['rho_H'],measure(b,field),b[0]['rho_H'])
            contrasts.append(dict(window_id=w,change=kind,left=left,right=right,
                                  matched_by=mode,exact_frames=exact,n_left=cs[left]['n'],
                                  n_right=cs[right]['n'],**q,
                                  after_delta=summary(measure(b,field),b[0]['rho_H']),
                                  after_pct=summary(measure(b,field),100),
                                  probe_flips=flip(measure(a,'Hprobe'),measure(b,'Hprobe')) if field=='H11' else '',
                                  median_probe_pct=summary(measure(b,'Hprobe'),100) if field=='H11' else ''))
        compare('zero_F',base,base,field='H10')
        compare('unit',base,main(w,weight='unit'))
        compare('raw',base,main(w,signal='raw'))
        for v in sorted(set(k[5] for k in cases if k[0]==w)-{'primary'}):
            alt = main(w,variant=v)
            fixed = main(w,variant=v,weight='fixed')
            compare(v+'_joint',base,alt)
            compare(v+'_matrix',base,fixed)
            compare(v+'_weights',fixed,alt)
        if c['status']!='primary':
            continue
        compare('TRAIN',base,main(w,scope='TRAIN'),'TRAIN')
        for detector in ('MA','BP7','LOCAL','EVEN'):
            compare(detector,main(w,subset='common5'),main(w,m=detector,subset='common5'),'common5')
        for alt in ('i-1','i+1','j-1','j+1','both-1','both+1'):
            compare(alt,main(w,subset='safe'),main(w,subset=alt),'shift')
    return rows,contrasts


def solve(y,J,weight,cols):
    a=J[:,cols]*weight[:,None]
    x,_,rank,_=np.linalg.lstsq(a,(y*weight).T,rcond=None)
    assert rank==len(cols)
    return x.T


def estimate(v,rows,cuts,op,W):
    # J is in volts per increment of log resistivity. Covariances are not known.
    J=op['J']
    metrics=[]
    for split,p in rows.items():
        fit,test,_=cuts[split]
        a,b=np.array([(int(z['minimum']),int(z['maximum'])) for z in p]).T
        y=v[b-1]-v[a-1]
        cols=[0,1,2,3]
        x=solve(y[:,fit],J[fit],W[fit],cols)
        ctrl=solve(y[:,test],J[test],W[test],cols)
        z=solve(y[:,fit],J[fit],W[fit],cols[:3])
        obs=np.sum(y[:,test]**2,axis=1)
        res=np.sum((y[:,test]-x@J[test].T)**2,axis=1)
        res10=np.sum((y[:,test]-z@J[test,:3].T)**2,axis=1)
        metrics.append(np.column_stack((x[:,1],ctrl[:,1],z[:,1],obs,res,res10)))
    return np.concatenate(metrics).T


def from_mat(f,ref,digest):
    cols=[0,1,3,4]
    return dict(J=-f['S'][:,cols]*f['sigma'][cols],rho=1/f['sigma'],
                W=1/abs(f['V_pred']),ref=ref,digest=digest)


def saved_models(h7,windows,volts):
    h2map={Path(x['path']):x['sha256'] for x in read(P/'H2/inputs.csv')}
    r1map={Path(k):v for k,v in json.loads((OLD/'inputs.local.json').read_text(encoding='utf8')).items()}
    old={}
    for wid,w in windows.items():
        z=h7.model(w,volts[w['source_key']],h2map)
        if z is None:
            assert w['series']==SEP and w['record'] in ('02','05')
            continue
        old[z['operator']]=dict(rho=z['rho'],J=-z['J'],W=z['weight'],
            ref=f"{z['ref_start']}-{z['ref_stop']}",digest=z['digest'])
    for step in STEPS:
        for mode in ('box','free'):
            for lv in LEVELS:
                name=f'E05_{mode}{lv}_s{step}'
                src=E05/mode/f's{step}_f{lv:02}.mat'
                digest=sha(src)
                assert digest==r1map[src]
                f=loadmat(src,simplify_cells=True)['f']
                assert f['converged'] and f['exact'] and tuple(f['names'])==('background','blood','bones','lungs','fat')
                assert int(f['frame'])=={5:854,7:1208}[step]
                np.testing.assert_array_equal(f['y'],volts['A08'][f['frame']-1])
                z=from_mat(f,str(f['frame']),digest)
                if name in old:
                    assert digest==old[name]['digest']
                    np.testing.assert_array_equal(old[name]['J'],z['J'])
                old[name]=z
        src=OLD/f'fields{step}.mat'
        digest=sha(src)
        assert digest==r1map[src]
        a=loadmat(src,simplify_cells=True)
        assert a['step']==step and max(a['check'])<1e-10
        anchor=old[f'E05_box5_s{step}']['ref']
        for j,k in enumerate(('soft90','heart90','bone90','lung90','fat90','all90','fat40_only','other40_only')):
            f=dict(S=a['SS'][:,:,j],sigma=1/a['R'][:,j],V_pred=a['VV'][:,j])
            old[f'R1_{k}_s{step}']=from_mat(f,anchor,digest)
        for k,f,ref in zip(('next_min','mean'),a['ref'],(str(a['next']),{5:'780-917',7:'1132-1286'}[step])):
            assert f['converged']
            old[f'R1_{k}_s{step}']=from_mat(f,ref,digest)
    return old


def historical_checks(old,volts,windows):
    # Reconnect full-channel analyses in H1 R1, including the original endpoints.
    marks=read(OLD/'pairs_common.csv')
    initial=read(FIRST/'paired.csv')
    output=[]
    for tag in ('July02','July04','Sept08_5','Sept08_7'):
        code='B'+tag[-2:] if tag.startswith('July') else 'A08'
        w,=[w for w in windows.values() if w['source_key']==code and
            (code!='A08' or w['condition']=='s'+tag[-1])]
        v=volts[code]
        a,b=int(w['first_frame']),int(w['last_frame'])
        ab=np.array([(int(q['low']),int(q['high'])) for q in marks if q['source']==tag])
        for row in [q for q in initial if q['source']==tag]:
            name=row['operator'] if code!='A08' else 'E05_box'+row['operator'].split('_')[-1]+'_s'+tag[-1]
            op=old[name]
            x=solve(v[ab[:,1]-1]-v[ab[:,0]-1],op['J'],op['W'],[0,1,2,3])[:,1]
            assert abs(summary(x,100)-float(row['pct']))<1e-8
            assert abs(summary(x,op['rho'][1])-float(row['delta']))<1e-8
            mask=(a<=ab[:,0])&(ab[:,1]<=b)
            assert mask.any()
            output.append(dict(window_id=w['window_id'],original=tag,operator=name,n=len(x),inside=int(sum(mask)),
                               pct_orig=summary(x,100),delta_orig=summary(x,op['rho'][1]),
                               pct_inside=summary(x[mask],100),delta_inside=summary(x[mask],op['rho'][1])))
    # Same eight archived E05 pairs and the H2 cut. No new peak search.
    for step in STEPS:
        matches=[w for w in windows.values() if w['source_key']=='A08' and w['condition']=='s'+str(step)]
        w,=matches
        a,b=int(w['first_frame']),int(w['last_frame'])
        ab=loadmat(E05/'box'/f's{step}_f05.mat',simplify_cells=True)['f']['pairs'].astype(int)
        v=volts['A08']
        for name,op in old.items():
            if not name.endswith('_s'+str(step)):
                continue
            x=solve(v[ab[:,1]-1]-v[ab[:,0]-1],op['J'],op['W'],[0,1,2,3])[:,1]
            mask=(a<=ab[:,0])&(ab[:,1]<=b)
            if name.startswith('R1'):
                q,=[s for s in read(FIRST/'fields.csv') if s['step']==str(step) and s['variant']==name[3:-3]]
            else:
                q,=[s for s in read(FIRST/'sweep_audit.csv') if s['step']==str(step) and
                    name==f"E05_{s['mode']}{s['rho_fat']}_s{step}"]
            assert abs(summary(x,100)-float(q['pct']))<1e-8
            output.append(dict(window_id=w['window_id'],original='E05',operator=name,n=len(x),inside=int(sum(mask)),
                               pct_orig=summary(x,100),delta_orig=summary(x,op['rho'][1]),
                               pct_inside=summary(x[mask],100),delta_inside=summary(x[mask],op['rho'][1])))
    return output


def compare_old(env):
    h7,windows,volts,cuts,ops,cs,pairs=env
    old=saved_models(h7,windows,volts)
    original=historical_checks(old,volts,windows)
    old7={(q['window_id'],q['split_id']):q for q in read(R/'H7/pairs.csv')
          if q['scope']=='H2' and q['detector']=='BP3' and q['split_id']!='ALL'}
    out,contrast,detail,trace=[],[],[],[]
    for wid,w in sorted(windows.items()):
        cid,=[cid for cid,c in cs.items() if c['window_id']==wid and
              [c[k] for k in ('scope','signal','variant','weight','detector','subset')]==
              ['H2','band','primary','pred','BP3','all']]
        groups={s:pairs[cid,s] for s in sorted(cuts) if s.startswith('T')}
        pp=[p for g in groups.values() for p in g]
        src=ops[wid,'primary']
        q=src['meta']
        model={'H5':dict(rho=src['rho'],W=src['W'],J=src['J_log_rho'][:,[0,1,3,4]],
                         ref=q['fit_window'],digest=q['sha256'])}
        if w['series']==JUL:
            names=['July02','July04']
            self_op='July'+w['record']
        elif w['record']=='08':
            names=[k for k in old if k.endswith('_'+w['condition'])]
            self_op='E05_box20_'+w['condition']
        else:
            names=[]
            self_op=None
        model.update({k:old[k] for k in names})
        v=volts[w['source_key']]
        bp=h7.band(v)
        results={}
        for name,op in model.items():
            rho=op['rho'][1]
            trace.append(dict(window_id=wid,operator=name,ref=op['ref'],sha256=op['digest'],
                              **dict(zip(('S','H','B','L','F'),op['rho']))))
            weights={'own':op['W']}
            if name!='H5':
                weights.update(fixed=src['W'],unit=np.ones(208))
            for weight,W in weights.items():
                x,probe,x10,obs,res,res10=estimate(bp,groups,cuts,op,W)
                results[name,weight]=(x,rho,probe)
                if name=='H5':
                    for val,key in [(x,'H11'),(probe,'Hprobe'),(x10,'H10'),(obs,'obs'),(res,'e11'),(res10,'e10')]:
                        np.testing.assert_allclose(val,measure(pp,key),atol=1e-15,rtol=1e-9)
                if name==self_op and weight=='own':
                    raw=estimate(v,groups,cuts,op,W)
                    for z,key in [(x,'bp_heart_pct'),(probe,'bp_test_heart_pct'),
                                  (raw[0],'heart_pct'),(raw[1],'test_heart_pct')]:
                        start=0
                        for split,g in groups.items():
                            ref=old7[wid,split]
                            assert ref['operator']==self_op
                            if not ref[key]:
                                assert w['status']!='primary' and 'test_' in key
                            else:
                                assert abs(float(ref[key])-summary(z[start:start+len(g)],100))<1e-6
                            start+=len(g)
                t8=np.array([p['split_id']=='T08' for p in pp])
                out.append(dict(window_id=wid,h4_case=cid,operator=name,weight=weight,n=len(x),
                                rho=rho,abs_H=summary(x,rho),pct_H=summary(x,100),
                                abs10=summary(x10,rho),pct10=summary(x10,100),
                                pct_min=min(changes(x,100)),pct_max=max(changes(x,100)),
                                abs_min=min(changes(x,rho)),abs_max=max(changes(x,rho)),
                                negative=int(sum(x<0)),probe_flips=flip(x,probe),flips10=flip(x,x10),
                                t08_fit=summary(x[t8],100),t08_probe=summary(probe[t8],100),
                                E11=error(obs,res),E10=error(obs,res10)))
                for p,xi,pi,yi,o,e in zip(pp,x,probe,x10,obs,res):
                    detail.append(dict(pair_id=p['pair_id'],minimum=p['minimum'],maximum=p['maximum'],
                                       h4_case=cid,operator=name,weight=weight,H11_log=xi,H13_log=pi,
                                       H10_log=yi,obs_V2=o,res_V2=e))
        def compare(a,wa,b,wb):
            x,rho,xp=results[a,wa]
            y,rho2,yp=results[b,wb]
            contrast.append(dict(window_id=wid,base=a,base_W=wa,alternative=b,W=wb,
                **delta_stats(x,rho,y,rho2),probe_flips=flip(xp,yp),
                base_ratio=rho2/rho,pct_ratio=summary(y,100)/summary(x,100),
                abs_ratio=summary(y,rho2)/summary(x,rho),
                reuse_base_error=summary(y,rho)-summary(y,rho2)))
        for name in names:
            compare('H5','own',name,'own')
            compare('H5','own',name,'fixed')
            compare(name,'fixed',name,'own')
        if self_op:
            for wt in ('own','fixed','unit'):
                if w['series']==JUL:
                    compare(self_op,wt,'July04' if self_op=='July02' else 'July02',wt)
                else:
                    for m in ['box','free']:
                        base='E05_'+m+'5_'+w['condition']
                        for name in names:
                            if name!=base and (name.startswith('E05_'+m) or
                                               (m=='box' and name.startswith('R1'))):
                                compare(base,wt,name,wt)
    return out,contrast,detail,trace,original


def reduced(env):
    h7,windows,volts,cuts,ops,cs,pairs=env
    out=[]
    for cid,c in sorted(cs.items()):
        if c['status']!='primary' or [c[k] for k in ('scope','signal','variant','weight','detector','subset')]!=[
            'H2','band','primary','pred','BP3','all']:
            continue
        wid=c['window_id']
        op=ops[wid,'primary']
        v=h7.band(volts[windows[wid]['source_key']])
        J,W,rho=op['J_log_rho'][:,[0,1,3,4]],op['W'],op['rho'][1]
        for j,tissue in enumerate('SHLF'):
            cols=[i for i in range(4) if i!=j]
            subset=[]
            for split in sorted(s for s in cuts if s.startswith('T')):
                fit,test,_=cuts[split]
                p=pairs[cid,split]
                a,b=np.array([(int(z['minimum']),int(z['maximum'])) for z in p]).T
                y=v[b-1]-v[a-1]
                x=solve(y[:,fit],J[fit],W[fit],[0,1,2,3])
                xr=solve(y[:,fit],J[fit],W[fit],cols)
                res=np.sum((y[:,test]-xr@J[test][:,cols].T)**2,axis=1)
                no=np.sum((y[:,test]-x[:,cols]@J[test][:,cols].T)**2,axis=1)
                if tissue in 'HF':
                    np.testing.assert_allclose(res,measure(p,'e01' if tissue=='H' else 'e10'),atol=1e-18,rtol=1e-8)
                changed=xr[:,cols.index(1)] if j!=1 else np.zeros(len(xr))
                subset.append(np.column_stack((x[:,1],changed,measure(p,'obs'),measure(p,'e11'),res,no)))
            x,z,o,e,y,raw=np.concatenate(subset).T
            out.append(dict(window_id=wid,h4_case=cid,zero=tissue,full_E=error(o,e),
                            locked_E=error(o,raw),refit_E=error(o,y),price_locked=error(o,raw)-error(o,e),
                            price_refit=error(o,y)-error(o,e),groups_worse=sum(sum(a[:,4])>sum(a[:,3]) for a in subset),
                            pct_H=summary(z,100),delta_H=summary(z,rho),**delta_stats(x,rho,z,rho)))
    assert len(out)==20
    return out


def bounds():
    a,b=[z for z in read(P/'H3/example.csv') if z['rr']=='1' and z['start_pct']=='33'
         and z['end_pct']=='43' and z['closed_AV']=='1' and z['method'] in ('minimum_forward','swap_losses')]
    assert all(a[k]==b[k] for k in ['dB_ml','dV_ml','dBU_ml','dLA_ml','dRA_ml','LV0_ml','RV0_ml','dAo_ml','dPA_ml'])
    diameter=abs(float(a['dLV_ml'])-float(b['dLV_ml']))
    out=[dict(branch='H3',key='CT4D_RR1_33_43',series=JUL,unit='ml',target='dLV',
              conditional_diameter=diameter,worst_lower=diameter/2,applies_to='two_states',floor_mean_mohm='',
              n_beats='',exact='',full='',width_mean_mohm='',lead='')]
    for v in read(R/'H6/observable.csv'):
        if (v['state'] not in ('candidate','deep') or
            [v[k] for k in ('reference','shape','scale','deep_bound','target','method','tolerance_mohm')]!=
            ['anchor4096','ct','uniform','1','H','pair','0']):
            continue
        assert v['rank']==v['nullity']=='2'
        width=1000*float(v['width_c_ohm']) if v['width_c_ohm'] else ''
        n=int(v['n_full_beats'])
        d=1000*float(v['diameter_c_ohm']) if n else ''
        if width:
            assert abs(width-d)<1e-9
        out.append(dict(branch='H6',key=v['key'],series=v['series'],unit='mOhm',target='C_H',
                        conditional_diameter=d,worst_lower=d/2 if n else '',
                        applies_to='full_beats_and_mean' if width else ('full_beats_only' if n else 'none'),
                        floor_mean_mohm=v['floor_mohm'],n_beats=v['cycles'],exact=v['n_exact_beats'],full=n,
                        width_mean_mohm=width,lead=v['lead']))
    assert len(out)==13
    return out


def render(rows):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader()
    for row in rows:
        assert row.keys()==rows[0].keys()
        w.writerow({k:format(v,'.12g') if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    return s.getvalue().encode('utf-8')


def transfer(env):
    # Wrong respiratory state, same physical operator geometry. Never move a frame.
    catalog={(x['window_id'],x['variant']):x for x in read(P/'H4/operators.csv')}
    h7,windows,volts,cuts,ops,cs,pairs=env
    rows=[]
    for cid,c in sorted(cs.items()):
        if c['status']!='primary' or [c[k] for k in ('scope','signal','variant','weight','detector','subset')]!=[
            'H2','band','primary','pred','BP3','all']:
            continue
        wid=c['window_id']
        src=ops[wid,'primary']
        v=h7.band(volts[windows[wid]['source_key']])
        groups={s:pairs[cid,s] for s in sorted(cuts) if s.startswith('T')}
        pp=[p for g in groups.values() for p in g]
        same={}
        for (alt,variant),op in sorted(ops.items()):
            meta=catalog[alt,variant]
            assert all(meta[k]==v for k,v in op['meta'].items())
            if variant!='primary' or any(meta[k]!=catalog[wid,'primary'][k] for k in
                ('series','method','anatomy','layout','dz_mm','channels_sha256','current_uA','contact_ohm_m2',
                 'width_mm','height_mm','freq_kHz','B','F')):
                continue
            if meta['operator_id'] in same:
                assert meta['sha256']==same[meta['operator_id']][1]['meta']['sha256']
            else:
                same[meta['operator_id']]=(alt,op)
        assert len(same)==(3 if c['series']==JUL else 8)
        x=measure(pp,'H11')
        h=src['rho'][1]
        assert abs(h-4.6488)<1e-10
        xp=measure(pp,'Hprobe')
        for key,(alt,op) in same.items():
            meta=catalog[alt,'primary']
            if key==src['meta']['operator_id']:
                continue
            rho=op['rho'][1]
            data={'J':op['J_log_rho'][:,[0,1,3,4]]}
            for wt,W in [('fixed',src['W']),('own',op['W']),('unit',np.ones(208))]:
                y,yp,_,o,e,_=estimate(v,groups,cuts,data,W)
                rows.append(dict(window_id=wid,h4_case=cid,applied=key,fit_window=meta['fit_window'],
                                 active=meta['active'],weight=wt,S=meta['S'],H=rho,L=meta['L'],
                                 pct_H=summary(y,100),delta_H=summary(y,rho),E11=error(o,e),
                                 probe_flips=flip(xp,yp),opposite=flip(y,yp),
                                 reuse_base_error=summary(y,h)-summary(y,rho),**delta_stats(x,h,y,rho)))
    assert len(rows)==75
    return rows


def run(check):
    data={'versions.csv':versions(),'limits.csv':bounds()}
    env=acquire()
    data['cost.csv'],data['shifts.csv']=analyze_h4(*env[-2:])
    data['operators.csv'],data['differences.csv'],detail,trace,data['history.csv']=compare_old(env)
    data['exclusion.csv']=reduced(env)
    data['transfer.csv']=transfer(env)
    assert sum(x['flip_13'] for x in data['cost.csv'] if x['status']=='primary')==160
    assert len(detail)==19056
    private={'pairs.csv.gz':detail,'sources.csv':trace}
    if not check:
        OUT.mkdir(exist_ok=True,parents=True)
    for folder,d in ((HERE,data),(OUT,private)):
        for name,rows in d.items():
            f=folder/name
            blob=render(rows)
            if name.endswith('.gz'):
                blob=gzip.compress(blob,mtime=0)
            if check:
                assert f.read_bytes()==blob,name
            else:
                f.write_bytes(blob)
            print(name,len(rows),'OK')
    if check:
        result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8'))
        assert result['inputs']==PUBLIC and result['task']=='H1'
        assert set(result['series'])=={JUL,SEP}
        assert [x['task'] for x in read(HERE/'decision.csv')]==['H'+str(i) for i in range(1,8)]
        for folder in (HERE,OUT):
            m=folder/'SHA256SUMS.txt'
            assert verify(folder,sha(m))==len(list(folder.iterdir()))-1
            print(sha(m))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--check',action='store_true',help='check existing outputs without writing')
    run(cli.parse_args().check)
