"""HEIT-R2-H7. No writes on import. Run with -B. Voltages are frames x 208."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import hashlib
import importlib.util
import io
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
COLAB = BASE.parents[1]
W = COLAB / '.notebook-runs' / BASE.name
PRIV = W/'round2'/'H7'
SRC, H2 = PRIV.parent/'H2', HERE.parent/'H2'
PIN = '9b37132c48179e6dc42cf80e8e23679f37baed86c61eab5f0f77e0ab050f9e71'
PIN_PRIVATE = '35dc9758ca68ff75e870bb719312400e87167e31daf095d03b2e27b22154bd59'
DETECTORS = ('BP3', 'MA', 'BP7', 'LOCAL', 'EVEN')
FILTER = butter(3, (.7, 3.), fs=20, btype='bandpass', output='sos')
SEP, JUL = 'EIT_SEP1_M', 'EIT_JUL_L'
NA = ''
MED = np.median
NORM = np.linalg.norm


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder, pin):
    manifest = folder/'SHA256SUMS.txt'
    assert sha(manifest) == pin, folder
    for line in manifest.read_text(encoding='utf8').splitlines():
        digest, name = line.split('  ', 1)
        assert Path(name).name == name and sha(folder/name) == digest, name


def verified_module(file, hashes):
    assert sha(file) == hashes[file]
    spec = importlib.util.spec_from_file_location('r1_'+file.stem, file)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def source():
    verify(H2, PIN)
    verify(SRC, PIN_PRIVATE)
    hashes = {Path(r['path']): r['sha256'] for r in read(SRC/'inputs.csv')}
    h7 = verified_module(BASE/'H7'/'h7.py', hashes)
    h2 = verified_module(BASE/'H2'/'h2.py', hashes)
    windows = read(H2/'windows.csv')
    cross = read(H2/'crosswalk.csv')
    parent = [r for r in read(SRC/'pairs.csv') if r['detector']=='GMA']
    assert len(windows) == len({r['window_id'] for r in windows}) == 31
    for w in windows:
        key = w['window_id']
        assert w['method']=='EIT' and w['series'] in (JUL, SEP)
        assert float(w['freq_kHz']) == 79.505 and int(w['fs_Hz']) == 20
        assert w['source_key']==('B' if w['series']==JUL else 'A')+w['record']
        assert key == '_'.join(w[k] for k in ('series','record','condition','first_frame','last_frame'))
        p = [r for r in cross if r['window_id']==key and r['branch']=='H7' and r['table']=='windows']
        assert len(p)==1 and (p[0]['first_frame'],p[0]['last_frame'])==(w['parent_first'],w['parent_last'])
        assert p[0]['local']==w['source_key'] and p[0]['variant']==w['condition']
        if w['status']=='primary':
            sel = [r for r in cross if r['window_id']==key and r['branch']=='H2' and r['table']=='selection']
            assert len(sel)==1 and sel[0]['relation']=='equal'
        a,b = int(w['first_frame']), int(w['last_frame'])
        assert (a-1)/20==float(w['start_s']) and b/20==float(w['end_s'])
        w['gma'] = [r for r in parent if r['window_id']==key]
        for r in w['gma']:
            i,j = int(r['minimum']),int(r['maximum'])
            assert int(r['keep'])==int(a<=i<j<=b)
            assert int(r['ma_window'])==int(a+10<=i<j<=b-9 and r['ma_source']=='1')
        assert len(w['gma'])==int(w['n_parent'])
        assert sum(int(r['keep']) for r in w['gma'])==int(w['n_pair'])
    top = [w for w in windows if w['status']=='primary']
    assert len(top)==5 and [sum(int(w[f]) for w in top) for f in ('n_parent','n_pair','n_ma_window')]==[61,42,37]
    volts = {}
    for r in read(SRC/'records.csv'):
        k = r['source_key']
        assert k in h7.CASES
        data = Path(r['raw']).read_bytes()
        assert hashlib.sha256(data).hexdigest()==r['sha256']
        v,_ = h7.decode(k,data)
        assert hashlib.sha256(v.T.astype('<f8').tobytes()).hexdigest()==r['matrix_sha256']
        volts[k] = v
    assert set(volts)==set(h7.CASES)
    return h2, h7, windows, volts, hashes


def layout(hashes):
    path = COLAB/'.notebook-runs/eit_september_20261214/arc/bench06.mat'
    assert sha(path)==hashes[path]
    op = loadmat(path, simplify_cells=True, variable_names=['op'])['op']
    m = op['M'].toarray().reshape((208,16,16))
    drive = np.repeat(np.arange(16),13)
    sense = (drive+np.tile(np.arange(2,15),16))%16
    assert np.all((m!=0).any(2).sum(1)==1)
    np.testing.assert_array_equal(np.argmax((m!=0).any(2),axis=1),drive)
    for i,(d,s) in enumerate(zip(drive,sense)):
        np.testing.assert_array_equal(m[i,d]!=0,op['I'][:,s]!=0)
    lookup = {(d,s):i for i,(d,s) in enumerate(zip(drive,sense))}
    reverse = np.array([lookup[s,d] for d,s in zip(drive,sense)])
    assert np.array_equal(reverse[reverse],np.arange(208))
    assert np.all(reverse!=np.arange(208))
    return drive, sense, reverse


def partitions(channels):
    drive,sense,rec = channels
    ix = np.arange(208)
    yield 'ALL', ix, ix, ix[:0]
    for k in range(16):
        train = ix[(drive!=k)&(sense!=k)]
        test, excluded = ix[drive==k], ix[sense==k]
        assert (len(train),len(test),len(excluded))==(182,13,13)
        assert set(rec[test])==set(excluded) and set(rec[train])==set(train)
        yield f'T{k+1:02}', train, test, excluded


def upper(h2, v):
    limits = []
    for cutoff in (.004,.006,.008):
        candidates = h2.windows(v, cutoff)
        if not candidates:
            return None
        limits.append(max(candidates,key=lambda lr:v[slice(*lr)].mean()))
    a = max(x for x,_ in limits)
    b = min(y for _,y in limits)
    return (a+1,b) if b-a>=60 else None


def band(x):
    return sosfiltfilt(FILTER,x,axis=0,padtype='odd',padlen=21)


def streams(h7, v, even):
    # Only the columns delivered to this function are used, including the scale.
    y = -v.sum(axis=1)
    return {'BP3':band(y), 'MA':h7.separate(y,'MA')[0],
            'BP7':h7.separate(y,'BP')[0], 'EVEN':band(-v[:,even].sum(axis=1)), 'y':y}


def candidates(h7, signals, a, b):
    # External frame indices are always inclusive, starting at one.
    take = slice(a-1,b)
    out = {}
    for name in DETECTORS:
        local = name=='LOCAL'
        y = band(signals['y'][take]) if local else signals[name]
        start,end = (0,b-a+1) if local else (a-1,b)
        lo,hi = h7.events(y,start,end)
        lo=lo[(lo>=start)&(lo<end)]
        hi=hi[(hi>=start)&(hi<end)]
        potential, chosen = [], {}
        for i in lo:
            j = hi[hi>i]
            if not len(j):
                potential.append((i,None,'no_max_in_window'))
            elif j[0]-i>=20:
                potential.append((i,j[0],'gap_ge_20'))
            else:
                j = j[0]
                potential.append((i,j,''))
                if j not in chosen or y[i]<y[chosen[j]]:
                    chosen[j]=i
        events=[]
        offset = a if local else 1
        for ordinal,(i,j,reason) in enumerate(potential,1):
            if not reason and chosen[j]!=i:
                reason='shared_maximum'
            events.append((ordinal,int(i+offset),int(j+offset) if j is not None else NA,reason))
        pp=[(i,j) for _,i,j,r in events if not r]
        assert all(x[1]<z[0] for x,z in zip(pp,pp[1:]))
        out[name]=events
    return out


def original(w):
    a,b = int(w['first_frame']),int(w['last_frame'])
    out=[]
    for r in w['gma']:
        i,j=int(r['minimum']),int(r['maximum'])
        reason = '' if r['keep']=='1' else ('before_window' if i<a else 'after_window')
        assert reason or a<=i<j<=b
        out.append((int(r['ordinal']),i,j,reason))
    return out


def key(w,scope,split,a,b):
    return dict(method='EIT',series=w['series'],record=w['record'],condition=w['condition'],
                status=w['status'],window_id=w['window_id'],scope=scope,first_frame=a,last_frame=b,
                split_id=split,fs_Hz=20,freq_kHz=79.505)


def model(w,v,hashes):
    """Fixed, all-channel baseline validated in R2 H2, never used for detection."""
    k=w['source_key']
    if k in ('A06','A08'):
        step=0 if k=='A06' else int(w['condition'][1:])
        path=COLAB/'.notebook-runs/eit_september_20261214/e05/box'/f's{step}_f20.mat'
        assert sha(path)==hashes[path]
        f=loadmat(path,simplify_cells=True)['f']
        assert tuple(f['names'])==('background','blood','bones','lungs','fat')
        assert f['converged'] and np.array_equal(f['y'],v[int(f['frame'])-1])
        name=f'E05_box20_s{step}'
        bounds='lung_bound' if f['bound'][3] else 'box'
        sigma, S, pred=f['sigma'],f['S'],f['V_pred']
        ref=(int(f['frame']),)*2
    elif k in ('B02','B04') and w['status']=='primary':
        filename='reference_prediction.mat' if k=='B02' else 'J04_model.mat'
        path,=[p for p in hashes if p.name==filename]
        assert sha(path)==hashes[path]
        f=loadmat(path,simplify_cells=True,variable_names=['Vref','Vpred','sigma','S'])
        ordering=[0,3,2,1,4]
        sigma,S,pred=f['sigma'][ordering],f['S'][:,ordering],f['Vpred']
        ref=(721,881) if k=='B02' else (601,741)
        np.testing.assert_allclose(f['Vref'],v[ref[0]-1:ref[1]].mean(axis=0),atol=1e-14)
        name='July'+w['record']
        bounds='outside_100kHz_comparison'
    else:
        return None
    cols=[0,1,3,4]
    assert S.shape==(208,5) and np.all(sigma>0) and np.all(abs(pred)>0)
    return dict(operator=name,base_status=bounds,ref_start=ref[0],ref_stop=ref[1],
                rho=1/sigma, J=S[:,cols]*sigma[cols],weight=1/abs(pred),digest=hashes[path])


def projection(f,ix):
    if f is None:
        return None
    j,weight=f['J'][ix],f['weight'][ix]
    mat=j*weight[:,None]
    assert np.linalg.matrix_rank(mat)==4
    return np.linalg.pinv(mat)[1]*weight,f['rho'][1],np.linalg.cond(mat)


def delta(v, pp):
    return v[pp[:,1]-1]-v[pp[:,0]-1]


def mm(x):
    return MED(x) if len(x) else NA


def effect(data, fit, test, pp, operator):
    if not len(pp):
        return dict(n=0,positive=NA,neg_sum_mV=NA,norm_mV=NA,heart_positive=NA,
                    heart_pct=NA,heart_ohm_m=NA)
    d=delta(data,pp)
    x=-1000*d[:,test].sum(axis=1)
    result=dict(n=len(pp),positive=int(sum(x>0)),neg_sum_mV=MED(x),
                norm_mV=1000*MED(NORM(d[:,test],axis=1)),heart_positive=NA,
                heart_pct=NA,heart_ohm_m=NA)
    if operator is not None:
        z=d[:,fit]@operator[0]
        r=np.expm1(-MED(z))
        result.update(heart_positive=int(sum(z<0)),heart_pct=100*r,heart_ohm_m=operator[1]*r)
    return result


def vec_compare(x,y,test):
    if len(x)==0:
        return dict(cos=NA,relative_diff_pct=NA,sign_flips=NA)
    a,b=x[:,test],y[:,test]
    na,nb=NORM(a,axis=1),NORM(b,axis=1)
    assert np.all(na>0) and np.all(nb>0)
    return dict(cos=MED(np.sum(a*b,axis=1)/(na*nb)),
                relative_diff_pct=100*MED(NORM(b-a,axis=1)/na),
                sign_flips=int(sum(a.sum(1)*b.sum(1)<0)))


def tissue_flips(x,y,fit,op):
    if not op or not len(x):
        return NA
    return int(sum((x[:,fit]@op[0])*(y[:,fit]@op[0])<0))


def margin(d,ix,op):
    """Relative distance in voltage space to the hyperplane of zero heart coefficient."""
    dx=d[:,ix]
    h=op[0]
    z=dx@h
    change=-np.outer(z,h)/(h@h)
    frac=100*NORM(change,axis=1)/NORM(dx,axis=1)
    assert np.all(abs((dx+change)@h)<1e-12)
    assert np.all((dx+2*change)@h*z<0)
    return dict(n=len(z),min_pct=min(frac),median_pct=MED(frac),max_pct=max(frac))


def audit_test(x,y,fit,test,op,probe):
    """Secondary after-the-fact sign check. Never a source of timing or fit weights."""
    audit=dict(cond_fit=op[2] if op else NA,cond_test=probe[2] if probe else NA,
               heart_flips=tissue_flips(x,y,fit,op))
    for label,data in [('',x),('bp_',y)]:
        values=dict(test_heart_pct=NA,test_heart_positive=NA,test_opposite=NA)
        if probe and len(data):
            alpha=data[:,fit]@op[0]
            beta=data[:,test]@probe[0]
            values.update(test_heart_pct=100*np.expm1(-MED(beta)),
                          test_heart_positive=int(sum(beta<0)),test_opposite=int(sum(alpha*beta<0)))
        audit.update({label+k:t for k,t in values.items()})
    return audit


def array(items):
    return np.array(items,dtype=int).reshape(-1,2)


def match(h7, x, y):
    i,j=h7.match(x,y)
    return dict(zip(i.tolist(),j.tolist()))


def render(folder, name, rows, check):
    assert rows,name
    stream = io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    for r in rows:
        assert r.keys()==rows[0].keys()
        writer.writerow({k:format(x,'.10g') if isinstance(x,(float,np.floating)) else str(x)
                         for k,x in r.items()})
    target=folder/(name+'.csv')
    data=stream.getvalue().encode('utf-8')
    if check:
        assert target.read_bytes()==data, str(target)
    else:
        folder.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
    print(name,len(rows))


def pack(h7_api,w,scope,split,a,b,events,fit,test,v,bp,f,out,private):
    base=key(w,scope,split,a,b)
    op=projection(f,fit)
    probe=projection(f,test) if split!='ALL' and w['status']=='primary' else None
    pp={m:array([(i,j) for _,i,j,r in ev if not r]) for m,ev in events.items()}
    codes={m:[n for n,_,_,r in ev if not r] for m,ev in events.items()}
    lookup={m:{v:i for i,v in enumerate(ns)} for m,ns in codes.items()}
    links={m:match(h7_api,pp['BP3'],p) for m,p in pp.items()}
    rev={m:{j:i for i,j in pairs.items()} for m,pairs in links.items()}
    # A common set independent of GMA. Never filter the original candidate sets by membership.
    core=set(links['BP3']) & set(links['MA']) & set(links['BP7'])
    all5=set.intersection(*(set(links[m]) for m in DETECTORS))
    gmatched=core & set(links.get('GMA',{}))
    for m,ev in events.items():
        p=pp[m]
        common=[links[m][i] for i in sorted(core) if i in links[m]]
        pref=f"{w['window_id']}:{scope}:{split}:{m}"
        def ordinal(label,index):
            if index not in links.get(label,{}):
                return NA
            return codes[label][links[label][index]]
        for number,i,j,reason in ev:
            k=rev[m].get(lookup[m].get(number))
            ma=int(a+10<=i<j<=b-9) if j!=NA else 0
            keep=not reason
            if m=='GMA':
                assert ma==int(w['gma'][number-1]['ma_window'])
            private['pairs'].append(dict(**base,detector=m,ordinal=number,
                pair_id=f'{pref}:{number}',minimum=i,maximum=j,dt_ms=50*(j-i) if j!=NA else NA,
                keep=int(keep),reason=reason,ma_window=ma,
                marker_excludes_test=int(split!='ALL' and m!='GMA'),
                window_excludes_test=int(scope=='TRAIN'),
                trim10=int(keep and i>=a+10 and j<=b-10),
                shift_safe=int(keep and a<i and j<b and 1<j-i<19),
                marker_set='ALL' if m=='GMA' else ('even_fit' if m=='EVEN' else 'fit'),
                bp3_ordinal=ordinal('BP3',k),gma_ordinal=ordinal('GMA',k),
                common3=int(k in core and m in ('MA','BP7','BP3')),
                common5=int(k in all5 and m!='GMA'),common3_gma=int(k in gmatched and m in ('MA','BP7','BP3','GMA'))))
        main=effect(v,fit,test,p,op)
        filtered=effect(bp,fit,test,p,op)
        d=delta(v,p)
        filt=delta(bp,p)
        if m=='BP3' and probe and len(p):
            for role,ix,proj in [('fit',fit,op),('test',test,probe)]:
                out['margin'].append(dict(**base,detector=m,role=role,**margin(d,ix,proj)))
        support=(p[:,0]>=a+10)&(p[:,1]<=b-9)
        trimmed=support&(p[:,1]<=b-10)
        eligible=(p[:,0]>a)&(p[:,1]<b)&(np.diff(p).ravel()>1)&(np.diff(p).ravel()<19)
        out['pairs'].append(dict(**base,detector=m,operator=f['operator'] if f else 'none',
            marker_set='ALL' if m=='GMA' else ('even_fit' if m=='EVEN' else 'fit'),
            candidates=len(ev),rejected=len(ev)-len(p),outside=sum(r in ('before_window','after_window') for *_,r in ev),
            no_max=sum(r=='no_max_in_window' for *_,r in ev),gap=sum(r=='gap_ge_20' for *_,r in ev),
            duplicate=sum(r=='shared_maximum' for *_,r in ev),ma_window=sum(support),trim10=sum(trimmed),
            shift_safe=sum(eligible),matched_bp3=len(links[m]),unmatched=len(p)-len(links[m]),
            common3=len(core),common5=len(all5),common3_gma=len(gmatched) if scope=='H2' else NA,
            dt_ms=50*mm(p[:,1]-p[:,0]) if len(p) else NA,**main,
            **{'bp_'+k:t for k,t in filtered.items() if k!='n'},**vec_compare(d,filt,test),
            **audit_test(d,filt,fit,test,op,probe),private_table='pairs.csv',pair_prefix=pref))
        if m=='GMA' and split=='ALL' and f is not None:
            compare_h2(w,main)
        if w['status']=='primary' or (w['source_key'],w['condition']) in CONTROL:
            # One-step shifts use the same pairs for all alignments.
            safe=p[eligible]
            sets=[('support',p[support]),('trim10',p[trimmed]),
                  ('trim1',p[(p[:,0]>a)&(p[:,1]<b)]),
                  ('common3',p[common]) if m in ('MA','BP7','BP3') else ('overlap3',p[common])]
            sets += [(label,safe+np.array(q)) for label,q in [
                ('safe',(0,0)),('i-1',(-1,0)),('i+1',(1,0)),('j-1',(0,-1)),
                ('j+1',(0,1)),('both-1',(-1,-1)),('both+1',(1,1))]]
            for label,t in sets:
                assert np.all((t[:,0]>=a)&(t[:,1]<=b)&(t[:,0]<t[:,1])&(t[:,1]-t[:,0]<20))
                shifted=label in ('safe','i-1','i+1','j-1','j+1','both-1','both+1')
                ref=safe if shifted else t
                if shifted and m=='BP3' and op and w['status']=='primary':
                    old=delta(v,ref)[:,fit]@op[0]
                    new=delta(v,t)[:,fit]@op[0]
                    for ix in np.flatnonzero(old*new<0):
                        private['counterexamples'].append(dict(**base,detector=m,variant=label,
                            i=ref[ix,0],j=ref[ix,1],shift_i=t[ix,0],shift_j=t[ix,1],
                            heart_pct=100*np.expm1(-old[ix]),shift_heart_pct=100*np.expm1(-new[ix])))
                out['effects'].append(dict(**base,detector=m,variant=label,
                    heart_flips=tissue_flips(delta(v,ref),delta(v,t),fit,op) if shifted else NA,
                    **effect(v,fit,test,t,op), **vec_compare(delta(v,ref),delta(v,t),test)))
    # These are descriptive comparisons, not inclusion criteria.
    for ref,alt in [('BP3',m) for m in pp if m!='BP3'] + (
            [('GMA',m) for m in DETECTORS] if 'GMA' in pp else []):
        x,y=pp[ref],pp[alt]
        order=match(h7_api,x,y)
        ii,jj=list(order),list(order.values())
        first,second=x[ii],y[jj]
        delta_t=second-first
        exact=(delta_t==0).all(axis=1)
        near=(abs(delta_t)<=1).all(axis=1)
        facts=dict(**base,reference=ref,alternative=alt,n_ref=len(x),n_alt=len(y),matched=len(ii),
            lost_ref=len(x)-len(ii),extra_alt=len(y)-len(ii),exact=sum(exact),within1=sum(near),
            i_within1=sum(abs(delta_t[:,0])<=1),j_within1=sum(abs(delta_t[:,1])<=1),
            di_ms=mm(50*delta_t[:,0]),dj_ms=mm(50*delta_t[:,1]),
            abs_di_ms=mm(50*abs(delta_t[:,0])),abs_dj_ms=mm(50*abs(delta_t[:,1])))
        out['overlap'].append(dict(**facts,**vec_compare(delta(v,first),delta(v,second),test)))
        if not len(ii) or (w['status']!='primary' and (w['source_key'],w['condition']) not in CONTROL):
            continue
        choices=[first,np.c_[second[:,0],first[:,1]],np.c_[first[:,0],second[:,1]],second]
        good=np.logical_and.reduce([(q[:,1]>q[:,0])&(q[:,1]-q[:,0]<20) for q in choices])
        fixed=first[good]
        for tag,t in zip(('ref','swap_i','swap_j','both'),choices):
            cur=t[good]
            flips=tissue_flips(delta(v,fixed),delta(v,cur),fit,op)
            out['swaps'].append(dict(**base,reference=ref,alternative=alt,variant=tag,
                matched=len(ii),invalid_hybrid=sum(~good),**effect(v,fit,test,cur,op),
                heart_flips=flips,**vec_compare(delta(v,fixed),delta(v,cur),test)))


def compare_h2(w,result):
    if w['series']==JUL:
        expected,=[r for r in read(H2/'july_check.csv') if r['window_id']==w['window_id']
                   and r['detector']=='GMA' and r['selection']=='H2']
    else:
        expected,=[r for r in read(H2/'estimates.csv') if r['window_id']==w['window_id']
                   and r['mode']=='box' and r['fat_ohm_m']=='20' and r['selection']=='H2']
    assert int(expected['n'])==result['n'] and int(expected['positive'])==result['heart_positive']
    np.testing.assert_allclose([result['heart_pct'],result['heart_ohm_m']],
        [float(expected['pct']),float(expected['delta_logfirst_ohm_m'])],rtol=0,atol=2e-8)


CONTROL={('A06','FRC'),('A08','s1'),('A08','s2'),('B02','lower'),('B04','lower'),
         ('B02','breath'),('B04','breath')}


def consistency(pairs):
    """Descriptive only. No cross-fold consensus is fed back to any detector."""
    data={}
    for r in pairs:
        if r['status']!='primary' or r['split_id']=='ALL' or r['detector']=='GMA':
            continue
        key=tuple(r[t] for t in ('series','record','condition','window_id','scope','detector'))
        cur=data.setdefault(key,{f'T{k:02}':set() for k in range(1,17)})[r['split_id']]
        if r['keep']:
            cur.add((r['minimum'],r['maximum']))
    rows=[]
    for (series,rec,cond,window,scope,method),groups in sorted(data.items()):
        slots=list(groups.values())
        common=set.intersection(*slots)
        mi=set.intersection(*({i for i,j in s} for s in slots))
        ma=set.intersection(*({j for i,j in s} for s in slots))
        counts=list(map(len,slots))
        rows.append(dict(method='EIT',series=series,record=rec,condition=cond,window_id=window,
            scope=scope,detector=method,min_n=min(counts),max_n=max(counts),total=sum(counts),
            distinct=len(set.union(*slots)),common_min=len(mi),common_max=len(ma),common_exact=len(common)))
    return rows


def handoff(scope,detector='BP3'):
    """Yield primary blocks for H4, never ALL, GMA, outcomes or cross-fold intersections.

    All frame and channel indices are one-based. H2 fixes the previously seen full-channel
    bounds. TRAIN redetects bounds. No guarantee that the chosen baseline operator is blind.
    """
    if scope not in ('H2','TRAIN') or detector not in DETECTORS:
        raise ValueError('Specify H2 or TRAIN and a non-GMA detector')
    groups={r['split_id']:r for r in read(HERE/'groups.csv')}
    blocks={}
    for r in read(PRIV/'pairs.csv'):
        split=r['split_id']
        if (r['status']!='primary' or r['scope']!=scope or r['detector']!=detector
                or split=='ALL' or r['keep']!='1'):
            continue
        assert r['marker_excludes_test']=='1' and int(r['window_excludes_test'])==(scope=='TRAIN')
        block=(r['window_id'],split)
        if block not in blocks:
            g=groups[split]
            ix={k:tuple(map(int,g[k].split())) for k in ('fit','test','embargo','even_fit')}
            meta={k:r[k] for k in ('method','series','record','condition','window_id','scope','split_id','detector')}
            blocks[block]=dict(**meta,**ix,markers=ix[r['marker_set']],fs_Hz=int(r['fs_Hz']),
                freq_kHz=float(r['freq_kHz']),first_frame=int(r['first_frame']),last_frame=int(r['last_frame']),
                pairs=[],ordinals=[])
        blocks[block]['pairs'].append((int(r['minimum']),int(r['maximum'])))
        blocks[block]['ordinals'].append(int(r['ordinal']))
    assert len(blocks)==80
    yield from blocks.values()


def run(check=False):
    h2,h7_api,windows,volts,hashes=source()
    ch=layout(hashes)
    drive,sense,rec=ch
    parity=(drive+sense)%2==0
    out={s:[] for s in ('channels','groups','windows','pairs','effects','overlap','swaps','operators','margin')}
    private={'pairs':[],'operators':[],'counterexamples':[]}
    def indices(x):
        return ' '.join(map(str,x+1))
    for i in range(208):
        out['channels'].append(dict(channel=i+1,drive=drive[i]+1,sense=sense[i]+1,
            reciprocal=rec[i]+1,even=int(parity[i]),reciprocity_id=min(i,rec[i])+1))
    for split,tr,te,drop in partitions(ch):
        out['groups'].append(dict(split_id=split,fit=indices(tr),test=indices(te),embargo=indices(drop),
                                  even_fit=indices(tr[parity[tr]]),n_fit=len(tr),n_test=len(te),
                                  n_excluded=len(drop),n_even=sum(parity[tr])))
    for k,v in volts.items():
        ws=[w for w in windows if w['source_key']==k]
        if not ws:
            continue
        fb=band(v)
        models={}
        for w in ws:
            f=model(w,v,hashes)
            models[w['window_id']]=f
            out['operators'].append(dict(window_id=w['window_id'],operator=f['operator'] if f else 'none',
                status=f['base_status'] if f else 'not_in_H2_for_window',
                ref_start=f['ref_start'] if f else NA,ref_stop=f['ref_stop'] if f else NA,
                fit_uses_all_channels=int(f is not None),private_table='operators.csv' if f else NA))
            if f:
                private['operators'].append(dict(window_id=w['window_id'],operator=f['operator'],
                    sha256=f['digest'],**dict(zip(('soft','heart','bone','lung','fat'),f['rho']))))
        for split,tr,te,drop in partitions(ch):
            sig=streams(h7_api,v[:,tr],parity[tr])
            for w in ws:
                f=models[w['window_id']]
                a,b=int(w['first_frame']),int(w['last_frame'])
                fixed=candidates(h7_api,sig,a,b)
                if w['status']=='primary':
                    trainwin=upper(h2,v[:,tr])
                    if split=='ALL':
                        assert trainwin==(a,b)
                    q,z=trainwin or (NA,NA)
                    record=dict(**key(w,'H2',split,a,b),train_first=q,train_last=z,
                                identical=int(trainwin==(a,b)),status_train='ok' if trainwin else 'no_intersection')
                    if trainwin and split!='ALL':
                        free=candidates(h7_api,sig,q,z)
                        pack(h7_api,w,'TRAIN',split,q,z,free,tr,te,v,fb,f,out,private)
                        def accepted(e):
                            return {(i,j) for _,i,j,r in e['BP3'] if not r}
                        from_fixed,independent=accepted(fixed),accepted(free)
                        record.update(fixed_n=len(from_fixed),train_n=len(independent),
                                      common_exact=len(from_fixed & independent))
                    else:
                        record.update(fixed_n=NA,train_n=NA,common_exact=NA)
                    out['windows'].append(record)
                fixed['GMA']=original(w)
                pack(h7_api,w,'H2',split,a,b,fixed,tr,te,v,fb,f,out,private)
    out['consistency']=consistency(private['pairs'])
    for folder,tables in [(HERE,out),(PRIV,private)]:
        for name,rows in tables.items():
            render(folder,name,rows,check)
    return out,private


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    run(parser.parse_args().check)
