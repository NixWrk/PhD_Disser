"""HEIT-R2-H2. Run python -B audit.py in this directory. No source file writes."""
from pathlib import Path
import hashlib
import csv
import json
import importlib.util
import itertools
import os

for env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[env] = '1'
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from scipy.linalg import lstsq

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
COLAB = BASE.parents[1]
RUNS = COLAB / '.notebook-runs'
W = RUNS / BASE.name
OUT = W / 'round2' / 'H2'
E = RUNS / 'eit_september_20261214'
LEG = COLAB / 'Отчёт_ГПХ_РНЦХ/pulmovista_check_20261028/local'
SOURCE = {}
SEP, JUL = 'EIT_SEP1_M', 'EIT_JUL_L'
N = dict(A01=560, A02=1180, A04=640, A05=1560, A06=600, A08=1360,
         B01=300, B02=1420, B03=100, B04=1020)
FS = 20
H1_CASES = {'July02': ('B02','upper'), 'July04': ('B04','upper'),
            'Sept08_5': ('A08','s5'), 'Sept08_7': ('A08','s7')}
SHIFTS = [(0, 0)] + [(i, j) for d in (1, 10)
                    for i, j in itertools.product((-d, 0, d), repeat=2) if i or j]
eq = np.testing.assert_array_equal


def digest(path):
    if path not in SOURCE:
        SOURCE[path] = hashlib.sha256(path.read_bytes()).hexdigest()
    return SOURCE[path]


def txt(path):
    digest(path)
    return path.read_text(encoding='utf-8-sig')


def js(path):
    return json.loads(txt(path))


def rows(path):
    return list(csv.DictReader(txt(path).splitlines()))


def mat(path):
    digest(path)
    return loadmat(path, simplify_cells=True)


def save(name, table, dest=HERE):
    with (dest / (name+'.csv')).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)


def load(path):
    digest(path)
    spec = importlib.util.spec_from_file_location('r1_'+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def common(k):
    return dict(method='EIT', series=SEP if k[0]=='A' else JUL, record=k[1:])


def frames(first, last):
    assert 1 <= first <= last
    return dict(first_frame=first, last_frame=last, start_s=(first-1)/FS,
                last_sample_s=(last-1)/FS, end_s=last/FS, n_frames=last-first+1)


def bounds(r, start='start_s', end='end_s', inclusive=False):
    a, b = float(r[start])*FS, float(r[end])*FS
    assert a.is_integer() and b.is_integer()
    return int(a)+1, int(b)+int(inclusive)


def manifests():
    count = 0
    for i in range(1,8):
        directory = BASE / f'H{i}'
        for line in txt(directory/'SHA256SUMS.txt').splitlines():
            sha, fn = line.split('  ',1)
            assert digest(directory/fn) == sha.lower(), fn
            count += 1
    print('H1-H7 manifest entries', count)
    assert count == 117


def source_check(h7, h1):
    raw = js(W/'H2/inputs.local.json')
    ev = js(W/'H7/events.local.json')
    h7src = {r['code']:r for r in js(W/'H7/manifest.local.json')}
    assert set(raw)==set(ev)==set(h7src)==set(N)
    pv = js(W/'H2/provenance.local.json')
    logs = {}
    for branch in ['H1/inputs.local','H3/eit.inputs','H4/trace']:
        log = js(W/(branch+'.json'))
        logs[branch[:2]] = {v.lower() for p,v in log.items() if p.endswith('.eit')}
        for path, sha in log.items():
            if path.endswith(('.eit','reader.mat','solo08.mat','frames06.mat')):
                assert digest(Path(path)) == sha.lower(), path
    z = {}
    for code, fn in [('A','sept_hash.txt'),('B','july_hash.txt')]:
        for line in txt(W/'H2'/fn).splitlines():
            no, sha, ok = line.split()
            assert ok == 'True'
            z[code+no] = sha.lower()
    assert set(z) == set(N)
    data, inventory, private = {}, [], []
    sig = mat(W/'H5/signals.mat')
    d = np.repeat(np.arange(16),13)
    s = (d + np.tile(np.arange(2,15),16)) % 16
    diff = np.eye(16)-np.roll(np.eye(16),1,axis=1)
    eq(sig['M'],diff[s])
    np.testing.assert_allclose(sig['I'],-.007234*diff[d],rtol=0,atol=1e-15)
    rev = np.array([np.flatnonzero((d==b)&(s==a))[0] for a,b in zip(d,s)])
    eq(sig['partner'],rev)  # zero-based channel map, unlike frame pairs
    eq(rev[rev],np.arange(208))
    h5 = {r['record']:r for r in rows(BASE/'H5/signals.csv')}
    inventory7 = {r['code']:r for r in rows(BASE/'H7/inventory.csv')}
    h2 = {r['tag']:r for r in rows(BASE/'H2/records.csv')}
    h3 = {r['record']:r for r in rows(BASE/'H3/eit_inventory.csv')}
    rec1 = {('B' if r['series']=='July' else 'A')+r['record']:r
            for r in rows(BASE/'H1/records.csv')}
    for k,n in N.items():
        july, no = k[0]=='B', k[1:]
        src = Path(raw[k]['path'])
        buf = src.read_bytes()
        sha = digest(src)
        assert Path(h7src[k]['source'])==Path(pv['originals'][k])
        assert sha == z[k] == raw[k]['sha256'].lower() == ev[k]['sha256'].lower()
        assert sha == h7src[k]['sha256'].lower() == digest(Path(h7src[k]['path']))
        assert sha in logs['H3'] & logs['H4']
        assert (sha in logs['H1']) == (k in rec1) == (july or k in ('A06','A08'))
        v, meta = h7.decode(k,buf)
        t0 = int(np.frombuffer(buf,dtype='<u4',count=2)[1])
        tm = np.ndarray((n,),'<f8',buf,t0+8,(5495,))
        error = np.max(abs((tm-tm[0])*86400 - np.arange(n)/FS))*1e6
        assert error < 10 and buf[-8:] == bytes(8)
        gain = meta['gain']
        for field in ('frames','seconds','gain','varying_aux','events'):
            assert float(inventory7[k][field])==meta[field]
        assert inventory7[k]['belt']==meta['belt']
        v = v.T
        assert v.shape == (208,n)
        if k in rec1:
            v1,g1 = h1.record(src,no)
            eq(v1,v)
            assert gain==g1==int(rec1[k]['gain']) and int(rec1[k]['frames'])==n
            assert float(rec1[k]['seconds'])==n/FS
        data[k] = v
        k3 = ('J' if july else 'S')+no
        assert int(h3[k3]['n'])==int(h2[k]['frames'])==int(h5[k]['blocks'])==n
        assert float(h2[k]['duration_s'])==float(h3[k3]['seconds'])==n/FS
        assert int(h2[k]['gain'])==int(h3[k3]['gain'])==gain
        assert h5[k]['belt']==meta['belt']
        trace = W/'H3'/f'{k3}_level.txt'
        digest(trace)
        np.testing.assert_allclose(h1.trace(v).reshape(-1,20).mean(1),np.loadtxt(trace),
                                   atol=1e-10,rtol=0)
        if july:
            assert digest(W/'H5'/f'{k}.eit') == sha
            m = mat(next(LEG.glob(f'*july_{no}_reader.mat')))
            eq(m['vv'],v)
            assert m['fs_hz']==FS
            np.testing.assert_allclose(m['times_s'],(tm-tm[0])*86400,atol=1e-9,rtol=0)
            full = 'reader'
        elif k in ('A06','A08'):
            for folder in (E,E/'arc'):
                assert digest(folder/f'rec{no}.eit')==sha
                for fname in ([f'frames{no}']+(['solo08'] if k=='A08' else [])):
                    eq(mat(folder/(fname+'.mat'))['vv'],v)
            full = 'frames06' if k=='A06' else 'frames08+solo08'
        else:
            assert digest(W/'H5'/f'rec{no}.eit')==sha
            assert digest(W/'H4'/f'M{no}.eit')==digest(W/'H3'/f'sep{no}.eit')==sha
            full = 'raw_only'
        if k in sig:
            a,b = bounds(h5[k],inclusive=True)
            eq(sig[k],v[:,a-1:b])
            assert int(h5[k]['n'])==b-a+1
        else:
            assert k in ('B01','B03') and not h5[k]['n']
        inventory.append(dict(**common(k),h2=k,belt=meta['belt'],freq_kHz=79.505,
            fs_Hz=FS,current_uA=7234,gain=gain,channels=208,**frames(1,n),
            grid_max_error_us=round(error,6),dt_max_error_us=round(meta['max_dt_error_us'],6),
            full_matrix=full,H5_frames=h5[k]['n'] or 0,source_key=k,
            status={'B03':'no_plateau','B01':'breathing_only'}.get(k,'eligible')))
        private.append(dict(source_key=k,sha256=sha,raw=src,source=h7src[k].get('source',''),
            matrix_sha256=hashlib.sha256(v.astype('<f8').tobytes()).hexdigest()))
    print('records,frames,max grid error us',len(data),sum(N.values()),
          max(r['grid_max_error_us'] for r in inventory))
    aliases = []
    inv4 = {r['record']:int(r['sec']) for r in rows(BASE/'H4/july.csv')}
    for k,n in N.items():
        july,no = k.startswith('B'),k[1:]
        name4 = ('A' if july else 'B')+no
        if july:
            assert inv4[name4]*20==n
        aliases.append(dict(**common(k),record_frames=n,seconds=n/FS,
            fs_Hz=FS,freq_kHz=79.505,
            H0=no if k in ('A06','A08') else '',
            H1=('July' if july else 'Sept')+no if k in rec1 else '',
            H1_H4_text='А' if july else 'Б',H2=k,H3=('J' if july else 'S')+no,
            H4=name4,H5=k,H5_text='Б' if july else 'А',
            H6_person_only='У1' if july else 'У3',H7=k,
            status='no_plateau' if k in ('B01','B03') else 'plateau'))
    save('aliases',aliases)
    save('inventory',inventory)
    save('records',private,OUT)
    return data, ev, h5


def make_windows(h5):
    sel = {r['tag']:r for r in rows(BASE/'H2/selection.csv')}
    assert set(sel) == {'A02','A05','A08','B02','B04'}
    old = rows(BASE/'H2/windows.csv')
    h7w = rows(BASE/'H7/windows.csv')
    target, cross = {}, []
    parent = {(r['code'],r['stage']):bounds(r,end='stop_s') for r in h7w}
    for (k,c),(p,q) in parent.items():
        main = c in ('upper','s7')
        a,b = bounds(sel[k]) if main else (p,q)
        if main:
            assert (a,b) == tuple(int(sel[k][f+'_frame']) for f in ('first','last'))
        assert 1 <= p <= a <= b <= q <= N[k]
        who = common(k)
        label = 'H2/selection' if main else ('H7/windows' if c=='breath' else
                 'E03/frames06' if k=='A06' else 'E03/solo08' if k=='A08' else 'H2/windows')
        uid = f"EIT_{who['series'][4:]}_{k[1:]}_{c}_{a}_{b}"
        target[k,c] = dict(window_id=uid,**who,condition=c,**frames(a,b),
            status='primary' if main else 'diagnostic' if c=='breath' else 'control',
            bounds_source=label,condition_source='signal' if k[0]=='B' else 'protocol+signal',
            ct='candidate_only' if main else 'FRC' if c=='FRC' else 'no_match_claim',
            fs_Hz=20,freq_kHz=79.505,placement_mm={'01':0,'02':0,'04':10,'05':10,
            '06':-10,'08':-10}[k[1:]] if k[0]=='A' else '',record_frames=N[k],
            source_key=k,h7_code=k,h7_stage=c,parent_first=p,parent_last=q,
            pair_source='E03/H0=H7.GMA' if k in ('A06','A08') else 'H7.GMA')
    assert len(target)==31 and sum(t['status']=='primary' for t in target.values())==5
    def add(branch,file,local,k,c,a,b,rule,variant=''):
        dst = target.get((k,c),{})
        assert b<=N[k]
        n = b-a+1
        if dst:
            t,u = dst['first_frame'],dst['last_frame']
            overlap = max(0,min(u,b)-max(t,a)+1)
            assert overlap>0
            status = ('equal' if (a,b)==(t,u) else 'covers' if overlap==u-t+1
                      else 'inside' if n==overlap else 'partial')
        else:
            assert c=='unclassified'
            overlap,status=0,'exclude'
        cross.append(dict(**common(k),condition=c,window_id=dst.get('window_id',''),
            branch=branch,table=file,local=local,variant=variant,source_end=rule,
            **frames(a,b),overlap_frames=overlap,relation=status,
            fs_Hz=20,freq_kHz=79.505,record_frames=N[k],source_key=k))
    for k,c in target:
        add('H7','windows',k,k,c,*parent[k,c],'exclusive',c)
    for r in old:
        code = r['key']
        k,i = code.split('.')
        c = {'A01.1':'FRC','A04.1':'FRC','A06.1':'FRC','A06.2':'unclassified',
            'B02.1':'upper','B04.2':'upper','B02.2':'lower','B04.1':'lower'}.get(code,'s'+i)
        a,b = bounds(r)
        assert (a,b)==(int(r['first_frame']),int(r['last_frame']))
        if k!='A06':
            assert parent[k,c]==(a,b)
        add('H2','windows',code,k,c,a,b,'exclusive')
    for k,r in sel.items():
        add('H2','selection',k,k,'upper' if k[0]=='B' else 's7',*bounds(r),'exclusive')
    for r in rows(W/'H0/windows.csv'):
        k,c = 'A'+r['record'],'s'+r['step'] if r['step']!='0' else 'FRC'
        a,b = bounds(r,inclusive=True)
        assert parent[k,c]==(a,b) and (int(r['anchor_frame'])-1)/20==float(r['anchor_s'])
        add('H0','windows',r['record'],k,c,a,b,'inclusive',r['step'])
        add('H1','E05',r['record'],k,c,a,b,'frame_inclusive',r['step'])
    pairs1 = {}
    for r in rows(BASE/'H1/paired.csv'):
        name = r['source']
        ab = int(r['lo']),int(r['hi'])
        if name in pairs1:
            assert ab==pairs1[name]
        else:
            pairs1[name] = ab
            add('H1','paired',name,*H1_CASES[name],*ab,'frame_inclusive')
    assert set(pairs1)==set(H1_CASES)
    def stage(c,k):
        if c in ('high','upper'):
            return 's7' if k[0]=='A' else 'upper'
        return {'low':'lower','frc':'FRC'}.get(c,c.replace('step','s'))
    for r in rows(BASE/'H3/eit_windows.csv'):
        m = r['record']
        k = ('B' if m[0]=='J' else 'A')+m[1:]
        a,b = bounds(r,'first_s','last_s',True)
        assert int(r['n'])==b-a+1
        add('H3','eit_windows',m,k,stage(r['condition'],k),a,b,'inclusive',r['condition'])
    seen = set()
    for r in rows(BASE/'H4/eit.csv'):
        m,c = r['case'].split('_')
        k = ('B' if m[0]=='A' else 'A')+m[1:]
        a,b = bounds(r,'start_s','last_s',True)
        assert int(r['n'])==b-a+1
        trim = {'trim':20,'local':12}.get(r['test'],0)
        if (m,c,a,b,trim) in seen:
            continue
        seen.add((m,c,a,b,trim))
        variant={0:'full',12:'local',20:'trim'}[trim]
        add('H4','eit',r['case'],k,stage(c,k),a+trim,b-trim,'inclusive_before_trim',variant)
    for r in rows(BASE/'H4/heights.csv'):
        k='A'+r['record'][1:]
        assert int(r['frames'])==N[k]
        add('H4','heights',r['record'],k,stage(r['state'],k),*bounds(r),'exclusive',r['state'])
    for k,r in h5.items():
        if r['n']:
            c = 'upper' if k[0]=='B' else 'FRC' if k in ('A01','A04','A06') else 's7'
            add('H5','signals',k,k,c,*bounds(r,inclusive=True),'inclusive')
    assert {r['uid'] for r in rows(BASE/'H6/windows.csv')}=={'У1','У3'}
    for series,local in [(JUL,'У1'),(SEP,'У3')]:
        line = dict.fromkeys(cross[0],'')
        line.update(method='Scorpion',series=series,local=local,branch='H6',
                    table='windows',relation='participant_only')
        cross.append(line)
    save('crosswalk',cross)
    print('windows, crosswalk',len(target),len(cross))
    return target,pairs1


def mask(pair,a,b):
    return (pair[:,0]>=a) & (pair[:,1]<=b)


def counts(pair,a,b,left,right):
    i,j = pair.T
    valid = mask(pair,a,b)
    ok = valid & mask(pair,left+10,right-9)
    inner = ok & mask(pair,a+10,b-9)
    return valid,ok,inner


def pair_audit(target,pairs1,data,ev,h7,h1):
    coef,even,measure = h7.greit()
    digest(E/'arc/bench06.mat')
    official = {(r['code'],r['stage'],r['method']):r for r in rows(BASE/'H7/pairs.csv')}
    private, allcounts, edges = [], [], []
    def evaluate(t,method,pp,lo,hi):
        k,c = t['h7_code'],t['condition']
        a,b = t['first_frame'],t['last_frame']
        local = method=='H1' or (method=='GMA' and k=='A06')
        left,right = (lo,hi) if local else (1,N[k])
        ma = method.endswith('MA') or method=='H1'
        assert (pp[:,0]<pp[:,1]).all() and (np.diff(pp,axis=1)<20).all()
        assert mask(pp,lo,hi).all()
        core = dict(window_id=t['window_id'],detector=method)
        for dx,dy in SHIFTS:
            l,r = a+dx,b+dy
            assert 1<=l<=r<=N[k]
            valid,ok,inner = counts(pp,l,r,left,right)
            sel = pp[valid]
            diag = mask(sel,max(left,l)+15,min(right,r)-15)
            row = dict(**core,d_first=dx,d_last=dy,first=l,last=r,
                beyond_parent=int(l<lo or r>hi),original=len(pp),n=len(sel),
                unique_max=len(set(sel[:,1])),n_ma_source=int(ok.sum()) if ma else '',
                n_ma_window=int(inner.sum()) if ma else '',
                n_pad15_window='' if ma else int(diag.sum()),
                n_trim10=int(mask(sel,l+10,r-10).sum()))
            allcounts.append(row)
            if dx or dy:
                continue
            if method=='GMA':
                t.update(n_parent=len(pp),n_pair=len(sel),unique_max=row['unique_max'],
                         n_ma_source=row['n_ma_source'],n_ma_window=row['n_ma_window'],
                         n_trim10=row['n_trim10'],private_table='pairs.csv')
            for n,(i,j) in enumerate(pp):
                private.append(dict(**core,ordinal=n+1,minimum=i,maximum=j,
                    time_min_s=(i-1)/20,time_max_s=(j-1)/20,dt_ms=50*(j-i),
                    original_first=lo,original_last=hi,filter_first=left,filter_last=right,
                    margin_filter_left=i-left,margin_filter_right=right-j,
                    margin_window_left=i-a,margin_window_right=b-j,
                    keep=int(valid[n]),ma_source=int(ok[n]) if ma else '',
                    ma_window=int(inner[n]) if ma else ''))
    for k,v in data.items():
        f = measure.get(k)
        wins = h7.windows(k,v.T,f)
        assert {c for c,a,b in wins} == set(ev[k]['windows'])
        y = -v.sum(axis=0)
        band = butter(3,(.7,3),btype='bandpass',fs=20,output='sos')
        filt4 = lambda x:sosfiltfilt(band,x,axis=1)
        full4,full7 = filt4(v),h7.separate(y,'BP')[0]
        for num,(c,x,z) in enumerate(wins):
            t = target[k,c]
            assert (x+1,z)==(t['parent_first'],t['parent_last'])
            ext = h7.detectors(k,f,num,v.T,coef,even,x,z)
            assert set(ext)==set(ev[k]['windows'][c])
            for method,ee in ext.items():
                pp = h7.select(ee,x,z)+1
                eq(pp,np.array(ev[k]['windows'][c][method]).reshape(-1,2))
                if (k,c,method) in official:
                    q = official[k,c,method]
                    assert len(pp)==int(q['n']) and len(set(pp[:,1]))==int(q['unique_max'])
                evaluate(t,method,pp,x+1,z)
            a,b = t['first_frame']-1,t['last_frame']
            for meth,pad,whole,local in [
                ('H4_band',21,full4[:,a:b],filt4(v[:,a:b])),
                ('H7_VBP',15,full7[a:b],h7.separate(y[a:b],'BP')[0])]:
                for cut in (0,1,10,pad):
                    sl = slice(cut,-cut or None)
                    e = local[...,sl]-whole[...,sl]
                    edges.append(dict(window_id=t['window_id'],filter=meth,padlen=pad,
                        trim_each=cut,n_frames=b-a-2*cut,file_left=a,file_right=N[k]-b,
                        relative_norm_pct=round(100*np.linalg.norm(e)/np.linalg.norm(whole[...,sl]),8)))
    pp1 = rows(W/'H1/pairs_common.csv')
    for name,(k,c) in H1_CASES.items():
        lo,hi = pairs1[name]
        pp = h1.extrema(data[k],lo,hi)
        eq(pp,[[int(r['low']),int(r['high'])] for r in pp1 if r['source']==name])
        evaluate(target[k,c],'H1',pp,lo,hi)
    assert len(allcounts)==(31*9+4)*17
    print('pairs,shifted groups,filter checks',len(private),len(allcounts),len(edges))
    save('pairs',private,OUT)
    save('pair_counts',allcounts)
    save('filters',edges)
    save('windows',list(target.values()))
    return measure


def time_check(t,data,h5):
    h2 = load(BASE/'H2/h2.py')
    r1 = {q['tag']:q for q in rows(BASE/'H2/selection.csv')}
    tab = []
    for (k,c),win in t.items():
        a,b = win['first_frame'],win['last_frame']
        v = data[k].T
        u = v[a-1:b]
        if win['status']=='primary':
            old = r1[k]
            peaks = [max(h2.windows(v,z),key=lambda lr:v[slice(*lr)].mean())
                     for z in (.004,.006,.008)]
            assert (max(x for x,y in peaks)+1,min(y for x,y in peaks))==(a,b)
            for key,val in h2.summary(u).items():
                assert abs(float(old[key])-val)<5.1e-9
        if win['status']=='diagnostic':
            continue
        hm = ''
        if (win['status']=='primary' or c=='FRC') and h5[k]['n']:
            i,j = bounds(h5[k],inclusive=True)
            hm = round(h2.distance(u.mean(0),v[i-1:j].mean(0)),8)
        move = {}
        for n in (1,10):
            move['max_shift%d_pct'%n] = round(max(h2.distance(u.mean(0),
                 v[a-1+x:b+y].mean(0)) for x,y in SHIFTS if max(abs(x),abs(y))==n),8)
        tab.append(dict(window_id=win['window_id'],**move,mean_to_H5_pct=hm,
                   **{key:round(value,8) for key,value in h2.summary(u).items()}))
    save('stability',tab)
    def mean(k,c):
        sel = t[k,c]
        return data[k][:,sel['first_frame']-1:sel['last_frame']].mean(1)
    contrasts = []
    tests = [('B02',c,'B04',c,'repeat_level') for c in ('upper','lower')]
    tests += [(k,'lower',k,'upper','within_record') for k in ('B02','B04')]
    tests += [(k,'s1',k,'s7','within_record') for k in ('A02','A05','A08')]
    tests += [(x,'FRC',y,c,'same_nominal_height') for x,y in
              [('A01','A02'),('A04','A05'),('A06','A08')] for c in ('s1','s7')]
    for x,c,y,d,kind in tests:
        a,b = mean(x,c), mean(y,d)
        contrasts.append(dict(first_window_id=t[x,c]['window_id'],
                   second_window_id=t[y,d]['window_id'],comparison=kind,
                   sum_change_pct=round(100*(b.sum()/a.sum()-1),8),
                   vector_distance_pct=round(h2.distance(a,b),8)))
    save('contrasts',contrasts)


def replay(t,data,measure,h7,ev):
    h0 = rows(W/'H0/pairs.csv')
    swaps = rows(BASE/'H7/swaps.csv')
    old7 = rows(BASE/'H7/e05.csv')
    old3 = rows(BASE/'H3/eit_holdout.csv')
    summary = rows(W/'H0/windows.csv')
    review = rows(BASE/'coordinator/comparison.csv')
    expected = {(r['mode'],int(r['fat_ohm_m']),r['selection']):r for r in review}
    assert len(h0)==68 and len(expected)==len(review)==56
    shifts = {(0,0):'H2',(-1,0):'H2_earlier_1_frame',(10,-10):'H2_trim_0.5s'}
    check, ops, log = [], [], []
    nmatch = 0
    for step in range(8):
        k,c = ('A08','s'+str(step)) if step else ('A06','FRC')
        w = t[k,c]
        v,m = data[k],measure[k]
        a,b = w['first_frame'],w['last_frame']
        pp = (m['pairs'][step-1] if step else m['pairs']).astype(int)
        frame = int(np.atleast_1d(m['frames'])[max(0,step-1)])
        eq(v,m['vv'])
        assert a<=frame<=b
        if step:
            for folder in (E,E/'arc'):
                legacy = mat(folder/'frames08.mat')
                eq(legacy['st'],m['st'])
                eq(legacy['sp'],m['sp'])
                eq(legacy['frames'],m['frames'])
                goal = pp.copy()
                if step==1:
                    eq(goal[5],[118,124])
                    goal[5,1]=125
                eq(legacy['pairs'][step-1],goal)
        wh = next(r for r in summary if int(r['step'])==step)
        assert frame==int(wh['anchor_frame']) and len(pp)==int(wh['n'])
        h = [r for r in h0 if int(r['step'])==step and r['record']==k[1:]]
        assert len(h)==len(pp)
        for num,((i,j),r) in enumerate(zip(pp,h),1):
            assert [num,i,j]==[int(r[x]) for x in ('ordinal','minimum','maximum')]
            assert [(i-1)/20,(j-1)/20,50*(j-i)]==[float(r[x]) for x in
                   ('time_min_s','time_max_s','interval_ms')]
        diff = v[:,pp[:,1]-1]-v[:,pp[:,0]-1]
        cases = [('E04',mode,0,E/'e04'/mode/((f'step{step}' if step else 'frc')+'.mat'))
                 for mode in ('fat_box','fat_exact')]
        cases += [('E05',mode,fat,E/'e05'/mode/f's{step}_f{fat:02d}.mat')
                 for mode in ('box','free') for fat in (5,10,15,20,25,30,40)]
        for family,mode,fat,path in cases:
            obj = mat(path)
            f,pulse = obj['f'],obj['pulse']
            eq(f['pairs'],pp)
            eq(f['y'],v[:,frame-1])
            eq(f['names'],['background','blood','bones','lungs','fat'])
            eq(f['fixed'],[0,0,1,0,int(family=='E05')])
            eq(pulse['free'],[1,1,0,1,1])
            assert int(f['frame'])==frame and f['S'].shape==(208,5)
            if fat:
                assert obj['rho_fat']==fat and abs(1/f['sigma'][4]-fat)<1e-8
            ops.append(dict(window_id=w['window_id'],family=family,mode=mode,
                rho_fat_fixed=fat or '',ref_frame=frame,ref_time_s=(frame-1)/20,
                n_pairs=len(pp),n_inside=int(mask(pp,a,b).sum()),
                base_fixed=''.join(map(str,f['fixed'].astype(int))),
                pulse_free='11101',matches_raw=1))
            if family!='E05':
                continue
            # Pivoted QR, independent of the coordinator's SVD implementation.
            use = pulse['free'].astype(bool)
            weights = np.abs(f['V_pred'])[:,None]
            assert weights.min()>0
            design = (f['S'][:,use]*f['sigma'][use])/weights
            coeff,_,rank,_ = lstsq(design,diff/weights,lapack_driver='gelsy')
            assert rank==4
            np.testing.assert_allclose(np.expm1(-coeff),pulse['cycle_delta'],atol=1e-10,rtol=0)
            heart = coeff[1]
            rho = 1/f['sigma'][1]
            whole = rho*np.expm1(-np.median(heart))
            np.testing.assert_allclose(whole,pulse['delta'][1],atol=1e-9,rtol=0)
            if mode=='box':
                src3 = next(r for r in old3 if int(r['step'])==step and int(r['fat_ohm_m'])==fat)
                assert int(src3['n'])==len(pp) and abs(float(src3['delta_heart_ohm_m'])-whole)<1e-7
            if mode=='box' and fat==5:
                np.testing.assert_allclose(heart,[float(r['log_sigma_change']) for r in h],
                                           atol=1e-10,rtol=0)
                assert abs(whole-float(wh['delta_rho']))<1e-9
            if fat==20 and (mode=='box' or step==7):
                row = next(r for r in swaps if r['code']==k and r['stage']==c and
                           r['mode']==mode and r['start']==r['end']=='G')
                ref7 = next(r for r in old7 if r['code']==k and r['stage']==c and
                            r['mode']==mode and r['test']=='selection' and
                            r['method']=='GMA' and r['signal']=='raw')
                assert len(pp)==int(ref7['n']) and abs(whole-float(ref7['heart']))<1e-9
                dbp = np.asarray(ev[k]['windows'][c]['DBP'])
                ix,_ = h7.match(pp,dbp)
                assert len(ix)==int(row['n'])
                np.testing.assert_array_equal(np.sort(ix),np.arange(7 if step==1 else len(pp)))
                gg = rho*np.expm1(-np.median(heart[ix]))
                assert abs(gg-float(row['heart']))<1e-9
            for n,x in enumerate(heart,1):
                log.append(dict(window_id=w['window_id'],mode=mode,fat_ohm_m=fat,
                                ordinal=n,log_sigma=x,delta_ohm_m=rho*np.expm1(-x)))
            scenarios = [('H0',w['parent_first'],w['parent_last'])]
            scenarios += [(shifts.get((i,j),'shift'),a+i,b+j) for i,j in SHIFTS]
            for label,l,r in scenarios:
                ok = mask(pp,l,r)
                assert ok.any() and l<=frame<=r
                if step==7 and label=='H2':
                    eq(np.where(ok)[0]+1,[4,5,6,7,8])
                rel = np.expm1(-np.median(heart[ok]))
                point = rho*np.expm1(-heart[ok])
                vals = dict(n=int(ok.sum()),ref_frame=frame,rho_heart_ohm_m=rho,
                    pct=100*rel,delta_logfirst_ohm_m=rho*rel,
                    delta_median_ohm_m=np.median(point),positive=int((point>0).sum()))
                if step==7 and label!='shift':
                    goal = expected[(mode,fat,label)]
                    assert (goal['series'],goal['record'],goal['stage'])==(SEP,'08','7')
                    assert all(abs(z-float(goal[key]))<=5.1e-9 for key,z in vals.items())
                    nmatch += 1
                check.append(dict(window_id=w['window_id'],step=step,mode=mode,fat_ohm_m=fat,
                    selection=label,first=l,last=r,heart_bound=int(f['bound'][1]),
                    lung_bound=int(f['bound'][3]),**{key:round(z,10) for key,z in vals.items()}))
    assert nmatch==56 and len(ops)==128 and len(log)==952
    print('operators, coefficients, REVIEW matches',len(ops),len(log),nmatch)
    save('anchors',ops)
    save('estimates',check)
    save('coefficients',log,OUT)


def july(t,data,ev,h1):
    original = rows(BASE/'H1/paired.csv')
    checks = []
    for no,folder in [('02','patient_v3'),('04','patient_inspiration_candidate_04')]:
        k = 'B'+no
        v = data[k]
        w = t[k,'upper']
        a,b = w['first_frame'],w['last_frame']
        label = 'July'+no
        row = next(r for r in original if r['source']==r['operator']==label)
        lo,hi = int(row['lo']),int(row['hi'])
        op = h1.july_model(LEG,no,v,lo,hi)
        for filename,sha in h1.FILES.items():
            assert digest(Path(filename))==sha
        h3 = mat(LEG/folder/'reference_prediction.mat' if no=='02' else W/'H3/J04_model.mat')
        for field,target in [('sigma','sigma'),('S','S'),('Vpred','V_pred'),('Vref','y')]:
            arr = h3[field]
            if field in ('S','sigma'):
                arr = arr[...,[0,3,2,1,4]]
            np.testing.assert_allclose(arr,op[target],rtol=1e-10,atol=1e-13)
        if no=='02':
            for directory in ('stl_effective_fit_q64_v1','stl_effective_fit_belt_minus20_v1'):
                f = mat(LEG/directory/'STL.mat')
                info = js(LEG/directory/'effective_fit.local.json')
                assert info['frequency_Hz']==79505 and info['current_A']==.007234
                assert info['names']==['soft_background','lung','bone','heart','fat']
                assert f['S_eit'].shape==(208,5)
                residual = 100*np.linalg.norm(op['y']-f['V_eit'])/np.linalg.norm(op['y'])
                assert abs(residual-f['row']['eit_relative_residual_pct'])<1e-9
        for method,pp,L,R in [('H1',h1.extrema(v,lo,hi),lo,hi),
            ('GMA',np.asarray(ev[k]['windows']['upper']['GMA']),w['parent_first'],w['parent_last'])]:
            fit = h1.fit(op,v[:,pp[:,1]-1]-v[:,pp[:,0]-1])
            if method=='H1':
                assert abs(fit['pct']-float(row['pct']))<1e-9
            sets = [('original',L,R),('ma_window',a+10,b-9)]
            sets += [('H2' if i==j==0 else 'shift',a+i,b+j) for i,j in SHIFTS]
            for label1,l,r in sets:
                used = mask(pp,l,r)
                if label1=='ma_window':
                    used &= mask(pp,L+10,R-9)
                rel = np.expm1(-np.median(fit['c'][1,used]))
                checks.append(dict(window_id=w['window_id'],operator=label,
                    base_first=lo,base_last=hi,detector=method,selection=label1,
                    first=l,last=r,n=int(used.sum()),positive=int((fit['c'][1,used]<0).sum()),
                    rho_heart_ohm_m=round(1/op['sigma'][1],9),pct=round(100*rel,9),
                    delta_logfirst_ohm_m=round(rel/op['sigma'][1],9),
                    base_residual_pct=round(op['residual_pct'],9)))
    save('july_check',checks)
    print('July source checks',len(checks))


def run():
    if not __debug__:
        raise RuntimeError('Assertions required')
    OUT.mkdir(exist_ok=True,parents=True)
    manifests()
    h7,h1 = load(BASE/'H7/h7.py'),load(BASE/'H1/audit.py')
    data,ev,h5 = source_check(h7,h1)
    target,pairs1 = make_windows(h5)
    time_check(target,data,h5)
    measure = pair_audit(target,pairs1,data,ev,h7,h1)
    replay(target,data,measure,h7,ev)
    july(target,data,ev,h1)
    digest(BASE/'H0/pairs.py')
    digest(BASE/'H0/README.md')
    digest(BASE/'coordinator/REVIEW.md')
    digest(BASE/'coordinator/WORK.md')
    digest(BASE/'coordinator/jobs.json')
    save('inputs',[dict(path=str(p),sha256=s) for p,s in sorted(SOURCE.items())],OUT)


if __name__ == '__main__':
    run()

