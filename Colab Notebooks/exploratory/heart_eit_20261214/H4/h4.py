"""H4. Conditional pulse prediction with existing finite-element operators."""
import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, detrend, periodogram

HERE = Path(__file__).resolve().parent
N = HERE.parents[2]
ROOT = N.parent
RUN = N/'.notebook-runs'/HERE.parent.name/'H4'
E = N/'.notebook-runs/eit_september_20261214'
A = N/'Отчёт_ГПХ_РНЦХ/pulmovista_check_20261028/local'
X = ROOT/'Experiments/scorpion_20261022'
F = X/'derived/exploratory/fem_smart_20261026'
B = N/'exploratory/back_measurement_20261123'
NOV = ROOT/'MATLAB_TRKG4_real_subjects/output/exploratory/scorpion_20261214'
sys.path[:0] = [str(B), str(N/'exploratory/scorpion_20261214')]
from verify_exports_20261119 import HEADER, ARCHIVE_SHA256, identify
from limits import classify, anchor, MATERIALS, bounds
from numpy.linalg import norm
SOURCES = {}


def trace(path):
    if path not in SOURCES:
        with path.open('rb') as src:
            SOURCES[path] = hashlib.file_digest(src, 'sha256').hexdigest()
    return SOURCES[path]


def js(path):
    trace(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def mat(path):
    trace(path)
    return loadmat(path, simplify_cells=True)


def read(path):
    trace(path)
    return list(csv.DictReader(path.read_text(encoding='utf-8-sig').splitlines()))


def save(name, rows, out=HERE):
    with (out/name).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, '.9g') if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def band(y, fs, edges):
    return sosfiltfilt(butter(3, edges, fs=fs, btype='bandpass', output='sos'), y, axis=-1)


def lag(y, fs, limits):
    # Phase delay of second curve relative to first at the shared peak, modulo a period.
    freq, spec = periodogram(y, fs, window='hann', nfft=max(4096, 8*y.shape[1]))
    use = (freq >= limits[0]) & (freq <= limits[1])
    power = spec[:, use]
    f = freq[use][(power/power.sum(axis=1, keepdims=True)).sum(axis=0).argmax()]
    ph = (y-y.mean(axis=1, keepdims=True)) @ (np.hanning(y.shape[1]) *
           np.exp(-2j*np.pi*f*np.arange(y.shape[1])/fs))
    return f, -1000*np.angle(ph[1]*ph[0].conjugate())/(2*np.pi*f)


def groups(drive, sense, width=1):
    assert set(zip(drive, sense)) == set(zip(sense, drive)) and len(set(zip(drive, sense))) == 208
    for k in range(0, 16, width):
        test = drive//width == k//width
        train = (~test) & (sense//width != k//width)
        assert not set(zip(drive[test], sense[test])).intersection(zip(sense[train], drive[train]))
        yield test, train


def channels():
    op = mat(A/'measurement_audit_v1/operators.mat')
    d = op['nominal_I'].argmin(1)
    s = op['nominal_M'].argmax(1)
    np.testing.assert_array_equal(d, op['reader_I'].argmin(1))
    np.testing.assert_array_equal(s, op['reader_M'].argmax(1))
    assert np.allclose(op['nominal_I'].max(1), .007234)
    for rec in ('06','08'):
        b = mat(E/'arc'/f'bench{rec}.mat')['op']
        M = b['M'].toarray().reshape((208,16,16))
        i = np.any(M != 0, axis=2).argmax(axis=1)
        np.testing.assert_array_equal(b['I'][:,i].T, op['nominal_I'])
        np.testing.assert_array_equal(M[np.arange(208), i], op['nominal_M'])
    return d, s


def solve(j, y, lam=0.):
    q = norm(j,axis=0)
    assert np.min(q) > 0
    u, s, v = np.linalg.svd(j/q, full_matrices=False)
    assert s[-1] > 1e-10
    return ((v.T * (s/(s*s+lam**2))) @ (u.T @ y))/q[:,None]


def predict(j, y, blocks, lam=0.):
    pred = np.full_like(y, np.nan)
    for test, train in blocks:
        pred[test] = j[test] @ solve(j[train], y[train], lam)
    assert np.isfinite(pred).all()
    return pred


def projection(j):
    other = j[:,:3]
    change = solve(other, j[:,3:4]).ravel()
    rem = j[:,3]-other@change
    return norm(rem)/norm(j[:,3]), change


def evaluate(label, j, v, y, blocks, mode, extra=None):
    weight = 1/abs(v) if mode != 'uniform' else np.ones(208)
    lam = .2 if mode == 'ridge' else 0
    if mode == 'gain':
        extra = v
    if extra is not None:
        j = np.column_stack((j[:,:3], extra, j[:,3]))
    w = weight[:,None]
    data, design = w*y, w*j
    fixed = design[:,:-1]
    same = fixed.copy()
    same[:,0] += design[:,-1]
    result = dict(label, test=mode)
    parts = {}
    for key, k in [('zero',fixed), ('equal',same), ('free',design)]:
        pred = predict(k, data, blocks, lam)
        residual = data-pred
        result[key+'_pct'] = 100*norm(residual)/norm(data)
        result[key+'_mohm'] = 1000/.007234*norm(residual/w)/np.sqrt(y.size)
        parts[key] = residual
    result['gain_pp'] = result['zero_pct']-result['free_pct']
    result['win_groups'] = sum(int(norm(parts['zero'][test])>norm(parts['free'][test])) for test,_ in blocks)
    result['n_groups'] = len(blocks)
    result['gain_first_pp'],result['gain_last_pp'] = [
        100*(norm(parts['zero'][:,t])-norm(parts['free'][:,t]))/norm(data[:,t])
        for t in np.array_split(np.arange(y.shape[1]), 2)]
    x = solve(design, data, lam)
    x0 = solve(fixed, data, lam)
    result['f_rms_log_pct'] = 100*np.sqrt(np.mean(x[-1]**2))
    result['s_rms_log_pct'] = 100*np.sqrt(np.mean(x[0]**2))
    result['s_zero_rms_log_pct'] = 100*np.sqrt(np.mean(x0[0]**2))
    result['s_change_pct'] = 100*norm(x[0]-x0[0])/norm(x[0])
    result['h_change_pct'] = 100*norm(x[1]-x0[1])/norm(x[1])
    result['l_change_pct'] = 100*norm(x[2]-x0[2])/norm(x[2])
    for key, term in [('signal',y), ('soft',j[:,0:1]*x[0]), ('fat',j[:, -1:]*x[-1]),
                      ('wall',j[:,0:1]*x[0]+j[:,-1:]*x[-1]), ('soft_zero',j[:,0:1]*x0[0])]:
        result[key+'_rms_mohm'] = 1000/.007234*norm(term)/np.sqrt(y.size)
    result['soft_fat_r'] = np.corrcoef(x[0],x[-1])[0,1]
    result['peak_hz'],result['fat_lag_ms'] = lag(x[[0,-1]],20,(.8,1.7))
    frac, coeff = projection(design[:,[0,1,2,-1]])
    result['unique_fat_pct_base'] = 100*frac
    result['exchange_s'],result['exchange_h'],result['exchange_l'] = coeff
    result['cond_normalized'] = np.linalg.cond(design/norm(design,axis=0))
    return result


def eit_cases():
    july = [a for a in js(A/'run_config.local.json')['recordings'] if a['group'].endswith('_july')]
    assert len(july)==4
    profiles=[]
    for source in july:
        hdr = source['header']
        assert trace(Path(source['path'])) == source['sha256']
        assert (hdr['frequency_khz'],hdr['frame_rate_hz'],hdr['amplitude_uA']) == (79.505,20,7234)
        number = int(source['key'][-2:])
        reader = mat(A/(source['key']+'_reader.mat'))
        v = reader['vv']
        assert v.shape == (208,hdr['frames_from_size']) and reader['fs_hz']==20
        np.testing.assert_allclose(np.diff(reader['times_s']),.05,atol=1e-7)
        verify_eit(Path(source['path']), v)
        g = v.sum(0).reshape(-1,20).mean(1)
        profiles.append(dict(record='A%02d'%number,sec=len(g),span_pct=100*np.ptp(g)/abs(np.median(g))))
        if number not in (2,4):
            continue
        for hi, lo, end in ([(True,36,44),(False,52,59)] if number==2 else [(True,30,37),(False,18,24)]):
            for layout,folder in [('stl','stl_effective_fit_q64_v1'),('lower','stl_effective_fit_belt_minus20_v1')]:
                a = mat(A/folder/'STL.mat')
                info = js(A/folder/'effective_fit.local.json')
                assert info['frequency_Hz']==79505 and info['current_A']==.007234
                assert info['names']==list(MATERIALS) and info['fixed_indices']==[3,5]
                assert a['row']['converged'] and a['row']['residual_derivative_relative_error']<1e-5
                np.testing.assert_allclose(1/a['sigma'],a['row']['rho_ohm_m'])
                yield 'A%02d_'%number+('high' if hi else 'low'), layout, v, lo*20, end*20+1, a['S_eit'], a['sigma'], a['V_eit'], [0,3,1,4], a['JV_eit'], ''
    save('july.csv',profiles)
    for rec,digest in [('06','d963cb058bea50968a55e3919c391891a5e637c5c4c4cc0054b55168a26df4db'),
                       ('08','51c3578f783299250c466119e8d096cbd2a9ec6636be7f4b1b9f46202086e43d')]:
        assert trace(E/'arc'/('rec'+rec+'.eit'))==digest
        signal=mat(E/'arc'/('frames06.mat' if rec=='06' else 'solo08.mat'))
        verify_eit(E/'arc'/('rec'+rec+'.eit'), signal['vv'])
        for step in ([0] if rec=='06' else range(1,8)):
            tag = f'step{step}' if step else 'frc'
            lo = int(np.atleast_1d(signal['st'])[max(0,step-1)])-1
            end = int(np.atleast_1d(signal['sp'])[max(0,step-1)])
            paths = [('e04', E/'e04/fat_exact'/(tag+'.mat'))]
            if step in [0,7]:
                paths.extend((f'{kind}{rho}',E/'e05'/kind/f's{step}_f{rho:02d}.mat')
                             for kind in ('free','box') for rho in (5,10,15,20,25,30,40))
            for layout, path in paths:
                a = mat(path)['f']
                assert a['exact'] and a['converged'] and list(a['names'])==['background','blood','bones','lungs','fat']
                yield 'B'+rec+'_'+tag,layout,signal['vv'],lo,end,a['S'],a['sigma'],a['V_pred'],[0,1,3,4],None,','.join(a['names'][a['bound'].astype(bool)])


def run_eit():
    d,s=channels()
    blocks=list(groups(d,s))
    rev=[np.flatnonzero((d==b)&(s==a))[0] for a,b in zip(d,s)]
    results=[]
    for case,layout,vv,lo,end,S,sigma,v,idx,shape,bounds in eit_cases():
        assert norm(S-S[rev])<1e-8*norm(S)
        j = -S[:,idx]*sigma[idx]
        y=band(vv,20,(.7,3))[:,lo:end]
        mean=vv[:,lo:end].mean(1)
        label=dict(case=case,layout=layout,start_s=lo/20,last_s=(end-1)/20,
                   n=end-lo,level_pct=100*(mean.sum()/np.median(vv.sum(0))-1),
                   base_error_pct=100*norm(mean-v)/norm(mean),bound_or_fixed=bounds,
                   **dict(zip(('rho_s','rho_h','rho_l','rho_f'),1/sigma[idx])))
        cases=[('base',y,blocks,None)]
        if layout in ('stl','e04','box20','free20','lower'):
            local=detrend(vv[:,lo:end])
            cases.extend([('uniform',y,blocks,None),('ridge',y,blocks,None),
                          ('block4',y,list(groups(d,s,4)),None),('gain',y,blocks,None),
                          ('trim',y[:,20:-20],blocks,None),
                          ('local',band(local,20,(.7,3))[:,12:-12],blocks,None)])
            if shape is not None:
                cases.append(('geometry',y,blocks,shape))
        for mode,signal,folds,extra in cases:
            results.append(evaluate(label,j,v,signal,folds,mode,extra))
    save('eit.csv',results)

def verify_eit(path, vv=None):
    import re
    data = path.read_bytes()
    version, start = map(int,np.frombuffer(data[:8], '<u4'))
    header = data[:start].decode('latin1')
    for key, expected in [('Framerate [Hz]',20),('Amplitude [uA]',7234),('Frequency [kHz]',79.505)]:
        assert float(re.search(re.escape(key)+r':\s*([^\r\n]+)',header)[1]) == expected
    n, tail = divmod(len(data)-start,5495)
    assert (version,tail)==(51,8)
    raw = np.ndarray((n,600), '<f8', data, start+16, (5495,8)).T
    counts = np.ndarray((n,), '<u2', data, start+5491, (5495,))
    assert np.all(np.diff(counts)==1)
    measured=.00098242*raw[:208]-.00019607*raw[322:530]
    if vv is not None:
        np.testing.assert_array_equal(measured,vv)
    return measured


def belt_levels(sept=None):
    # Six separate intervals. The first two levels have no matching saved fat operator.
    hashes={1:'0bbc5f79c144bf91278039f4f51dacfab7cb1fbe5b8975647a2cdc1913901658',
            2:'fccbcb4f2d0ecd97b68f8e4fe128a7f13356482264614bdc136589357ea3f933',
            4:'2042ed5ade91a42bde03ee5ad4717e63c47a0267dfad6d4a0631c237f21d3cb2',
            5:'ee7ff8c3388209762e2b0ce9152679745977368227b5db9169032b2111e3b3fb'}
    rows=[]
    for rec,height,lo,hi,state in [(1,0,5,11,'frc'),(2,0,49,55,'upper'),
                                  (4,10,5,11,'frc'),(5,10,67,73,'upper'),
                                  (6,-10,5,11,'frc'),(8,-10,58,64,'upper')]:
        if rec in hashes:
            path=RUN/f'M{rec:02d}.eit'
            if sept:
                src=sept/f'ID_SC_{rec:02d}_001.eit'
                assert trace(src)==hashes[rec]
                path.write_bytes(src.read_bytes())
            assert trace(path)==hashes[rec]
        else:
            path=E/'arc'/f'rec{rec:02d}.eit'
        v=verify_eit(path)
        window=slice(lo*20,hi*20)
        y=band(v,20,(.7,3))[:,window]
        g=v.sum(0).reshape(-1,20).mean(1)
        rows.append(dict(record=f'B{rec:02d}',height_mm=height,state=state,start_s=lo,end_s=hi,
                         frames=v.shape[1],level_relative_to_first5_pct=100*(np.mean(g[lo:hi])/np.mean(g[:5])-1),
                         span_1s_pct=100*np.ptp(g[lo:hi])/abs(np.mean(g[lo:hi])),
                         all_channels_rms_mohm=1000/.007234*norm(y)/np.sqrt(y.size)))
    save('heights.csv',rows)


def text_data(path):
    trace(path)
    header, body = path.read_bytes().split(b'\n',1)
    assert tuple(header.decode('ascii').split())==HEADER
    y=np.loadtxt(BytesIO(body.replace(b',',b'.')),usecols=(0,3,4)).T
    assert np.all(np.isfinite(y)) and np.all(np.diff(y[0])%256==1)
    return y[1:]


def extract_nov(archive):
    assert trace(archive)==ARCHIVE_SHA256
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.lower().endswith('.txt'):
                person,pose,group,size=identify(name)
                if (person,group)==('U1','back_arm'):
                    (RUN/f'{pose}_{size}.txt').write_bytes(z.read(name))


def check_anchor(rho):
    assert classify(rho,mode='primary',frequency_hz=100000,device='Scorpion') == ('bound_active',['heart'])
    np.testing.assert_allclose(rho,anchor,rtol=1e-12)


def october():
    def by_id(records):
        return {r['record_id']:r for r in records}
    ids=by_id(js(X/'record_identity.json')['records'])
    links=by_id(js(X/'derived/scorpion_bin_review/txt_binary_matches.local.json')['matches'])
    annotations=by_id(js(X/'annotations/session_1140/candidate_annotations.local.json')['records'])
    role=by_id(js(X/'derived/exploratory/session_3340/summary.local.json')['records'])
    for who, id_code, tt in [('A','N',1),('B','Y',2)]:
        for num,size,ttkind in [(4,140,'2x2'),(1,140,'2x2'),(5,100,'2x2'),(6,60,'2x2'),(7,60,'1x1')]:
            key=f'SCV2-{id_code}-{num:03d}'
            source,link,mark,meta=ids[key],links[key],annotations[key],role[key]
            raw=X/source['raw_relative_path']
            assert trace(raw)==source['sha256']==mark['source_sha256']==link['txt_sha256']==meta['source_sha256']
            assert link['bin_id']=='SCV2-BIN-002' and link['counter_equal_all_rows']
            assert meta['physical_channel_roles']=={'ttrkg':tt,'lateral':3-tt}
            assert mark['fs_hz']==1000 and meta['context']['lateral_size_mm']==size
            assert meta['context']['ttrkg_variant']==ttkind
            data=text_data(raw)[[tt-1,2-tt]]
            assert data.shape[1]==link['matched_rows']
            base=F/source['subject_id']
            ref=js(base/'reference_materials.local.json')
            assert ref['frequency_hz']==100000 and not ref['fitted_gain'] and not ref['individual_fitted']
            assert list(MATERIALS)==ref['material_order']
            qc=js(base/'cem/cem_contacts_qc.local.json')
            assert qc['CEM_contacts_QC_passed']
            code=f'L{size}_TT{ttkind}'
            model=js(base/'electrical'/f'answer_{code}_q4096_inhale.local.json')
            check_anchor(model['rho_ohm_m'])
            assert model['case_id']==code and model['rule']==4096 and model['active_material_indices']==[1,2,4,5]
            assert model['port_order']==['TT_drive','TT_measure','lateral_drive','lateral_measure']
            J=np.array(model['jacobian_logrho'])
            np.testing.assert_allclose(J,J.transpose(1,0,2),atol=1e-8)
            own=J[[1,3],[0,2]]
            cross=J[[1,3],[2,0]]
            pred=np.array([model['ttrkg_Z_ohm'],model['lateral_Z_ohm']])
            windows=mark['switching_windows_s'] if num==4 else [
                ('both',*(s/1000 for s in mark['inner_windows_samples_half_open']['inhale']))]
            for i,(state,lo,hi) in enumerate(windows):
                label=dict(person=who,day='10-22',record=f'{num:02d}.{i+1}',pair=state,mm=size,
                           tt=ttkind,posture='unspecified',breath='protocol' if num==4 else 'candidate',
                           start_s=lo,end_s=hi,prior_common_cycles='')
                yield label,data[:,round(lo*1000):round(hi*1000)],own,cross,pred


def november():
    bins=read(B/'bin_intervals_20261119.csv')
    hashes={
        'lying_100':'eeaf46d5d7fb794cb072e27e9cbfcb2e2db99573d3a9c231eec0b70575785afd',
        'lying_140':'609bd7e6aa256c3f98ba059a98c398345a1fa3f28c668ef95b439ef8ff545763',
        'lying_200':'296cbfa78f04629ac7b7fc08e70d467b634cd2e1b2e492c113a38477b4c8311e',
        'lying_60':'7d000ca731988cff0bccc92b26b47088844691e5da03caecb03fc2a704787fd5',
        'seated_100':'d8e398a8e862d229f8de3a3b74070ec688a4bc277cbcad3f97ba243832130289',
        'seated_140':'c244032485e29e6ea94fa6974d132000bb653524facab976a5efbf9cd2cbc392',
        'seated_200':'099ad39e0e112b70371d85f338e0a2c26e000cabe55f0d498a19b4d42c08664d',
        'seated_60':'3a871d554c4f55f21586810dd43b85c2dfeffbc2adccb196dabf1073c793f386'}
    for row in read(B/'pulse_levels_20261119.csv'):
        if (row['participant'],row['pair'],row['window'])!=('U1','back_arm','inspiration_candidate'):
            continue
        size,pose=int(row['size_mm']),row['posture']
        key=f'{pose}_{size}'
        path=RUN/(key+'.txt')
        assert trace(path)==hashes[key]
        q=text_data(path)
        matches=[a for a in bins if all(a[k]==row[k] for k in ('participant','pair','posture','size_mm'))]
        assert len(matches)==1 and q.shape[1]==int(matches[0]['samples']) and float(matches[0]['nominal_fs_hz'])==1000
        lo,hi=float(row['start_s']),float(row['stop_s'])
        y=q[:,round(lo*1000):round(hi*1000)]
        np.testing.assert_allclose(np.median(y,axis=1),[float(row[f'ch{i}_median_Z_ohm']) for i in [1,2]],atol=5.1e-7,rtol=0)
        models=[js(NOV/f'U1_{lead}_reference.local.json') for lead in ('arm',f'R{size}')]
        for a in models:
            check_anchor(a['rho'])
            assert a['participant']=='U1' and a['scenario']=='reference' and a['qc']['system_relative_residual']<1e-9
        own=np.array([a['J'] for a in models])[:,[0,1,3,4]]
        pred=np.array([a['Z'] for a in models])
        label=dict(person='A',day='11-19',record=key,pair='both',mm=size,tt='1x1',posture=pose,
                   breath='candidate',start_s=lo,end_s=hi,prior_common_cycles=int(row['common_cycles']))
        yield label,y[::-1],own,None,pred


def rms(a):
    return np.sqrt(np.mean(a*a,axis=-1))


def contacts():
    rows=[]
    def store(person,day,lead,contacts):
        area=[c['actual_area_mm2'] for c in contacts]
        rows.append(dict(person=person,day=day,lead=lead,n=len(area),min_mm2=min(area),max_mm2=max(area)))
    refs=js(X/'record_identity.json')['records']
    for person,code in [('A','N'),('B','Y')]:
        folder=F/next(r['subject_id'] for r in refs if r['record_id']==f'SCV2-{code}-001')
        qc=js(folder/'cem/cem_contacts_qc.local.json')
        for r in qc['scenarios']:
            if r['id'].startswith('L') and r['id'].endswith('_ttrkg'):
                assert len(r['contacts'])==12 and all(c['passed'] for c in r['contacts'])
                store(person,'10-22',r['id'][:-6],r['contacts'])
    plan=NOV/'plan.local.json'
    for row in (r for job in js(plan)['jobs'] if job['participant']=='U1' for r in job['contacts']):
        if row['lead'].startswith('L'):
            continue
        path=Path(row['path'])
        assert trace(path)==row['sha']
        ref=js(NOV/f"U1_{row['lead']}_reference.local.json")
        assert ref['plan_sha']==trace(plan)
        np.testing.assert_allclose(ref['J'],row['expected_j'],rtol=1e-8)
        qc=js(path.parent/'contact_qc.local.json')
        assert qc['passed']
        groups=qc['rows']
        current=groups if isinstance(groups,dict) else groups[row['index']-1]
        assert current['passed'] and current['size_mm']==(100 if row['lead']=='arm' else int(row['lead'][1:]))
        store('A','11-19',row['lead'],current['contacts'])
    assert len(rows)==13
    save('contacts.csv',rows)


def scorpion():
    checks,alt,controls=[],[],[]
    for cases in (october,november):
        for label,raw,own,cross,pred in cases():
            # Only simultaneous channels in each interval. No filtering across switches.
            arm,side=np.median(raw,axis=1)
            pulse=1000*band(detrend(raw),1000,(.7,3))[:,800:-800]
            broad=1000*band(detrend(raw),1000,(.7,8))[:,800:-800]
            if label['pair']!='both':
                k=int(label['pair']=='lateral_only')
                controls.append(dict(label,active_Z_ohm=[arm,side][k],active_rms_mohm=rms(pulse[k])))
                continue
            fr,ms=lag(pulse,1000,(.8,1.7))
            halves=[lag(t,1000,(.8,1.7))[1] for t in np.array_split(pulse,2,axis=1)]
            row=dict(label,tt_ohm=arm,side_ohm=side,tt_model=pred[0],side_model=pred[1],
                     tt_rms_mohm=rms(pulse[0]),side_rms_mohm=rms(pulse[1]),
                     tt_wide_mohm=rms(broad[0]),side_wide_mohm=rms(broad[1]),
                     r=np.corrcoef(pulse)[0,1],hz=fr,side_lag_ms=ms,
                     first_lag_ms=halves[0],last_lag_ms=halves[1],
                     cycles_at_peak=fr*pulse.shape[1]/1000)
            for i,channel in enumerate(('tt','side')):
                for k,region in enumerate(('s','l','h','f')):
                    row[f'J_{channel}_{region}']=own[i,k]
            checks.append(row)
            for scale in ([0,1,-1] if cross is not None else [0]):
                J=own if scale==0 else own+scale*cross
                # A differential identity, not a fit to individual baseline resistivities.
                for which,cols in [('soft_fat',[0,3]),('soft_lung',[0,1]),('soft_heart',[0,2])]:
                    j=J[:,cols]
                    x=np.linalg.solve(j,pulse/1000)
                    cond=np.linalg.cond(j/norm(j,axis=0))
                    err=norm(1000*j@x-pulse)/norm(pulse)
                    assert err<1e-9
                    parts=1000*j[:,1,None]*x[1]
                    idx=np.array([0,1,3,4])[cols]
                    lo,hi=np.log(np.asarray(bounds())[idx].T/np.asarray(anchor)[idx])
                    within=np.all((x>=lo[:,None]) & (x<=hi[:,None]))
                    alt.append(dict(label,source_sign=scale,model=which,condition=cond,
                                    standard_bounds=within,residual_fraction=err,soft_rms_log_pct=100*rms(x[0]),
                                    second_rms_log_pct=100*rms(x[1]),
                                    soft_tt_mohm=rms(pulse[0]-parts[0]),second_tt_mohm=rms(parts[0]),
                                    soft_side_mohm=rms(pulse[1]-parts[1]),second_side_mohm=rms(parts[1])))
    assert len(checks)==22 and len(controls)==4
    save('channels.csv',checks)
    save('controls.csv',controls)
    save('alternatives.csv',alt)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,help='Scorpion ZIP, 19 November. Omit after verified extraction.')
    parser.add_argument('--sept',type=Path,help='September ID_SC folder for 01, 02, 04, 05.')
    args=parser.parse_args()
    RUN.mkdir(exist_ok=True,parents=True)
    if args.archive:
        extract_nov(args.archive)
    contacts()
    scorpion()
    run_eit()
    belt_levels(args.sept)
    (RUN/'trace.json').write_text(json.dumps({str(k):v for k,v in SOURCES.items()},ensure_ascii=False,indent=2),encoding='utf-8')

