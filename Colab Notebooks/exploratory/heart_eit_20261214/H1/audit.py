"""Audit of relative EIT estimates. All frame indices in outputs start at 1."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
from numpy.linalg import norm
from scipy.io import loadmat
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
NB = HERE.parents[2]
E = NB / 'exploratory/eit_september_20261214'
RUN = NB / '.notebook-runs/eit_september_20261214'
WORK = NB / '.notebook-runs' / HERE.parent.name / 'H1'
sys.path.insert(0, str(WORK / 'lib'))
FAT = (5, 10, 15, 20, 25, 30, 40)
HASHES = {
    '01': '24de7659fa6c5ad6a3ebbbfe7be41b928b9649500bc2a3c0a15b09211b821182',
    '02': '2146f93953ab71a3f55238543da165d5af43daeb7e38f54341d22baff66de900',
    '03': 'a2a688ed4dcd444d372b3d2aefb09892f5722fbbb83845808f3e5bf4fe7686ac',
    '04': 'cd292830871c9693e587c33bf3e46dd323d262e29f839498fd58bbae299e784e',
    '06': 'd963cb058bea50968a55e3919c391891a5e637c5c4c4cc0054b55168a26df4db',
    '08': '51c3578f783299250c466119e8d096cbd2a9ec6636be7f4b1b9f46202086e43d'}
FILES = {}


def track(path):
    if str(path) not in FILES:
        with path.open('rb') as f:
            FILES[str(path)] = hashlib.file_digest(f, 'sha256').hexdigest()
    return path


def mat(path):
    return loadmat(track(path), simplify_cells=True)


def table(name, rows, dest=HERE):
    with (dest / (name+'.csv')).open('w', encoding='utf8', newline='') as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        out.writeheader()
        for row in rows:
            out.writerow({k: format(x, '.12g') if isinstance(x, (float, np.floating)) else x
                          for k, x in row.items()})


def record(path, code):
    raw = track(path).read_bytes()
    assert FILES[str(path)] == HASHES[code]
    ver, start = map(int, np.frombuffer(raw[:8], '<u4'))
    count, end = divmod(len(raw)-start, 5495)
    assert ver == 51 and end == 8 and raw[-8:] == bytes(8)
    hdr = raw[:start]
    july = code in ('01', '02', '03', '04')
    assert (b'15.07.2026' if july else b'28.09.2026') in hdr
    assert (b'ElBelt L' if july else b'ElBelt M') in hdr
    assert ('ID_SC_'+code+'_001.eit').encode() in hdr
    for label, value in [(b'Frequency [kHz]', 79.505), (b'Amplitude [uA]', 7234),
                         (b'Framerate [Hz]', 20)]:
        assert float(re.search(re.escape(label)+rb':\s*([.0-9]+)', hdr)[1]) == value
    gain = int(re.search(rb'Gain:\s*(\d+)', hdr)[1])
    # Calibration from E03 compare.py, verified against the actual stored inputs.
    x = np.ndarray((count, 600), '<f8', raw, start+16, (5495, 8)).T
    v = .00098242*x[:208] - .00019607*x[322:530]
    assert np.isfinite(v).all() and (np.median(v, axis=1) > 0).all()
    return v, gain


def trace(v):
    return 100*((v/np.median(v, axis=1)[:, None])-1).mean(axis=0)


def extrema(v, lo, hi):
    # Matched exploratory selector on both datasets, independent of tissue fits.
    # Moving mean includes 10 samples on the left and 9 on the right.
    z = -trace(v)[lo-1:hi]
    u = np.array([a-z[max(0, i-10):i+10].mean() for i, a in enumerate(z)])
    args = dict(distance=8, prominence=.30*np.ptp(u))
    low, high = (find_peaks(t, **args)[0] for t in (-u, u))
    pairs = []
    for i, a in enumerate(low):
        end = min(a+20, low[i+1] if i+1 < len(low) else len(u))
        b = high[(high > a) & (high < end)]
        if len(b):
            pairs.append((lo+a, lo+b[0]))
    assert len(pairs) >= 3
    return np.array(pairs)


def differences(v, pairs, lo, hi):
    a, b = pairs.T
    assert np.all((a >= lo) & (b <= hi) & (a < b) & (b-a < 20))
    assert np.all(b[:-1] < a[1:])
    return v[:, b-1]-v[:, a-1]


def fit(f, dv, weights=None, zero=False, common=False):
    # Order after harmonization: soft tissues, heart, bones, lungs, fat.
    idx = [0, 1, 3] if zero else [0, 1, 3, 4]
    K = f['S'][:, idx] * f['sigma'][idx]
    if common:
        K = np.column_stack((K, f['V_pred']))
    w = 1/abs(f['V_pred']) if weights is None else weights
    J, d = K*w[:, None], dv*w[:, None]
    c, _, rank, _ = np.linalg.lstsq(J, d, rcond=None)
    assert rank == K.shape[1]
    # The heart coefficient equals the partial regression after removing
    # the projection onto all other columns.
    other = np.delete(J, 1, axis=1)
    h = J[:, 1]-other@np.linalg.lstsq(other, J[:, 1], rcond=None)[0]
    unit = h/norm(h)
    projection = unit@d
    np.testing.assert_allclose(projection/norm(h), c[1], rtol=1e-10, atol=1e-12)
    med = np.median(c[1])
    pct = 100*np.expm1(-med)
    each = 100*np.expm1(-c[1])
    err = 100*np.median(norm(d-J@c, axis=0)/norm(d, axis=0))
    return dict(pct=pct, med=med, each=each, c=c, err=err, cond=np.linalg.cond(J),
                hnorm=norm(h), proj=np.median(projection), unit=unit,
                gain=1/norm(h), delta=pct/100/f['sigma'][1],
                max_log=np.max(np.abs(c)), w=w)


def controls(f, dv, fixed_w, observed):
    r = fit(f, dv)
    plain = fit(f, dv, np.ones(208))
    scalar = fit(f, dv, np.full(208, 1/norm(f['V_pred'])))
    common = fit(f, dv, common=True)
    fixed = fit(f, dv, fixed_w)
    obs = fit(f, dv, 1/abs(observed))
    zero = fit(f, dv, zero=True)
    np.testing.assert_allclose(plain['c'], scalar['c'], atol=1e-10, rtol=1e-10)
    scaled = fit(f, dv, 7*r['w'])
    np.testing.assert_allclose(r['c'], scaled['c'], atol=1e-10, rtol=1e-10)
    # Exact coordinate-wise extrema for independent weighted L2 balls per pair.
    # A monotone median reaches its endpoints when every error has the same sign.
    width = .01*norm(dv*r['w'][:,None],axis=0)*r['gain']
    bounds = []
    for sign in (-1,1):
        x = dv+sign*r['unit'][:,None]*(width/r['gain'])/r['w'][:,None]
        stressed = fit(f,x)
        np.testing.assert_allclose(stressed['c'][1],r['c'][1]+sign*width,atol=1e-12)
        bounds.append(stressed['pct'])
    return dict(pct=r['pct'], c_median=r['med'], delta=r['delta'], pct_zero=zero['pct'],
                noise_low=min(bounds), noise_high=max(bounds),
                pct_fixed_W=fixed['pct'], pct_observed_W=obs['pct'], pct_plain=plain['pct'],
                pct_plus_gain=common['pct'], cond_plus_gain=common['cond'],
                scalar_error=np.max(abs(r['c']-scaled['c'])),
                residual_pct=r['err'], cond=r['cond'], max_abs_log=r['max_log'],
                h_norm=r['hnorm'], signed_projection=r['proj'], gain_log=r['gain'],
                pair_min=min(r['each']), pair_max=max(r['each']),
                pair_iqr=np.ptp(np.percentile(r['each'], [25,75], method='hazen')),
                positive=int(sum(r['each']>0)))


def july_model(root, rec, v, lo, hi):
    import h5py
    folder, file = (('patient_v3','conditional_converged.mat') if rec=='02' else
                    ('patient_inspiration_candidate_04','conditional_fit.mat'))
    a = root/folder
    d = mat(a/'initial_forward.mat')
    expected = v[:,lo-1:hi].mean(axis=1)
    np.testing.assert_array_equal(np.flatnonzero(d['selected'])+1, np.arange(lo, hi+1))
    np.testing.assert_allclose(expected, d['Vref'], atol=1e-15, rtol=1e-13)
    with h5py.File(track(a/file)) as data:
        r = data['r']
        names = [''.join(chr(c) for c in data[x][:].flat) for x in r['names'][:].flat]
        assert names == ['soft_background', 'lung', 'bone', 'heart', 'fat']
        assert r['converged'][0,0] and r['gain'][0,0]==1
        assert list(r['fixed'][:].flat)==[0,0,1,0,1]
        np.testing.assert_allclose(data['Vref'][:].ravel(), expected, atol=1e-14)
        order = [0, 3, 2, 1, 4]
        f = dict(S=r['S'][:].T[:,order], sigma=r['sigma'][:].ravel()[order],
                 V_pred=r['V_pred'][:].ravel(), y=expected)
        e = 100*norm(expected-f['V_pred'])/norm(expected)
        np.testing.assert_allclose(e, r['residual_pct'][0,0], atol=1e-9)
        f['residual_pct'] = e
    return f


def span(group):
    s = {}
    for key in ['rho_heart','delta','pct','pct_zero','pct_fixed_W','pct_observed_W',
                'pct_plain','pct_plus_gain','c_median','h_norm','signed_projection']:
        x = [r[key] for r in group]
        s.update({key+'_5':x[0],key+'_40':x[-1],key+'_range':np.ptp(x)})
    for key in ['pct_zero','pct_fixed_W','pct_observed_W','pct_plain','pct_plus_gain']:
        s[key+'_max_shift'] = max(abs(r[key]-r['pct']) for r in group)
    s['iqr_median'] = np.median([r['pair_iqr'] for r in group])
    s['n_bound'] = sum(bool(r['bound']) for r in group)
    return s


def compare_matrices(a, b, dv):
    # Separate the effect of W, the derivative and the explicit log coordinate.
    # Intermediate combinations are algebraic controls, not forward solutions.
    ref = fit(a, dv)
    alt = fit(b, dv)
    dr = dict(a, sigma=b['sigma'])
    ds = dict(a, S=b['S'])
    sigma_only = fit(dr, dv)
    np.testing.assert_allclose(sigma_only['c'][1], ref['c'][1]*a['sigma'][1]/b['sigma'][1],
                               rtol=1e-10, atol=1e-12)
    other_sigma = b['sigma'].copy()
    other_sigma[1] = a['sigma'][1]
    checks = fit(dict(a,sigma=other_sigma),dv)
    np.testing.assert_allclose(checks['c'][1],ref['c'][1],atol=1e-12)
    # Exact decomposition in log space of the median coefficient ratio.
    assert ref['med']*alt['med']>0
    active = [0,1,3,4]
    signal = -np.log1p(.01)*a['S'][:,active]*a['sigma'][active]
    matched = fit(a,signal)
    np.testing.assert_allclose(matched['c'],-np.log1p(.01)*np.eye(4),atol=1e-13,rtol=0)
    cross = fit(b,signal)['each']
    return dict(pct_ref=ref['pct'], pct_alt=alt['pct'], pct_W_only=fit(a,dv,alt['w'])['pct'],
                synthetic_soft=cross[0],synthetic_heart=cross[1],
                synthetic_lung=cross[2],synthetic_fat=cross[3],
                pct_sigma_only=sigma_only['pct'], pct_other_sigma_only=checks['pct'],
                pct_S_only=fit(ds,dv)['pct'], pct_alt_fixed_W=fit(b,dv,ref['w'])['pct'],
                angle_deg=np.degrees(np.arccos(np.clip(ref['unit']@alt['unit'],-1,1))),
                proj_ratio=alt['proj']/ref['proj'], norm_ratio=alt['hnorm']/ref['hnorm'],
                median_ratio=alt['med']/ref['med'])

def properties(f):
    r = 1/f['sigma']
    return dict(rho_soft=r[0],rho_heart=r[1],rho_bone=r[2],rho_lung=r[3],rho_fat=r[4])


def perturb(step, base, other, v, pairs, lo, hi, dv):
    src = mat(WORK/f'fields{step}.mat')
    assert src['step']==step and max(src['check']) < 1e-10
    labels = ['soft90','heart90','bone90','lung90','fat90','all90','fat40_only','other40_only']
    models = {'base':base}
    for i, label in enumerate(labels):
        r = 1/base['sigma']
        if i<5:
            r[i]*=.9
        elif i==5:
            r*=.9
        elif i==6:
            r[4]=40
        else:
            r[:4]=1/other['sigma'][:4]
        np.testing.assert_allclose(r, src['R'][:,i], rtol=1e-12)
        models[label] = dict(S=src['SS'][:,:,i],sigma=1/r,V_pred=src['VV'][:,i])
    models['refit40'] = other
    nxt = src['next']
    assert nxt == min(pairs[pairs[:,0]>base['frame'],0])
    for key, f, y in zip(['next_min','mean'],src['ref'],[v[:,nxt-1],v[:,lo-1:hi].mean(1)]):
        assert f['converged'] and f['exact']
        np.testing.assert_allclose(f['y'],y,atol=1e-14)
        np.testing.assert_array_equal(f['start'],base['start'])
        models[key] = f
    origin = fit(base,dv)
    for label, f in models.items():
        z = fit(f,dv)
        yield dict(step=step,variant=label,frame=nxt if label=='next_min' else
                   ('' if label=='mean' else base['frame']),**properties(f),
                   pct=z['pct'],shift_pp=z['pct']-origin['pct'],delta=z['delta'],
                   pct_fixed_W=fit(f,dv,origin['w'])['pct'],
                   base_vs_original_pct=100*norm(base['y']-f['V_pred'])/norm(base['y']),
                   base_vs_own_pct=f.get('residual_pct',''),residual_pct=z['err'],
                   h_norm=z['hnorm'],projection=z['proj'],cond=z['cond'])


def common_case(label, matrices, v, lo, hi, private):
    pairs = extrema(v, lo, hi)
    dv = differences(v,pairs,lo,hi)
    own = next(iter(matrices.values()))
    first = fit(own, dv)
    for a,b,pct in zip(*pairs.T, first['each']):
        private.append(dict(source=label,low=a,high=b,pct=pct))
    obs = v[:,lo-1:hi].mean(1)
    for key, f in matrices.items():
        yield dict(source=label,operator=key,lo=lo,hi=hi,n=len(pairs),
                   min_ms=50*min(pairs[:,1]-pairs[:,0]),max_ms=50*max(pairs[:,1]-pairs[:,0]),
                   **properties(f),base_own_pct=f['residual_pct'],
                   base_vs_window_pct=100*norm(obs-f['V_pred'])/norm(obs),
                   **controls(f,dv,first['w'],obs))


def analyze(raw, july_root):
    volt, metadata, private = {}, [], []
    for code in HASHES:
        path = (raw/f'ID_SC_{code}_001.eit' if code<'06' else RUN/'arc'/f'rec{code}.eit')
        v, gain = record(path,code)
        volt[code] = v
        g = trace(v)
        sec = g.reshape(-1,20).mean(1)
        metadata.append(dict(series='July' if code<'06' else 'Sept',record=code,
                             gain=gain,frames=v.shape[1],seconds=v.shape[1]/20,
                             min_1s_pct=min(sec),max_1s_pct=max(sec)))
        table('seconds'+code,[dict(second=i,relative_pct=r) for i,r in enumerate(sec)],WORK)
    july = {'02':(721,881),'04':(601,741)}
    models = {k:july_model(july_root,k,volt[k],*july[k]) for k in july}
    np.testing.assert_allclose(models['02']['sigma'][[2,4]],models['04']['sigma'][[2,4]])
    means = [x['y'] for x in models.values()]
    print('July reference difference (%)', 100*norm(means[1]-means[0])/norm(means[0]))
    common, comparisons, checks, spread, effects = [], [], [], [], []
    for code,(lo,hi) in july.items():
        alt = '04' if code=='02' else '02'
        v = volt[code]
        label = 'July'+code
        common.extend(common_case(label,{label:models[code],'July'+alt:models[alt]},v,lo,hi,private))
        dv = differences(v,extrema(v,lo,hi),lo,hi)
        comparisons.append(dict(source=label,mode='cross',**compare_matrices(models[code],models[alt],dv)))
    with track(E/'e05/sweep.csv').open(encoding='utf-8-sig') as file:
        orig = {(int(r['step']),r['mode'],int(r['fat_set'])):r for r in csv.DictReader(file)}
    assert len(orig)==112
    for step in range(8):
        code = '08' if step else '06'
        d = mat(RUN/'arc'/('solo08.mat' if step else 'frames06.mat'))
        v = volt[code]
        np.testing.assert_array_equal(d['vv'],v)
        ix = max(0,step-1)
        lo,hi,frame = [int(np.atleast_1d(d[k])[ix]) for k in ('st','sp','frames')]
        pairs = (d['pairs'][ix] if step else d['pairs']).astype(int)
        dv = differences(v,pairs,lo,hi)
        obs = v[:,lo-1:hi].mean(1)
        label = 'Sept'+code+'_'+str(step)
        for mode in ('box','free'):
            group = []
            for lv in FAT:
                data = mat(RUN/'e05'/mode/f's{step}_f{lv:02d}.mat')
                f,p = data['f'],data['pulse']
                assert f['frame']==frame and f['exact'] and f['converged']
                assert list(f['names'])==['background','blood','bones','lungs','fat']
                np.testing.assert_array_equal(f['pairs'],pairs)
                np.testing.assert_array_equal(f['y'],v[:,frame-1])
                np.testing.assert_allclose(1/f['sigma'][[2,4]], [50,lv])
                np.testing.assert_array_equal(p['free'],[1,1,0,1,1])
                if lv==5:
                    base = f
                r = controls(f,dv,1/abs(base['V_pred']),obs)
                res = fit(f,dv)
                src = orig[step,mode,lv]
                np.testing.assert_allclose(np.expm1(-res['c']),p['cycle_delta'],atol=1e-10,rtol=0)
                recovered = float(src['dheart'])/float(src['heart'])
                diff = max(abs(r['pct']/100-u) for u in
                           [recovered, float(src['heart_pct'])/100, p['delta'][1]*f['sigma'][1]])
                assert diff<1e-9
                np.testing.assert_allclose([r['residual_pct'],r['pct_zero'],r['delta']],
                    [float(src['pulse_pct']),100*float(src['dheart_zero'])/float(src['heart']),
                     float(src['dheart'])],atol=1e-9,rtol=0)
                row = dict(record=code,step=step,lo=lo,hi=hi,frame=frame,mode=mode,n=len(pairs),
                           bound=src['active'],outside=src['outside'],**properties(f),
                           formula_error=diff,**r)
                group.append(row)
                checks.append(row)
            spread.append(dict(record=code,step=step,mode=mode,n=len(pairs),**span(group)))
            comparisons.append(dict(source=label,mode=mode,**compare_matrices(base,f,dv)))
            if mode=='box' and step in [5,7]:
                effects.extend(perturb(step,base,f,v,pairs,lo,hi,dv))
                common.extend(common_case(label,{label+'_5':base,label+'_40':f},v,lo,hi,private))
    assert len(checks)==112 and sum(x['n'] for x in spread if x['mode']=='box')==68
    assert sum(x['positive'] for x in checks)==952
    for row in comparisons:
        np.testing.assert_allclose(row['median_ratio'],row['proj_ratio']/row['norm_ratio'],atol=1e-11)
    table('pairs_common',private,WORK)
    for key,rows in [('records',metadata),('sweep_audit',checks),('spread',spread),
                     ('operators',comparisons),('fields',effects),('paired',common)]:
        table(key,rows)
    (WORK/'inputs.local.json').write_text(json.dumps(FILES,ensure_ascii=False,indent=2),encoding='utf8')
    print('E05 max fraction error',max(r['formula_error'] for r in checks))
    print('E05 max scalar error',max(r['scalar_error'] for r in checks))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--july-raw',type=Path,help='July folder containing four .eit files')
    parser.add_argument('--july-model',type=Path,help='Read-only parent with two patient_* folders')
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    raw = args.july_raw
    if raw is None:
        sources = json.loads((WORK/'origin.local.json').read_text(encoding='utf-8-sig'))
        raw = Path(next(r['copy'] for r in sources if r['code']=='01')).parent
    analyze(raw,args.july_model or NB/'Отчёт_ГПХ_РНЦХ/pulmovista_check_20261028/local')
