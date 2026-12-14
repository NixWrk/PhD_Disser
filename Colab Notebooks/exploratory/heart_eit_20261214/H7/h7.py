"""H7. Paired, record-local checks on PulmoVista format 51. Run with Python -B."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, find_peaks, sosfiltfilt

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / '.notebook-runs'
WORK = RUNS / 'heart_eit_20261214' / 'H7'
OLD = RUNS / 'eit_september_20261214'
FS = 20
CASES = dict(A01=560, A02=1180, A04=640, A05=1560, A06=600, A08=1360,
             B01=300, B02=1420, B03=100, B04=1020)
BREATH = dict(B01=15, B02=33, B04=16)
CONTROL = {'A04', 'A05', 'A06', 'A08', 'B04'}
NORM = np.linalg.norm
MED = np.median


def mat(p):
    return loadmat(p, simplify_cells=True)


def write(folder, name, rows, check=False):
    if not rows:
        raise ValueError(name)
    path = folder / (name + '.csv')
    cols = list(rows[0])
    fmt = lambda x: format(x, '.10g') if isinstance(x, (float, np.floating)) else str(x)
    data = [{k: fmt(v) for k, v in row.items()} for row in rows]
    if check:
        with path.open(encoding='utf-8-sig', newline='') as f:
            saved = list(csv.DictReader(f))
        assert len(data) == len(saved), name
        for row, ref in zip(data, saved):
            assert row.keys() == ref.keys()
            for k, v in row.items():
                if v != ref[k]:
                    np.testing.assert_allclose(float(v), float(ref[k]), atol=1e-8, rtol=2e-8,
                                               err_msg=f'{name} {k}')
        return
    folder.mkdir(exist_ok=True, parents=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        out = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        out.writeheader()
        out.writerows(data)


def decode(k, data):
    # File layout and channel coefficients from EIDORS 3.12, eidors_readdata.m.
    n = CASES[k]
    version, start = np.frombuffer(data, '<u4', 2)
    assert version == 51 and len(data) - int(start) == n*5495+8
    h = data[:start].decode('latin1')
    date, belt = ('28.09.2026', 'M') if k[0] == 'A' else ('15.07.2026', 'L')
    def field(name):
        return re.search(re.escape(name) + r': *([^\r\n]*)', h).group(1).strip()
    assert field('Date') == date and field('Filename') == f'ID_SC_{k[1:]}_001.eit'
    assert re.search(r'ElBelt ([A-Z]+)', h).group(1) == belt
    assert (float(field('Frequency [kHz]')), int(field('Framerate [Hz]')),
            int(field('Amplitude [uA]')), int(field('ElMissFlag'))) == (79.505, FS, 7234, 0)
    def read(at, dt, count):
        return np.ndarray((n, count), dtype=dt, buffer=data, offset=int(start)+at,
                          strides=(5495, np.dtype(dt).itemsize))
    dt = np.diff(read(8, '<f8', 1)[:, 0])*86400
    assert np.max(abs(dt-1/FS)) < 1e-5 and np.all(np.diff(read(5491, '<u2', 1)[:, 0]) == 1)
    aux = read(5169, '<f4', 67)
    assert not field('MedibusDevice') and np.all(aux == aux[:1])
    assert not any(x.strip() for x in read(5437, 'S30', 1)[:, 0])
    a = read(16, '<f8', 600)
    v = .00098242*a[:, :208] - .00019607*a[:, 322:530]
    assert np.isfinite(v).all()
    return v, dict(code=k, frames=n, seconds=n/FS, belt=belt, gain=int(field('Gain')),
                   max_dt_error_us=max(abs(dt-1/FS))*1e6, varying_aux=0, events=0)


def records(a_dir=None, b_dir=None):
    if a_dir is None or b_dir is None:
        assert a_dir is b_dir is None
        rows = json.loads((WORK/'manifest.local.json').read_text(encoding='utf-8-sig'))
        assert len(rows) == len(CASES) and {r['code'] for r in rows} == set(CASES)
        sources = {r['code']: r for r in rows}
    else:
        sources = {k: dict(path=str((a_dir if k[0] == 'A' else b_dir)
                                   / f'ID_SC_{k[1:]}_001.eit')) for k in CASES}
    for k in CASES:
        item = sources[k]
        data = Path(item['path']).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if 'sha256' in item:
            assert digest == item['sha256'].lower()
        yield k, *decode(k, data), digest


def greit():
    # Recover only the fixed sum of rows of the existing linear reconstruction.
    # No response labels, subject-specific fit or transfer of a physiological parameter.
    arc = OLD/'arc'
    a, b = [mat(arc/name) for name in ('frames06.mat', 'solo08.mat')]
    def centered(f):
        v = f['vv'].T
        i, j = (int(np.atleast_1d(f[x])[0]) for x in ('st', 'sp'))
        return v-v[i-1:j].mean(axis=0)
    c, _, rank, s = np.linalg.lstsq(centered(a)[:390], a['z'][:390], rcond=None)
    assert rank == 208 and s[0]/s[-1] < 7000
    for f in (a, b):
        np.testing.assert_allclose(centered(f)@c, f['z'], atol=1e-7, rtol=0)
    op = mat(arc/'bench06.mat')['op']
    m = op['M'].toarray().reshape((208, 16, 16))
    drive = np.repeat(np.arange(16), 13)
    sense = (drive + np.tile(np.arange(2, 15), 16)) % 16
    assert np.all(np.any(m != 0, axis=2).sum(axis=1) == 1)
    assert np.array_equal(drive, np.argmax(np.any(m != 0, axis=2), axis=1))
    for j in range(208):
        np.testing.assert_array_equal(m[j, drive[j]] != 0, op['I'][:, sense[j]] != 0)
    detect = (drive+sense) % 2 == 0
    assert detect.sum() == 112 and c.sum() < 0
    return c, detect, dict(A06=a, A08=b)


def mov(x, n=20):
    # MATLAB movmean for even n, shortened at the two ends.
    i = np.arange(len(x))
    a, b = np.maximum(0, i-n//2), np.minimum(len(x), i+n//2)
    s = np.concatenate([np.zeros_like(x[:1]), np.cumsum(x, axis=0)])
    return (s[b]-s[a]) / (b-a).reshape((-1,)+(1,)*(x.ndim-1))


def filt(x, fc, kind='lowpass'):
    return sosfiltfilt(butter(4, fc, btype=kind, fs=FS, output='sos'), x, axis=0)


def separate(x, method, cutoff=.7):
    if method == 'MA':
        low = mov(x)
        return x-low, low
    assert method == 'BP'
    low = filt(x, cutoff)
    return filt(x-low, 4), low


def windows(k, v, f):
    # All internal intervals are zero-based, half-open.
    if f is not None:
        np.testing.assert_array_equal(v, f['vv'].T)
        return [('FRC' if k == 'A06' else f's{i+1}', int(a)-1, int(b))
                for i, (a, b) in enumerate(zip(np.atleast_1d(f['st']), np.atleast_1d(f['sp'])))]
    if k == 'B03':
        return []
    out = [('breath', 20, BREATH[k]*20-20)] if k in BREATH else []
    trend = mov(v.sum(1), 30)
    stable = np.abs(np.gradient(trend)*FS/trend) < .006
    runs = np.where(np.diff(np.r_[False, stable, False]))[0].reshape(-1, 2)
    holds = [(a+10, b-10) for a, b in runs if b-a > 60]
    if k in ('A01', 'A04'):
        holds = [max(holds, key=lambda p:p[1]-p[0])]
    for i, (a, b) in enumerate(holds):
        if k in ('A01', 'A04'):
            name = 'FRC'
        elif k[0] == 'B':
            levels = [MED(trend[x:y]) for x, y in holds]
            assert len(levels) == 2
            name = 'upper' if i == np.argmax(levels) else 'lower'
        else:
            name = f's{i+1}'
        out.append((name, a, b))
    return out


def events(x, a, b, prom=None):
    threshold = .5*np.std(x[a:b], ddof=1) if prom is None else prom
    return tuple(find_peaks(sign*x, distance=8, prominence=threshold)[0] for sign in (-1, 1))


def select(extrema, a, b):
    lo, hi = (t[(t >= a) & (t < b)] for t in extrema[:2])
    pairs = []
    for i in lo:
        after = hi[(hi > i) & (hi < i+FS)]
        if len(after):
            pairs.append((i, after[0]))
    if len(extrema) == 3:
        # Sensitivity analysis only. Keep the lowest preceding minimum per maximum.
        unique = {}
        for i, j in pairs:
            if j not in unique or extrema[2][i] < extrema[2][unique[j]]:
                unique[j] = i
        pairs = [(i, j) for j, i in unique.items()]
    return np.array(pairs, dtype=int).reshape(-1, 2)


def match(ref, alt):
    # One-to-one by the first time only. No sign or amplitude criterion.
    candidates = sorted((abs(x-u), i, j) for i, (x, _) in enumerate(ref)
                        for j, (u, _) in enumerate(alt) if abs(x-u) <= 4)
    left, right = [], []
    for _, i, j in candidates:
        if i not in left and j not in right:
            left.append(i)
            right.append(j)
    return np.array(left, int), np.array(right, int)


def diff(x, pairs):
    return x[pairs[:, 1]]-x[pairs[:, 0]]


def detectors(k, f, num, v, coef, even, a, b):
    z = f['z'] if f else (v-v.mean(0))@coef
    zs = {'G': z, 'V': -v.sum(1), 'D': -v[:, even].sum(1), 'T': -v[:, ~even].sum(1)}
    ext = {name+method: events(separate(s, method)[0], a, b)
           for name, s in zs.items() for method in ('MA', 'BP')}
    if k == 'A06':
        y = separate(z[a:b], 'MA')[0]
        ext['GMA'] = tuple(t+a for t in events(y, 0, len(y), .3*np.ptp(y)))
    if k == 'A08':
        y = separate(z, 'MA')[0]
        inside = np.concatenate([y[i-1:j] for i, j in zip(f['st'], f['sp'])])
        ext['GMA'] = events(y, a, b, .5*np.std(inside, ddof=1))
    if f:
        raw = f['pairs'] if k == 'A06' else f['pairs'][num]
        np.testing.assert_array_equal(select(ext['GMA'], a, b), raw-1)
    ext['DU'] = (*ext['DBP'], separate(zs['D'], 'BP')[0])
    return ext


def key(k, stage):
    return dict(code=k, stage=stage, control=int(k in CONTROL))


def compare(k, stage, a, b, ext, held, rows):
    pairs = {name: select(e, a, b) for name, e in ext.items()}
    y = -held.sum(1)
    p, slow = separate(y, 'BP')
    for name in ('GMA', 'GBP', 'VMA', 'VBP', 'DMA', 'DBP', 'DU'):
        selection = pairs[name]
        ref = pairs['GMA']
        i, j = match(ref, selection)
        u, t = match(selection, pairs['TBP'])
        if not len(selection):
            raise ValueError((k, stage, name))
        shifts = (selection[j]-ref[i])*50
        # A second descriptive comparison does not require the minima to match.
        nearest = np.min(abs(selection[:, 1, None]-np.unique(pairs['TBP'][:, 1])), axis=1)
        def stat(x, fn=MED):
            return fn(x) if len(x) else ''
        delay = (selection[u, 1]-pairs['TBP'][t, 1])*50
        raw, bp, trend = (diff(x, selection)*1000 for x in (y, p, slow))
        d = diff(held, selection)
        e = diff(held, ref[i])
        cos = np.sum(d[j]*e, axis=1)/(NORM(d[j], axis=1)*NORM(e, axis=1))
        rows.append(dict(**key(k, stage), start_s=a/FS, stop_s=b/FS, method=name,
            n=len(selection), unique_max=len(set(selection[:, 1])), matched=len(i),
            med_min_ms=stat(shifts[:, 0]), med_max_ms=stat(shifts[:, 1]),
            med_abs_min_ms=stat(abs(shifts[:, 0])), med_abs_max_ms=stat(abs(shifts[:, 1])),
            exact=int(np.sum((shifts == 0).all(1))), dt_ms=MED(selection[:, 1]-selection[:, 0])*50,
            held_positive=int(sum(raw > 0)), held_bp_positive=int(sum(bp > 0)),
            held_raw_mV=MED(raw), held_bp_mV=MED(bp), held_slow_abs_mV=MED(abs(trend)),
            slow_rel_pct=100*MED(abs(trend))/MED(abs(bp)),
            vec_cos=stat(cos), vec_gain=stat(NORM(d[j], axis=1)/NORM(e, axis=1)),
            held_matched=len(u), held_n=len(pairs['TBP']), nearest_peak_within_frame=sum(nearest<=1),
            held_peak_mae_ms=stat(abs(delay), np.mean), held_peak_signed_ms=stat(delay)))
    return pairs


def peak(x, lo, hi):
    # 0.005 Hz grid only interpolates a Hann periodogram.
    spec = abs(np.fft.rfft((x-x.mean())*np.hanning(len(x)), n=4000))
    i, j = round(lo*200), round(hi*200)
    return (i+np.argmax(spec[i:j+1]))/200


def harmonics(t, frequencies, x, taper=False):
    basis = [np.ones_like(t), t-t.mean()]
    for fr in frequencies:
        basis.extend([np.cos(2*np.pi*fr*t), np.sin(2*np.pi*fr*t)])
    weights = np.sqrt(np.hanning(len(t)))[:, None] if taper else 1.
    q = np.linalg.lstsq(weights*np.stack(basis, axis=1), weights*x, rcond=None)[0]
    return q[2::2]-1j*q[3::2]


def spectral(k, stage, a, b, d, y, rows):
    # d and y are disjoint, reciprocal-safe voltage sums. Nothing is fitted on other files.
    t = np.arange(b-a)/FS
    fp = peak(separate(d, 'BP')[0][a:b], .85, 1.65)
    freqs = [fp]
    if stage == 'breath':
        fr = peak(d[a:b], .12, .55)
        freqs += [fr, 2*fr]
    for method in ('MA', 'BP'):
        p, low = separate(y, method)
        data = np.c_[y, p, low][a:b]
        raw, pulse, slow = harmonics(t, freqs, data).T
        wr, wp, ws = harmonics(t, freqs, data, taper=True).T
        ratio = pulse[0]/raw[0]
        rows.append(dict(**key(k, stage), method=method, fp_Hz=fp, cycles=fp*len(t)/FS,
            pulse_mV=1000*abs(raw[0]), pulse_gain_pct=100*abs(ratio),
            same_sign=int(ratio.real > 0), delay_ms=-1000*np.angle(ratio)/(2*np.pi*fp),
            pulse_in_low_pct=100*abs(slow[0]/raw[0]),
            fr_Hz=fr if len(freqs)>1 else '',
            breath_mV=1000*abs(raw[1]) if len(freqs)>1 else '',
            breath_in_pulse_pct=100*abs(pulse[1]/raw[1]) if len(freqs)>1 else '',
            second_in_pulse_pct=100*abs(pulse[2]/raw[2]) if len(freqs)>1 else '',
            min_harmonic_gap_Hz=min(abs(fp-m*fr) for m in range(2, 7)) if len(freqs)>1 else '',
            hann_gain_pct=100*abs(wp[0]/wr[0]), hann_pulse_in_low_pct=100*abs(ws[0]/wr[0]),
            hann_breath_in_pulse_pct=100*abs(wp[1]/wr[1]) if len(freqs)>1 else '',
            hann_second_in_pulse_pct=100*abs(wp[2]/wr[2]) if len(freqs)>1 else ''))


def ensemble(k, stage, pp, y, rows):
    # End-point detrending removes a ramp, but not a curved respiratory component.
    peaks = np.unique(pp[:, 1])
    intervals = [(l, r) for l, r in zip(peaks, peaks[1:]) if 12 <= r-l <= 24]
    phase = np.linspace(0, 1, 41)
    if not intervals:
        return
    for method in ('MA', 'BP'):
        x = np.c_[y, *separate(y, method)]
        waves = []
        for l, r in intervals:
            local = x[l:r+1]
            bins = np.linspace(0, 1, len(local))
            line = x[l]+(x[r]-x[l])*bins[:, None]
            waves.append([np.interp(phase, bins, u) for u in (local-line).T])
        raw, pulse, low = np.mean(waves, axis=0)
        i, j = np.argmin(raw), np.argmin(pulse)
        rows.append(dict(**key(k, stage), method=method, candidates=len(peaks)-1, used=len(waves),
            raw_range_mV=1000*np.ptp(raw), gain_pct=100*np.ptp(pulse)/np.ptp(raw),
            low_pct=100*np.ptp(low)/np.ptp(raw), correlation=np.corrcoef(raw, pulse)[0,1],
            trough_shift_pct=100*(phase[j]-phase[i]),
            signed_at_raw_trough_mV=1000*pulse[i]))


def probes(k, v, d, y, wins, rows):
    # Transform a known addition to the held channels. Local transitions keep their own timing.
    t = np.arange(len(y))/FS
    core = (t >= 1) & (t < t[-1]-.95)
    stable = np.zeros(len(y), bool)
    for name, a, b in wins:
        if name != 'breath':
            stable[a:b] = True
    z = mov(v.sum(1), 30)
    changing = abs(np.gradient(z)*FS/z) >= .006
    # The 0.45-Hz low-pass surrogate is deliberately imperfect, particularly for sharp breaths.
    surrogate = filt(d, .45)
    surrogate = (surrogate-surrogate.mean())*np.std(filt(y, .45))/np.std(surrogate)
    sine = .001*np.cos(2*np.pi*1.2*t+.45)
    rms = lambda x: np.sqrt(np.mean(x**2))
    for method, fc in [('MA', .7), ('BP', .7), ('BP', .55), ('BP', .85)]:
        p, l = separate(y, method, fc)
        xp, xl = separate(y+surrogate, method, fc)
        pp, pl = separate(y+sine, method, fc)
        np.testing.assert_allclose(xp-p, separate(surrogate, method, fc)[0], atol=2e-12)
        for group, m in [('core', core), ('plateau', core & stable), ('change', core & changing)]:
            if not m.any():
                continue
            rows.append(dict(code=k, control=int(k in CONTROL), method=method,
                cutoff_Hz=fc if method=='BP' else '', region=group, seconds=m.sum()/FS,
                slow_rms_mV=1000*rms(surrogate[m]), observed_pulse_rms_mV=1000*rms(p[m]),
                slow_in_pulse_mV=1000*rms((xp-p)[m]),
                slow_in_pulse_pct=100*rms((xp-p)[m])/rms(surrogate[m]),
                slow_to_output_pct=100*rms((xp-p)[m])/rms(p[m]),
                pulse_in_low_pct=100*rms((pl-l)[m])/rms(sine[m]),
                pulse_gain_pct=100*rms((pp-p)[m])/rms(sine[m])))


def linear(stage, mode, v, original, even):
    step = 0 if stage == 'FRC' else int(stage[1:])
    job = mat(OLD/'e05'/mode/f's{step}_f20.mat')
    f, p = job['f'], job['pulse']
    assert f['converged'] and job['rho_fat'] == 20
    assert list(f['names']) == ['background', 'blood', 'bones', 'lungs', 'fat']
    np.testing.assert_array_equal(f['pairs'], original+1)
    np.testing.assert_array_equal(f['y'], v[int(f['frame'])-1])
    idx = np.array([0, 1, 3, 4])
    np.testing.assert_array_equal(np.flatnonzero(p['free']), idx)
    sigma = f['sigma'][idx]
    w = 1/abs(f['V_pred'])
    j = w[:, None]*f['S'][:, idx]*sigma
    inv = np.linalg.pinv(j)
    def project(x, pairs):
        d = w*diff(x, pairs)
        log = d@inv.T
        res = NORM(d-log@j.T, axis=1)/NORM(d, axis=1)
        return log, res
    q, res = project(v, original)
    np.testing.assert_allclose(np.expm1(-q), p['cycle_delta'].T, atol=1e-10)
    np.testing.assert_allclose(np.expm1(-MED(q, axis=0))/sigma, p['delta'][idx], atol=1e-10)
    np.testing.assert_allclose(100*MED(res), p['res'], atol=1e-8)
    def split(pp):
        x = w*diff(v, pp)
        def part(ix):
            coef = x[:, ix]@np.linalg.pinv(j[ix]).T
            return np.expm1(-coef[:, 1])/sigma[1]
        return part(even), part(~even)
    return project, sigma, bool(f['bound'][3]), split


def physical(k, stage, v, pairs, ext, a, b, rows, even, swaps):
    ref = pairs['GMA']
    bp, low = separate(v, 'BP')
    ma = separate(v, 'MA')[0]
    for mode in (('box', 'free') if stage == 's7' else ('box',)):
        proj, sigma, bound, split = linear(stage, mode, v, ref, even)
        i, j = match(ref, pairs['DBP'])
        g, alt = ref[i], pairs['DBP'][j]
        for first, last in [('G','G'),('D','G'),('G','D'),('D','D')]:
            pp = np.c_[(g if first=='G' else alt)[:, 0], (g if last=='G' else alt)[:, 1]]
            assert np.all((pp[:, 1]>pp[:, 0]) & (pp[:, 1]-pp[:, 0]<FS))
            u, t = split(pp)
            q = proj(v, pp)[0][:, 1]
            swaps.append(dict(code=k, stage=stage, mode=mode, start=first, end=last, n=len(pp),
                heart=np.expm1(-MED(q))/sigma[1], positive=sum(q<0), D_median=MED(u),
                D_positive=sum(u>0), T_median=MED(t), T_positive=sum(t>0),
                split_agree=sum(u*t>0)))
        def save(test, method, processing, pp, x=v, offset=0, right=0):
            if not len(pp):
                return
            log, r = proj(x, pp)
            d = np.expm1(-MED(log, axis=0))/sigma
            dh = np.expm1(-log[:, 1])/sigma[1]
            dl = np.expm1(-log[:, 2])/sigma[2]
            slow = proj(low, pp)[0]
            dr = proj(v, pp)[0]
            rows.append(dict(code=k, stage=stage, mode=mode, lung_bound=int(bound),
                test=test, method=method, signal=processing, shift1=offset, shift2=right,
                n=len(pp), heart=d[1], heart_p25=np.percentile(dh, 25), heart_p75=np.percentile(dh, 75),
                heart_positive=sum(dh>0), lung=d[2], lung_negative=sum(dl<0),
                weighted_res_pct=100*MED(r), med_duration_ms=50*MED(pp[:, 1]-pp[:, 0]),
                slow_log_heart_pct=100*MED(abs(slow[:, 1]))/MED(abs(dr[:, 1])),
                slow_log_lung_pct=100*MED(abs(slow[:, 2]))/MED(abs(dr[:, 2]))))
        for m in ('GMA','GBP','VMA','VBP','DBP','DU'):
            pp = pairs[m]
            save('selection', m, 'raw', pp)
            save('selection', m, 'BP', pp, bp)
        save('selection', 'GMA', 'MA', ref, ma)
        # Compare shifts on exactly the same eligible pairs for every shift.
        inner = eligible(ref, a, b)
        for shift in (-2, -1, 0, 1, 2):
            save('both', 'GMA', 'raw', inner+shift, v, shift, shift)
            save('second', 'GMA', 'raw', inner+[0, shift], v, 0, shift)
        for cut in (-20, -10, 0, 10, 20):
            for m in ('GMA', 'DBP', 'DU'):
                pp = select(ext[m], max(0, a+cut), min(len(v), b-cut))
                save('bounds', m, 'raw', pp, v, cut, -cut)
        if stage == 's7':
            assert np.array_equal(ref[0]+1, [1133,1144])
            for m in ('GMA', 'GBP', 'DBP'):
                pp = pairs[m]
                for label, subset in [('first', pp[:1]), ('rest', pp[1:])]:
                    save(label, m, 'raw', subset)
                    save(label, m, 'BP', subset, bp)
            for shift in (-2, -1, 0, 1, 2):
                save('first_second', 'GMA', 'raw', ref[:1]+[0, shift], v, 0, shift)


def eligible(pp, a, b):
    gap = pp[:, 1]-pp[:, 0]
    return pp[(pp[:, 0]>=a+2) & (pp[:, 1]<b-2) & (gap>2) & (gap<FS-2)]


def perturb(k, stage, a, b, ext, held, rows):
    y = -held.sum(1)
    p = separate(y, 'BP')[0]
    for m in ('GMA', 'DBP', 'DU'):
        ref = select(ext[m], a, b)
        inner = eligible(ref, a, b)
        for test in ('bounds', 'both', 'second'):
            for s in ((-20,-10,0,10,20) if test == 'bounds' else (-2,-1,0,1,2)):
                if test == 'bounds':
                    pp = select(ext[m], max(0,a+s), min(len(y),b-s))
                else:
                    pp = inner + [s if test == 'both' else 0, s]
                if not len(pp):
                    continue
                dy, dp = diff(y, pp), diff(p, pp)
                rows.append(dict(**key(k, stage), method=m, test=test, frames=s, n=len(pp),
                                 positive=sum(dy>0), raw_mV=1000*MED(dy), bp_mV=1000*MED(dp),
                                 nonordered=sum(pp[:, 1] <= pp[:, 0])))


def compute(a_dir=None, b_dir=None):
    c, even, originals = greit()
    tables = {k: [] for k in ('inventory','windows','pairs','spectral','probes','e05','sensitivity',
                               'ensemble','swaps')}
    trace = {}
    for k, v, row, digest in records(a_dir, b_dir):
        f = originals.get(k)
        tables['inventory'].append(row)
        d, y = (-v[:, group].sum(1) for group in (even, ~even))
        wins = windows(k, v, f)
        trace[k] = dict(sha256=digest, windows={})
        trend = mov(v.sum(1), 30)
        for i, (stage, a, b) in enumerate(wins):
            tables['windows'].append(dict(**key(k, stage), start_s=a/FS, stop_s=b/FS,
                duration_s=(b-a)/FS, sum_V=MED(trend[a:b]), span_pct=100*np.ptp(trend[a:b])/MED(trend[a:b])))
            ext = detectors(k, f, i, v, c, even, a, b)
            pairs = compare(k, stage, a, b, ext, v[:, ~even], tables['pairs'])
            trace[k]['windows'][stage] = {m: (pp+1).tolist() for m, pp in pairs.items()}
            spectral(k, stage, a, b, d, y, tables['spectral'])
            ensemble(k, stage, pairs['DBP'], y, tables['ensemble'])
            perturb(k, stage, a, b, ext, v[:, ~even], tables['sensitivity'])
            if f:
                physical(k, stage, v, pairs, ext, a, b, tables['e05'], even, tables['swaps'])
        probes(k, v, d, y, wins, tables['probes'])
    return tables, trace


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--a-dir', type=Path)
    parser.add_argument('--b-dir', type=Path)
    args = parser.parse_args()
    tables, trace = compute(args.a_dir, args.b_dir)
    for name, rows in tables.items():
        write(HERE, name, rows, args.check)
        print(name, len(rows))
    if not args.check:
        WORK.mkdir(parents=True, exist_ok=True)
        (WORK/'events.local.json').write_text(json.dumps(trace, indent=2), encoding='utf8')

