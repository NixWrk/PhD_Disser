"""Aggregate a completed September reproduction. Never pass references to MATLAB."""
import argparse
import csv
import struct
from pathlib import Path

import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / ".notebook-runs" / HERE.name


def reference(name, key):
    with (HERE / 'reference' / f'{name}.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['model'] == 'base']
    out = {key(r): r for r in rows}
    assert len(out) == len(rows)
    return out


def write(folder, name, rows):
    with (folder / f'{name}.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read_record(work, rec, standalone=False):
    raw = (work / f'rec{rec}.eit').read_bytes()
    version, start = struct.unpack_from('<II', raw)
    count, end = divmod(len(raw) - start, 5495)
    assert version == 51 and count == {'06': 600, '08': 1360}[rec] and end == 8 and raw[-8:] == bytes(8)
    x = np.ndarray((count, 600), '<f8', raw, start+16, (5495, 8)).T
    v = .00098242*x[:208] - .00019607*x[322:530]
    prefix = 'solo' if standalone and rec == '08' else 'frames'
    a = loadmat(work / f'{prefix}{rec}.mat')
    np.testing.assert_array_equal(v, a['vv'])
    return v, list(zip(a['st'].flat, a['sp'].flat, a['frames'].flat, a['pairs'].flat, strict=True))


def pulse(v, pairs, f, lo, hi):
    # Independent NumPy implementation, also checking weighted residual and polarity.
    pairs = pairs.astype(int)
    assert (pairs[:, 0] >= lo).all() and (pairs[:, 1] <= hi).all()
    assert ((pairs[:, 1] > pairs[:, 0]) & (pairs[:, 1]-pairs[:, 0] < 20)).all()
    free = ~f['fixed'].astype(bool)
    sigma, y = f['sigma'], f['V_pred']
    w = 1 / np.maximum(abs(y), np.finfo(float).eps)
    j = w[:, None] * f['S'][:, free] * sigma[free]
    dv = v[:, pairs[:, 1]-1] - v[:, pairs[:, 0]-1]
    d = w[:, None] * dv
    x = np.linalg.lstsq(j, d, rcond=None)[0]
    change = np.expm1(-np.median(x, axis=1))/sigma[free]
    res = np.median(np.linalg.norm(d-j@x, axis=0)/np.linalg.norm(d, axis=0))*100
    return change, res, free, j, w


def relative(t):
    return float(t['residual_pct'])


def assemble(work, output, standalone=False):
    ref = reference("reference", lambda r: (int(r['step']), r['compartment']))
    quality = reference("quality", lambda r: int(r['step']))
    other = reference("other_levels", lambda r: (int(r['step']), r['compartment']))
    groups = reference("lung_groups", lambda r: (int(r['step']), r['group']))
    rows, qc, lungs, layouts, contacts, stages = [], [], [], [], [], []
    def mat(name):
        return loadmat(work / (name+'.mat'), simplify_cells=True)

    for rec in ['06', '08']:
        voltage, intervals = read_record(work, rec, standalone)
        fm = mat('model'+rec)['fmdl']
        xyz, tri = fm['nodes'], fm['boundary'].astype(int)-1
        e1, e2 = (xyz[tri[:, j]]-xyz[tri[:, 0]] for j in (1, 2))
        area = 5e5*np.linalg.norm(np.cross(e1, e2), axis=1)
        for k, el in enumerate(fm['electrode'], 1):
            pad = np.isin(tri+1, el['nodes']).all(axis=1)
            contacts.append(dict(layout=rec, contact=k, nodes=len(el['nodes']),
                                 area_mm2=area[pad].sum(), ratio_to_nominal=area[pad].sum()/1200))
        for local, (lo, hi, frame, pairs) in enumerate(intervals):
            step = 0 if rec == '06' else local+1
            label = 'frc' if not step else f'step{step}'
            origin = quality[step]
            exp = mat('state_'+label)
            f = exp['f']
            verified = mat(('standalone_' if standalone and step else 'verified_')+label)
            u = verified['pulse']
            assert int(origin['frame']) == frame and len(pairs) == u['n'] == int(origin['beats'])
            np.testing.assert_array_equal(voltage[:, frame-1], exp['y'])
            change, residual, free, j, w = pulse(voltage, pairs, f, lo, hi)
            np.testing.assert_allclose(change, u['delta'][free], atol=1e-8, rtol=0)
            np.testing.assert_allclose(residual, u['res'], atol=1e-7, rtol=0)
            core = dict(record=rec, step=step, frame=int(frame))
            metrics = dict(beats=u['n'], ref_beats=origin['beats'], converged=int(f['converged']),
                           ref_converged=origin['conv_free'], gn_residual_pct=relative(f),
                           ref_gn_residual_pct=origin['gn_residual_pct'], pulse_res_pct=u['res'],
                           ref_pulse_res_pct=origin['pulse_res_pct'])
            qc.append(dict(**core, first=int(lo), last=int(hi), **metrics, plain_pct=u['plain'],
                           ref_plain_pct=origin['pulse_res_plain_pct'], noise_pct=u['noise'],
                           ref_noise_pct=origin['noise_pct'], cond_log_j=u['cond'],
                           rel_v=verified['rv'], rel_j=verified['rs'], max_delta_diff=verified['rd']))
            lung = np.array([s.startswith('lungs_') for s in f['names']])
            vol = f['compartment_volume_m3']*1e6
            rho = u['rho']
            delta = u['delta']
            baseline = 1 / np.average(1/rho[lung], weights=vol[lung])
            after = 1 / np.average(1/(rho[lung]+delta[lung]), weights=vol[lung])
            ref_l = groups[step, 'lungs all']
            lungs.append(dict(**core, rho_ohm_m=baseline, ref_rho_ohm_m=ref_l['rho_ohm_m'],
                              delta_rho_ohm_m=after-baseline, ref_delta_rho_ohm_m=ref_l['delta_rho_ohm_m']))
            if step:
                alt = mat(f'state_alt{step}')['f']
                ua = mat(f'pulse_alt{step}')['pulse']
                fixed = mat(f'state_fixed{step}')['f']
            else:
                x = np.linalg.lstsq(j, w[:, None]*(voltage[:, lo-1:hi]-f['V_pred'][:, None]), rcond=None)[0]
                hold = rho.copy()
                hold[free] *= np.median(np.exp(-x), axis=1)
            for k, name in enumerate(f['names']):
                src = ref[step, name]
                assert free[k] == bool(int(src['free']))
                off = int(sum(free[:k]))
                row = dict(**core, compartment=name, free=int(free[k]), volume_ml=vol[k],
                           ref_volume_ml=src['volume_ml'], rho_ohm_m=rho[k], ref_rho_ohm_m=src['rho_ohm_m'],
                           rho_diff_ohm_m=rho[k]-float(src['rho_ohm_m']))
                for field, a in [('delta_rho_ohm_m', delta), ('swing_rho_pct', u['pct'])]:
                    row[field] = a[k] if free[k] else ''
                    row['ref_'+field] = src[field] if free[k] else ''
                    row['diff_'+field] = a[k]-float(src[field]) if free[k] else ''
                rows.append(dict(**row, **metrics, positive_pairs=int(u['pos'][off]) if free[k] else '',
                                 p25_cycle_ohm_m=u['p25'][off] if free[k] else '',
                                 p75_cycle_ohm_m=u['p75'][off] if free[k] else ''))
                if not free[k]:
                    continue
                prev = other.get((step, name), {})
                layouts.append(dict(**core, compartment=name, reported_layout_rho=rho[k],
                                    reported_layout_delta=delta[k], hold_median_rho=hold[k] if not step else '',
                                    ref_hold_median_rho=prev.get('hold_median_rho_ohm_m', ''),
                                    layout06_rho=ua['rho'][k] if step else '', layout06_delta=ua['delta'][k] if step else '',
                                    ref_layout06_rho=prev.get('frc_layout_rho_ohm_m',''),
                                    fixed_ventral_rho=1/fixed['sigma'][k] if step else '',
                                    ref_fixed_ventral_rho=prev.get('step5_lvfix_rho_ohm_m',''),
                                    layout06_fit_res_pct=relative(alt) if step else '',
                                    layout06_pulse_res_pct=ua['res'] if step else '',
                                    layout06_conv=int(alt['converged']) if step else '',
                                    fixed_conv=int(fixed['converged']) if step else ''))
    for tag in sorted(work.glob('state_*.mat')):
        f = loadmat(tag, simplify_cells=True)['f']
        stages.append(dict(stage=tag.stem[6:], converged=int(f['converged']),
                           residual_pct=relative(f), accepted_steps=len(np.atleast_1d(f['history']['residual_pct']))-1,
                           **dict(zip(f['names'],1/f['sigma'],strict=True))))
    assert len(rows)==40 and len(qc)==8 and sum(x['beats'] for x in qc)==68
    output.mkdir(parents=True, exist_ok=True)
    items_by_name = ([('standalone', rows), ('standalone_quality', qc), ('standalone_lungs', lungs)]
                     if standalone else [('comparison',rows), ('quality',qc), ('lungs',lungs),
                        ('layouts',layouts), ('contact_qc',contacts), ('stages', stages)])
    for name, items in items_by_name:
        write(output, name, items)
    for key in ['rho_diff_ohm_m','diff_delta_rho_ohm_m','diff_swing_rho_pct']:
        print(key, max(abs(row[key]) for row in rows if row['free']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,default=WORK)
    parser.add_argument('--out',type=Path,default=HERE)
    args = parser.parse_args()
    assemble(args.work,args.out)
    if (args.work / 'solo08.mat').exists():
        assemble(args.work,args.out,standalone=True)
