"""ЭС1.6. Scalar-transfer error split. Inputs are rounded tables from 1104fd5."""
import argparse
import csv
import hashlib
import io
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
IDS = tuple(f'{n:03}' for n in range(12, 18))
SOURCES = {
    'prediction_diagnostic.csv': '795dba9677fe3516eaebd5968a26cc63e22534f36fc9058af67a4148feb81127',
    '../archive.csv': 'ca43d0b73238ae61dd6cec629a113fa3522fa9cfdbd9e82cf05c352547075f7b',
    '../holdout/windows.csv': 'e63ecfa360fb861c23405f060ab8a7ce1ea50cfb13eb3bb9c16d7a1a1a4f7c3a',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(name, window=None):
    text = (HERE / name).read_text(encoding='utf-8-sig')
    require(hashlib.sha256(text.encode()).hexdigest() == SOURCES[name], name)
    rows = [r for r in csv.DictReader(io.StringIO(text)) if r['record'] in IDS
            and (not window or r['window'] == window)]
    require(tuple(r['record'] for r in rows) == IDS, 'unique six records')
    return {r['record']: r for r in rows}


def rms(vals):
    return math.sqrt(statistics.fmean(v * v for v in vals))


def decompose():
    base = table('../archive.csv')
    windows = table('../holdout/windows.csv', 'main')
    for key, row in table('prediction_diagnostic.csv').items():
        r = {k: float(v) for k, v in row.items() if k != 'record'}
        z = base[key]
        def contrast(ch):
            return float(z[f'inhale_BEI{ch}_ohm']) - float(z[f'exhale_BEI{ch}_ohm'])
        dx, dy = contrast(1), contrast(2)
        require(abs(dx) > 1e-6, 'division by zero')
        ga = r['arm_observed'] / r['arm_model']
        gc = r['chest_observed'] / r['chest_model']
        ks, kl = r['in_sample_k'], r['lung_k']
        minimum = r['in_sample_min_rmse']
        def scale_part(k):
            return abs(k - ks) * r['arm_rms']
        def error(k):
            return math.hypot(minimum, scale_part(k))
        for k, col in [(kl, 'lung_rmse'), (0., 'observed_rms')]:
            require(math.isclose(error(k), r[col], rel_tol=2e-10), key + col)
        require(minimum <= r['constant_rmse'], 'scalar minimum')
        g = kl * gc / ga
        yield dict(record=key, n=int(windows[key]['used']), k_fit_same_trial=ks, k_lung=kl,
                   zero_mohm=r['observed_rms'], constant_mohm=r['constant_rmse'],
                   lung_mohm=r['lung_rmse'], min_mohm=minimum,
                   orthogonal_pct_of_lung_mse=100*(minimum/r['lung_rmse'])**2,
                   gain_component_mohm=scale_part(kl),
                   arm_dc_gain=ga, chest_dc_gain=gc, k_lung_dc=g, dc_test_mohm=error(g),
                   breath_arm_ohm=dx, breath_chest_ohm=dy,
                   k_breath=dy/dx, breath_test_mohm=error(dy/dx))


def summary(rows):
    for skip in ['none', *IDS]:
        retained = [r for r in rows if r['record'] != skip]
        out = dict(omitted=skip, records=len(retained), cycles=sum(r['n'] for r in retained))
        for metric in ('zero', 'constant', 'lung', 'min', 'gain_component', 'dc_test', 'breath_test'):
            col = metric + '_mohm'
            out[col] = rms(r[col] for r in retained)
        out['orthogonal_pct_of_lung_mse'] = 100*(out['min_mohm']/out['lung_mohm'])**2
        out['lung_beats_constant'] = sum(r['lung_mohm'] < r['constant_mohm'] for r in retained)
        yield out


def verify_curves(rows):
    # Independent least squares on the frozen 200-point templates, with no intercept.
    import numpy as np
    from transfer import folder, frozen, SOURCE, load_arrays
    from report import read, sha
    _, arms = frozen(folder(SOURCE))
    root = folder('forecast_v1') / 'score'
    file = root / 'observations.npz'
    require(sha(file) == read(root/'receipt.json')['files'][file.name], 'observations')
    chest = load_arrays(file)
    for r in rows:
        key = r['record']
        x = np.median(arms[key+'_main'][:, :, 0], axis=0)
        y = np.median(chest[key+'_main'], axis=0)
        require(x.shape == y.shape == (200,) and len(chest[key+'_main']) == r['n'], key)
        k = np.linalg.lstsq(x[:, None], y, rcond=None)[0][0]
        np.testing.assert_allclose(k, r['k_fit_same_trial'], atol=1e-10, rtol=0.)
        for field, gain in [('min', k), ('lung', r['k_lung']), ('dc_test', r['k_lung_dc']),
                            ('breath_test', r['k_breath'])]:
            np.testing.assert_allclose(np.sqrt(np.mean((gain*x-y)**2)), r[field+'_mohm'],
                                       atol=1e-8, rtol=0.)
    print('Independent waveform checks passed for all six trials.')


def save(name, data, create):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=data[0].keys(), lineterminator='\n')
    writer.writeheader()
    for r in data:
        writer.writerow({k: format(v, '.10g') if isinstance(v, float) else v for k, v in r.items()})
    path = HERE / name
    if create and not path.exists():
        with path.open('x', encoding='utf-8', newline='') as f:
            f.write(out.getvalue())
    require(path.read_text(encoding='utf-8') == out.getvalue(), name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--curves', action='store_true')
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    rows = list(decompose())
    totals = list(summary(rows))
    if args.curves:
        verify_curves(rows)
    save('scalar_limit.csv', rows, args.write)
    save('scalar_summary.csv', totals, args.write)
    print(totals[0])
