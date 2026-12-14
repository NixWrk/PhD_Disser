"""Pin E03 before E04. No paths or study identifiers in the published manifest."""
from pathlib import Path
import hashlib, json, subprocess, csv
from scipy.io import loadmat
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RUN = BASE.parents[1] / ".notebook-runs" / BASE.name
REV = 'e98b44cfce1e04d7d60b953a46ee9a1f60115b09'


def pin():
    files = sorted([*BASE.glob('*.csv'), *BASE.glob('*.m'), *BASE.glob('*.py'),
                    *BASE.glob('reference/*.csv'), BASE/'README.md', BASE/'RUN.md'])
    records = ['file,sha256_lf,bytes_lf']
    for path in files:
        rel = path.relative_to(BASE).as_posix()
        data = path.read_bytes().replace(b'\r\n', b'\n')
        ref = subprocess.check_output(['git', 'show', REV+':'+path.relative_to(BASE.parents[2]).as_posix()],
                                      cwd=BASE)
        if data != ref.replace(b'\r\n', b'\n'):
            raise ValueError(f'E03 changed: {rel}')
        records.append(f'{rel},{hashlib.sha256(data).hexdigest()},{len(data)}')
    return '\n'.join(records)+'\n'


def verify_inputs(arc):
    with (BASE/'standalone.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    evidence = {}
    files = ['frames06', 'solo08', 'bench06','bench08', 'model06','model08',
             'state_frc', *[f'state_step{p}' for p in range(1,8)]]
    for name in files:
        with (arc/(name+'.mat')).open('rb') as f:
            evidence[name] = hashlib.file_digest(f, 'sha256').hexdigest()
    for rec, name in [('06','frames06'),('08','solo08')]:
        d = loadmat(arc/(name+'.mat'), simplify_cells=True)
        for i, frame in enumerate(np.atleast_1d(d['frames'])):
            s = 0 if rec=='06' else i+1
            r = [x for x in rows if int(x['step'])==s]
            a = loadmat(arc/('state_'+('frc' if not s else 'step'+str(s))+'.mat'), simplify_cells=True)
            pairs = d['pairs'] if not s else d['pairs'][i]
            assert len(r)==5 and int(r[0]['frame'])==frame and len(pairs)==int(r[0]['beats'])
            assert np.array_equal(a['y'], d['vv'][:,frame-1])
            assert [x['compartment'] for x in r]==list(a['f']['names'])
            np.testing.assert_allclose(1/a['f']['sigma'], [float(x['rho_ohm_m']) for x in r],rtol=1e-12)
            evidence[f'pairs{s}'] = hashlib.sha256(np.asarray(pairs,dtype='<i8').tobytes()).hexdigest()
    return evidence


if __name__ == '__main__':
    text=pin()
    public=HERE/'baseline.csv'
    if not public.exists():
        public.write_bytes(text.encode())
    if public.read_text(encoding="utf-8")!=text:
        raise ValueError('Frozen baseline differs')
    private=RUN/'e04'/'frozen.local.json'
    private.parent.mkdir(parents=True,exist_ok=True)
    obj=verify_inputs(RUN/'arc')
    if not private.exists():
        with private.open('x') as out:
            json.dump(obj,out,indent=2)
    if json.loads(private.read_bytes())!=obj:
        raise ValueError('Private baseline differs')
    print(REV,len(text.splitlines())-1,len(obj),'verified')
