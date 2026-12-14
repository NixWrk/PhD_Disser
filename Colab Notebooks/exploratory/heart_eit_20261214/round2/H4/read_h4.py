"""HEIT-R2-H4 read-only interface. Public aggregate rows and optional private joins.
String keys preserve leading zeros. Does not execute upstream code or unpickle inputs.
"""
from pathlib import Path
import csv, io, gzip, hashlib, math
from collections import Counter

HERE=Path(__file__).resolve().parent
PRIVATE=HERE/'private' if (HERE/'private').is_dir() else HERE.parents[3]/'.notebook-runs/heart_eit_20261214/round2/H4'
DIGEST={
    'factorial.csv':'df84c59ea6ce4574debfef82f172f212debc52f9413a68c03d4add6c126602f8',
    'groups.csv':'02880356b629e9c0619e821b7562a2fa89513f7c2f4a4ea7d998faa898551cda',
    'paired.csv.gz':'04eb063b06b96dd7f64f58496d3aba17043980cab7ed879f2bfed9c42153ffcc',
    'operators.csv':'0f877ecd1c7a4d1e62291431d517bee988f4123fc5b479207f34c060b08399b5',
    'inputs.csv':'1afa680f044eb0c2a7f777b5d47e27da828602553c685bd8da6d740d939ee4c1'}
def _read(folder,name):
    data=(Path(folder)/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=DIGEST[name]:
        raise ValueError(f'H4 hash mismatch: {name}')
    stream=io.BytesIO(data)
    if name.endswith('.gz'):
        stream=gzip.GzipFile(fileobj=stream)
    with io.TextIOWrapper(stream,encoding='utf-8',newline='') as fp:
        yield from csv.DictReader(fp)

def cases(**criteria):
    data=list(_read(HERE,'factorial.csv'))
    if set(criteria)-data[0].keys():
        raise KeyError('unknown column')
    result={r['case_id']:r for r in data if all(r[k]==v for k,v in criteria.items())}
    if not result:
        raise KeyError(criteria)
    return result

def main_cases(scope='H2',signal='band',weight='pred'):
    result=cases(status='primary',kind='real',scope=scope,detector='BP3',subset='all',
                 split_type='drive',variant='primary',signal=signal,weight=weight)
    if len(result)!=5:
        raise ValueError('expected 5 upper plateaus')
    return result

def _selected(selected):
    if isinstance(selected,str):
        selected=[selected]
    all_cases=cases()
    if not selected or set(selected)-all_cases.keys():
        raise KeyError('missing case key')
    return {k:all_cases[k] for k in selected}

def groups(selected):
    approved=_selected(selected)
    for row in _read(HERE,'groups.csv'):
        if row['case_id'] in approved:
            yield row

def pairs(selected,private=PRIVATE):
    """Finite iterator. Fields S/H/L/F plus model suffix are natural-log increments.
    rho_X, X11_pct, X11_ohm_m are additional numeric fields, all file fields are strings.
    """
    approved=_selected(selected)
    catalog={(r['window_id'],r['variant']):r for r in _read(private,'operators.csv')}
    counts=Counter()
    for r in _read(private,'paired.csv.gz'):
        cid=r['case_id']
        if cid not in approved:
            continue
        a=approved[cid]
        b=catalog[a['inv_window'],a['variant']]
        if b['operator_id']!=a['operator_id']:
            raise ValueError('operator key')
        counts[cid]+=1
        for t in 'SHLF':
            rho=float(b[t])
            x=math.expm1(float(r[t+'11']))
            r['rho_'+t]=rho
            r[t+'11_pct']=100*x
            r[t+'11_ohm_m']=rho*x
        yield r
    if counts!={k:int(r['n']) for k,r in approved.items()}:
        raise ValueError('pair count')

