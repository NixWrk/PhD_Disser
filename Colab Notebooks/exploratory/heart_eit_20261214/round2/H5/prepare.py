"""Verify H2 and extract means of the full recordings. No selection by pulse."""
from pathlib import Path
import csv, hashlib
import numpy as np
from scipy.io import savemat,loadmat

HERE=Path(__file__).resolve().parent
NB=HERE.parents[3]
H2=HERE.parent/'H2'
WORK=NB/'.notebook-runs/heart_eit_20261214/round2/H5'
OLD=WORK.parents[1]/'H5'
RAW=WORK.parent/'H2'
OUT=WORK/'private'
PIN='9b37132c48179e6dc42cf80e8e23679f37baed86c61eab5f0f77e0ab050f9e71'
def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def rows(path):
    with open(path,encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def write(path,data):
    with open(path,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def check(path):
    for line in (path/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        sha,name=line.split('  ')
        assert digest(path/name)==sha,name
def source(r):
    return ('A01' if r['condition']=='FRC' else 'A02' if r['series']=='EIT_SEP1_M' else 'B02')
def key(r):
    return source(r)+'_'+r['condition']
def getdata():
    assert digest(H2/'SHA256SUMS.txt')==PIN
    check(H2)
    check(RAW)
    win=rows(H2/'windows.csv')
    old=[r for r in rows(H2/'crosswalk.csv') if r['branch']=='H5']
    assert len(old)==8 and all(r['relation']!='equal' for r in old)
    pairs=[p for p in rows(RAW/'pairs.csv') if p['detector']=='GMA' and p['keep']=='1']
    dat={}
    for r in rows(RAW/'records.csv'):
        k=r['source_key']
        if k not in {a['source_key'] for a in win}: continue
        buf=Path(r['raw']).read_bytes()
        assert hashlib.sha256(buf).hexdigest()==r['sha256']
        offset=int(np.frombuffer(buf,dtype='<u4',count=2)[1])
        n,tail=divmod(len(buf)-offset,5495)
        assert tail==8 and buf[-8:]==bytes(8)
        raw=np.ndarray((n,600),'<f8',buf,offset+16,(5495,8)).T
        v=.00098242*raw[:208]-.00019607*raw[322:530]
        assert hashlib.sha256(v.astype('<f8').tobytes()).hexdigest()==r['matrix_sha256'],k
        dat[k]=v
    prior=loadmat(OLD/'signals.mat')
    for r in old:
        k=r['source_key']
        assert np.array_equal(prior[k],dat[k][:,int(r['first_frame'])-1:int(r['last_frame'])])
    z=rows(H2/'crosswalk.csv')
    for r in win:
        i,j=int(r['first_frame']),int(r['last_frame'])
        assert 1<=i<=j<=int(r['record_frames'])==dat[r['source_key']].shape[1]
        assert (i-1)/20==float(r['start_s']) and j/20==float(r['end_s'])
        assert (float(r['fs_Hz']),float(r['freq_kHz']))==(20,79.505)
        assert any(p['window_id']==r['window_id'] and p['source_key']==r['source_key'] for p in z)
        pp=[p for p in pairs if p['window_id']==r['window_id']]
        assert len(pp)==int(r['n_pair']) and sum(int(p['ma_window']) for p in pp)==int(r['n_ma_window'])
        assert all(i<=int(p[a])<=j for p in pp for a in ('minimum','maximum'))
    main=[r for r in win if r['status']=='primary']
    assert [len(main)]+[sum(int(r[field]) for r in main) for field in ('n_parent','n_pair','n_ma_window')]==[5,61,42,37]
    assert len(win)==31 and len(dat)==9
    return win,dat,old
def sample(r,dat):
    return dat[r['source_key']][:,int(r['first_frame'])-1:int(r['last_frame'])]
if __name__=='__main__':
    win,dat,old=getdata()
    OUT.mkdir(exist_ok=True,parents=True)
    write(OUT/'previous.csv',old)
    observations={key(r):sample(r,dat).mean(1) for r in win if r['source_key']==source(r)}
    assert len(observations)==11
    savemat(WORK/'targets.mat',observations,oned_as='column')
    print('H2 verified',len(win),len(dat),len(old),list(observations))
