"""Run from the repository with python -B. Private matrices stay in .notebook-runs."""
from pathlib import Path
import sys, re, json, csv, hashlib
import numpy as np
from scipy.io import loadmat, savemat
from scipy.spatial.transform import Rotation
from numpy.linalg import norm

H = Path(__file__).resolve().parent
NB = H.parents[2]
W = NB/'.notebook-runs'/H.parent.name/'H5'
E = NB/'.notebook-runs/eit_september_20261214'
B = NB/'Отчёт_ГПХ_РНЦХ/pulmovista_check_20261028/local'
windows = dict(A01=(6,16), A04=(6,16), A06=(6,16), A02=(49,55),
               A05=(68,74), A08=(60,65), B02=(36,44), B04=(30,37))
def write(name,rows):
    with (H/name).open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read_mat(p):
    return loadmat(p,simplify_cells=True)

def signals():
    sys.path.insert(0,str(NB.parent/'MATLAB_TRKG4_real_subjects/tools'))
    from pulmovista_measurement_audit import pairs_from_operator
    ops=read_mat(B/'measurement_audit_v1/operators.mat')
    I,M=ops['nominal_I'],ops['nominal_M']
    for k in ('reader','default','lower'):
        assert np.array_equal(np.sign(I),np.sign(ops[k+'_I'])) and np.array_equal(M,ops[k+'_M'])
    p,sign=pairs_from_operator(I,M)
    assert np.all(sign==1)
    out={'partner':p,'I':I,'M':M}
    expected={}
    for s in 'AB':
        for row in json.loads((W/f'source{s}.json').read_text(encoding='utf-8-sig')):
            expected[s+Path(row['path']).stem.split('_')[-2]]=row['sha'].lower()
    rows=[]
    for label in sorted(expected):
        ix=label[1:]
        path=(E if label in ('A06','A08') else W)/('rec'+ix+'.eit') if label[0]=='A' else W/f'B{ix}.eit'
        assert sha(path)==expected[label]
        data=path.read_bytes()
        version,offset=map(int,np.frombuffer(data[:8],'<u4'))
        n,tail=divmod(len(data)-offset,5495)
        header=data[:offset].decode('latin1')
        field=lambda key:float(re.search(re.escape(key)+r':\s*(\S+)',header)[1])
        size=re.search(r'ElBelt (\w)',header)[1]
        assert size==dict(A='M',B='L')[label[0]]
        assert (version,tail,field('Frequency [kHz]'),field('Amplitude [uA]'),field('Framerate [Hz]'))==(51,8,79.505,7234,20)
        stamps=np.ndarray((n,),'<f8',data,offset+8,(5495,))
        assert np.max(abs((stamps-stamps[0])*86400-np.arange(n)/20))<1e-8
        events=np.ndarray((n,30),'u1',data,offset+5437,(5495,1))
        assert np.all(events==32)
        assert ('28.09.2026' if label[0]=='A' else '15.07.2026') in header
        counts=np.ndarray((n,),'<u2',data,offset+5491,(5495,))
        assert (np.diff(counts)==1).all()
        raw=np.ndarray((n,600),'<f8',data,offset+16,(5495,8)).T
        v=.00098242*raw[:208]-.00019607*raw[322:530]
        assert np.isfinite(v).all()
        if label[0]=='B' or label in ('A06','A08'):
            if label[0]=='B':
                [saved]=B.glob(f'*_july_{ix}_reader.mat')
            else:
                saved=E/f'frames{ix}.mat'
            old=read_mat(saved)['vv']
            assert np.array_equal(old,v)
        row=dict(record=label,belt=size,blocks=n,start_s='',end_s='',n='',floor_pct='',sum_change_pct='',drift_pct='')
        if label in windows:
            start,end=windows[label]
            a=v[:,start*20:end*20+1]
            y=a.mean(1)
            assert np.all(y>0)
            out[label]=a
            row.update(start_s=start,end_s=end,n=a.shape[1],floor_pct=50*norm(y-y[p])/norm(y),
                       sum_change_pct=100*(y.sum()/v[:,:100].sum(0).mean()-1),
                       drift_pct=100*norm(a[:,:40].mean(1)-a[:,-40:].mean(1))/norm(y))
        rows.append(row)
    savemat(W/'signals.mat',out)
    write('signals.csv',rows)

def offsets(ring,ref):
    """Project the 16 archived training centres onto each segment of the reference ring."""
    D=np.roll(ring,-1,axis=0)-ring
    lens=norm(D,axis=1)
    frac=np.clip(np.sum((ref[:,None,:]-ring)*D,axis=2)/lens**2,0,1)
    dist=norm(ref[:,None,:]-ring-frac[:,:,None]*D,axis=2)
    i=dist.argmin(1)
    assert np.max(dist.min(1))<1e-6
    s=np.r_[0,np.cumsum(lens)]
    return 1000*(s[i]+frac[np.arange(16),i]*lens[i]-(np.arange(16)+.5)*s[-1]/16)

def layout(subject):
    sys.path.insert(0,str(NB/'exploratory/scorpion_20261214/eit'))
    import belt
    s=subject[0]
    off=None
    if subject=='A2':
        path=W/'train01.csv'
        assert sha(path)=='077d92b30101413d7c4045b5d017d0edeb6337ecc1b2ae5153ed2bd6a8c9178b'
        ref=np.loadtxt(path,delimiter=',')
    if s=='B':
        cfg,nodes,faces,ref=belt.source()
        xy=cfg['belt_origin_xy_m']
        z=cfg['belt_height_m']
    else:
        torso=read_mat(E/'arc/clean.mat')['stl']['torso']
        nodes,faces=torso['vertices'],torso['faces'].astype(int)-1
        xy=(nodes[:,:2].max(0)+nodes[:,:2].min(0))/2
        z=-.186014677944713
    cases=[]
    def add(dz=0,r=0,t=0,c=.01,tag='trial'):
        key=[dz,r,t,c]
        if (key,tag) not in cases: cases.append((key,tag))
    for base in ([0] if s=='B' else [0,10,-10]):
        for d in [0,-10,10,-20,20]: add(base+d)
        for r in [-15,15]: add(base,r)
        for t in [-5,5]: add(base,0,t)
        for c in [.005,.02]: add(base,c=c)
    if s=='B':
        add(0,34)
        add(-20,17)
    else:
        for ph in [-10.156977652802,7.710215530608]: add(ph)
        for rec in ('06','08'): add(-10.156977652802,tag='old'+rec)
    pts=[]; up=[]; perimeter=[]; tags=[]; pars=[]
    for (dz,r,t,c),tag in cases:
        R=Rotation.from_euler('x',t,degrees=True).as_matrix()
        origin=np.array([*xy,z+dz/1000+1e-5])
        local=(nodes-origin)@R
        ring=belt.ordered(*belt.seam(*belt.section(local,faces,0.),[1e-7 if s=="A" else 0,0]))
        if subject=='A2' and not pts:
            off=offsets(ring,ref-origin)
            print('Training arc offsets, mm',off)
        el,L=belt.arc_points(ring,r+(2 if subject=='A' else 0),off)
        el=el@R.T+origin
        if tag.startswith('old'):
            el=np.loadtxt(E/'arc'/f'belt{tag[-2:]}.csv',delimiter=',')
            assert np.max(abs(el[:,2]-origin[2]))<1e-9
        if not pts and subject in ('B','A2'): assert np.max(norm(el-ref,axis=1))<1e-6
        pts.append(el);up.append(R[:,2]);perimeter.append(L);tags.append(tag);pars.append([dz,r,t,c])
    savemat(W/f'plan{subject}.mat',dict(el=np.stack(pts,axis=2),up=up,L=perimeter,tag=np.array(tags,dtype=object),par=pars))
    print(subject,len(pts),'layouts')
if __name__=='__main__':
    W.mkdir(exist_ok=True,parents=True)
    for name in sys.argv[1:] or ('signals','B','A','A2'):
        if name=='signals': signals()
        else: layout(name)



