"""H2. Два сеанса ЭИТ, границы в отсчётах от начала каждого файла."""
from pathlib import Path
from argparse import ArgumentParser
import csv
import hashlib
import json
import re
import struct
import numpy as np
from numpy.linalg import norm
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / '.notebook-runs'
WORK = RUNS / 'heart_eit_20261214' / 'H2'
EIT = RUNS / 'eit_september_20261214'
FS = 20
DATES = {'A': '28.09.2026', 'B': '15.07.2026'}
N = {'A': {'01': 560, '02': 1180, '04': 640, '05': 1560, '06': 600, '08': 1360},
     'B': {'01': 300, '02': 1420, '03': 100, '04': 1020}}
BELT = {'01': 0, '02': 0, '04': 1, '05': 1, '06': -1, '08': -1}
PAIRS = [('A01','A02'), ('A04','A05'), ('A06','A08'), ('B02','B04')]


def read(path, tag):
    session, rec = tag[0], tag[1:]
    count = N[session][rec]  # Только перечисленные файлы
    raw = path.read_bytes()
    version, start = struct.unpack_from('<II', raw)
    if version != 51 or len(raw) != start + 5495*count + 8 or raw[-8:] != bytes(8):
        raise ValueError(f'{tag}: неполные кадры или другой формат')
    h = raw[:start].decode('latin1')
    def item(name):
        return re.search(r'(?m)^'+re.escape(name)+r' *: *(.*)\r', h)[1].strip()
    if [item(x) for x in ('Date','Filename','Frequency [kHz]','Amplitude [uA]',
                          'Framerate [Hz]','ElMissFlag')] != [
            DATES[session], f'ID_SC_{rec}_001.eit','79.505','7234','20','0']:
        raise ValueError(f'{tag}: заголовок')
    gains = np.fromstring(item('Gains').rstrip(','), sep=',', dtype=int)
    assert len(gains) == 322
    # Формат 51 и пересчёт из E03 compare.py, с проверкой на матрицах E04.
    m = np.ndarray((count,600), '<f8', raw, start+16, (5495,8))
    v = .00098242*m[:,:208] - .00019607*m[:,322:530]
    assert np.isfinite(v).all() and np.all(v.sum(1)>0)
    meta = dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(),
                clock=item('Time'), gain=int(item('Gain')), notes=bool(item('Notes') or item('Short Comment')))
    return v, gains, meta


def windows(v, limit=.006):
    """E03 replay_frames.m для 08. В Python правая граница исключена."""
    g = v.sum(axis=1)
    t = np.arange(len(g))
    cs = np.r_[0., np.cumsum(g)]
    lo, hi = np.maximum(0,t-15), np.minimum(t+15,len(t))
    avg = (cs[hi]-cs[lo])/(hi-lo)
    ok = abs(np.gradient(avg))*FS/abs(avg) < limit
    edges = np.flatnonzero(np.diff(np.r_[False, ok, False])).reshape(-1,2)
    return [(int(a+10),int(b-10)) for a,b in edges if b-a>60]


def distance(x,y):
    return 100*norm(y-x)/norm(x)


def contrast(x,y):
    k = (y@x)/(x@x)
    return dict(sum_pct=100*(y.sum()/x.sum()-1), vector_pct=distance(x,y),
                scale=k, shape_pct=100*norm(y-k*x)/norm(y), higher=int((y>x).sum()))


def summary(x):
    m = x.mean(axis=0)
    n = len(x)//FS
    start = (len(x)-n*FS)//2
    blocks = x[start:start+n*FS].reshape(n,FS,-1).mean(axis=1)
    h = len(x)//2
    return dict(g_sum=m.sum(), seconds=n, half_pct=distance(x[:h].mean(0),x[-h:].mean(0)),
                block_max_pct=max(distance(m,p) for p in blocks),
                trim_pct=distance(m,x[10:-10].mean(0)),
                drift_pct=100*(x[-h:].sum()/x[:h].sum()-1))


def write(folder, name, rows):
    with (folder/(name+'.csv')).open('w', encoding='utf-8', newline='') as f:
        out=csv.DictWriter(f, fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        for row in rows:
            out.writerow({k:f'{v:.8f}' if isinstance(v,float) else v for k,v in row.items()})


def calibration(data, means, table):
    t = loadmat(WORK/'transfer.mat',simplify_cells=True)
    assert t['error06']<1e-8
    for tag,stem in [('A06','frames06'),('A08','solo08')]:
        ref = loadmat(EIT/'arc'/(stem+'.mat'))
        np.testing.assert_array_equal(data[tag].T,ref['vv'])
        if tag=='A08':
            assert windows(data[tag])==list(zip(ref['st'].ravel()-1,ref['sp'].ravel()))
        else:
            assert ref['st'].item()==61 and ref['sp'].item()==359
    a,b = t['v06'].T,t['v08'].T
    rows=[]
    for i in range(8):
        label='step'+str(i) if i else 'frc'
        f=loadmat(EIT/'e04'/'fat_box'/(label+'.mat'),simplify_cells=True)['f']
        assert f['converged']
        np.testing.assert_array_equal(t['sigma'][:,i],f['sigma'])
        np.testing.assert_array_equal((b if i else a)[i],f['V_pred'])
        tag='A08' if i else 'A06'
        y=data[tag][int(f['frame'])-1]
        np.testing.assert_array_equal(y,f['y'])
        u=means['A08.'+str(i)] if i else data['A06'][60:359].mean(0)
        rows.append(dict(tag=tag,step=i,frame=int(f['frame']),
                         bound='|'.join(f['names'][f['bound'].astype(bool)&~f['fixed'].astype(bool)]),
                         observed_frame_06_pct=distance(y,a[i]),observed_frame_08_pct=distance(y,b[i]),
                         observed_window_06_pct=distance(u,a[i]),observed_window_08_pct=distance(u,b[i]),
                         calibration_pct=100*norm(b[i]-a[i])/norm(y),
                         calibration_shape_pct=contrast(a[i],b[i])['shape_pct'],
                         rho_lung=1/f['sigma'][3],rho_heart_region=1/f['sigma'][1],rho_fat=1/f['sigma'][4]))
    write(table,'calibration',rows)
    rows=[]
    # Параметры фиксированы по строкам E04. Сравнение при единой и разной калибровке.
    for p,q in [(0,1),(0,7),(1,7),*( (i,i+1) for i in range(1,7) )]:
        x = means['A08.'+str(p)] if p else data['A06'][60:359].mean(0)
        y = means['A08.'+str(q)]
        observed = y-x
        for kind,dx in [('06',a[q]-a[p]),('08',b[q]-b[p]),('E04',(b[q]-a[p]) if not p else b[q]-b[p])]:
            if p and kind=='E04':
                continue
            rows.append(dict(start=p,end=q,layout=kind,observed_pct=distance(x,y),
                             modeled_pct=100*norm(dx)/norm(x),error_pct=distance(observed,dx),
                             cosine=(observed@dx)/norm(observed)/norm(dx)))
    write(table,'change',rows)


def transfer_b(folder, means, table):
    """Читаем только готовые прогнозы ЭИТ двух высот и проверяем их происхождение."""
    audit = json.loads((folder/'belt_height_comparison_v1.local.json').read_text(encoding='utf-8-sig'))
    x=means['B02.prior']
    rows=[]
    ids=[]
    for sub,entry in zip(('stl_effective_fit_q64_v1','stl_effective_fit_belt_minus20_v1'),
                         audit['rows'], strict=True):
        source=folder/sub/'STL.mat'
        for path in (source,source.parent/'effective_fit.local.json'):
            digest, = [v for k,v in audit['sources'].items() if Path(k.replace(chr(92),'/')).parts[-2:]==(sub,path.name)]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        meta=json.loads((source.parent/'effective_fit.local.json').read_text(encoding='utf-8-sig'))
        assert meta['names']==['soft_background','lung','bone','heart','fat']
        assert (meta['frequency_Hz'],meta['current_A'],meta['gain'])==(79505,.007234,1)
        obj=loadmat(source,variable_names=['V_eit','identity','sigma'],simplify_cells=True)
        ids.append(obj['identity']['reference_sha256'])
        pred=obj['V_eit']
        np.testing.assert_allclose(1/obj['sigma'],entry['fit']['rho_ohm_m'],rtol=1e-10)
        assert abs(distance(x,pred)-entry['fit']['eit_relative_residual_pct'])<1e-8
        for window in ('B02.prior','B02.1','B04.2','B04.prior','B02.2','B04.1'):
            rows.append(dict(z_mm=entry['actual_mean_z_mm'],window=window,err_pct=distance(means[window],pred),
                             after_scale_pct=contrast(pred,means[window])['shape_pct']))
    assert ids[0]==ids[1]
    write(table,'transfer_b',rows)


def main(july, sept, table, archive):
    data,gains,meta,means={},{},{},{}
    plateaus, checks, pairs, files=[],[],[],[]
    selections=[]
    for s,path in [('A',sept),('B',july)]:
        for rec in N[s]:
            tag=s+rec
            v,g,info=read(path/f'ID_SC_{rec}_001.eit',tag)
            data[tag],gains[tag],meta[tag]=v,g,info
            win=windows(v)
            if tag in ('A02','A05','A08','B02','B04'):
                # Вложенный интервал с наибольшей суммой для каждого порога.
                peak=[max(windows(v,t),key=lambda lr:v[slice(*lr)].mean())
                      for t in (.004,.006,.008)]
                l=max(a for a,b in peak)
                r=min(b for a,b in peak)
                assert r-l>=60
                selections.append(dict(tag=tag,start_s=l/FS,end_s=r/FS,first_frame=l+1,last_frame=r,
                    placement_cm=BELT[rec] if s=='A' else '',
                    source='протокол ступенчатого вдоха и сигнал' if s=='A' else 'только сигнал',
                    ct='кандидат, нет независимого объёма',**summary(v[l:r])))
            files.append(dict(tag=tag,frames=len(v),duration_s=len(v)/FS, gain=info['gain'],
                              placement_cm=BELT[rec] if s=='A' else '',n=len(win)))
            for i,(l,r) in enumerate(win,1):
                key=f'{tag}.{i}'
                if tag in ('A02','A05','A08'):
                    label='ступенчатый вдох, протокол и сигнал'
                    ct='кандидат, глубина неизвестна' if i==len(win) else 'промежуточный уровень'
                elif tag.startswith('A'):
                    label='ФОЕ, протокол и сигнал' if i==1 else 'после ФОЕ, только сигнал'
                    ct='другое состояние' if i==1 else 'не установлено'
                else:
                    label='только сигнал'
                    ct='кандидат, глубина неизвестна' if key in ('B02.1','B04.2') else 'нижний уровень'
                means[key]=v[l:r].mean(0)
                plateaus.append(dict(key=key,start_s=l/FS,end_s=r/FS,first_frame=l+1,last_frame=r,
                                     source=label,ct=ct,**summary(v[l:r])))
            for level in (.004,.006,.008):
                alt=windows(v,level)
                for i,(l,r) in enumerate(alt,1):
                    if level==.004 and tag in ('A02','A05','A08','B02','B04'):
                        if (tag=='B02' and i==1) or (tag!='B02' and i==len(alt)):
                            means[tag+'.strict']=v[l:r].mean(0)
                        if tag=='A05' and i==len(alt)-1:
                            means['A05.penultimate']=v[l:r].mean(0)
                    checks.append(dict(tag=tag,threshold=level,n=len(alt),window=i,
                                       start_s=l/FS,end_s=r/FS,**summary(v[l:r])))
    if {r['tag']:r['n'] for r in files} != dict(A01=1,A02=7,A04=1,A05=7,A06=2,A08=7,B01=0,B02=2,B03=0,B04=2):
        raise ValueError('Изменились границы проб. Проверить метки.')
    for x,y in PAIRS:
        np.testing.assert_array_equal(gains[x],gains[y])
    def pair(k,x,y):
        pairs.append(dict(kind=k,start=x,end=y,**contrast(means[x],means[y])))
    for base,s in PAIRS[:3]:
        pair('FRC_first',base+'.1',s+'.1')
        pair('FRC_last',base+'.1',s+'.7')
        pair('range',s+'.1',s+'.7')
        for i in range(1,7):
            pair('adjacent',s+'.'+str(i),s+'.'+str(i+1))
    pair('upper','B02.1','B04.2')
    pair('lower','B02.2','B04.1')
    pair('range','B02.2','B02.1')
    pair('range','B04.1','B04.2')
    means['B02.delta']=means['B02.1']-means['B02.2']
    means['B04.delta']=means['B04.2']-means['B04.1']
    pair('delta','B02.delta','B04.delta')
    for tag,l,r in [('B02',36,44),('B04',30,37)]:
        means[tag+'.prior']=data[tag][FS*l:FS*r+1].mean(0)
    pair('prior','B02.prior','B04.prior')
    assert abs(pairs[-1]['vector_pct']-1.65238)<.00001
    for row in plateaus:
        key=row['key']
        if key in ('B02.1','B04.2','B02.2','B04.1','A02.7','A05.7','A08.7'):
            v=data[key[:3]][row['first_frame']-1:row['last_frame']]
            means[key+'c']=v[len(v)//2-30:len(v)//2+30].mean(0)
    pair('upper_3s','B02.1c','B04.2c')
    pair('lower_3s','B02.2c','B04.1c')
    for s in ('A02','A05','A08'):
        pair('center_3s',s+'.7',s+'.7c')
        pair('strict',s+'.7',s+'.strict')
    pair('strict_upper','B02.strict','B04.strict')
    pair('strict_split','A05.penultimate','A05.strict')
    means['B04.pred']=means['B04.1']+means['B02.delta']
    pair('empirical','B04.2','B04.pred')
    pair('no_change','B04.2','B04.1')
    means['B04.scale']=means['B04.1']*(means['B02.1'].sum()/means['B02.2'].sum())
    pair('scalar','B04.2','B04.scale')
    table.mkdir(exist_ok=True)
    write(table,'selection',selections)
    calibration(data,means,table)
    if archive:
        transfer_b(archive,means,table)
    for name,rows in [('records',files),('windows',plateaus),('thresholds',checks),('pairs',pairs)]:
        write(table,name,rows)
    (WORK/'inputs.local.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
    print(len(plateaus),'окон,',len(pairs),'сопоставлений')
    for x,y in [('A01','A04'),('A04','A06'),('B01','B02')]:
        print(x,y,np.count_nonzero(gains[x][:208]!=gains[y][:208]))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--july',required=True,type=Path)
    p.add_argument('--sept',default=WORK,type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--table',default=WORK/'tables',type=Path)
    main(**vars(p.parse_args()))
