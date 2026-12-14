"""HEIT-R2-H4. No FEM runs. Read pinned H2/H5/H7, use python -B."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import csv, gzip, hashlib, io, importlib.util, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
if not __debug__:
    raise RuntimeError('Assertions required')
HERE = Path(__file__).resolve().parent
R = HERE.parent
P = HERE.parents[3]/'.notebook-runs'/R.parent.name/'round2'
DEST = P/'H4'
PIN = {'H2':'9b37132c48179e6dc42cf80e8e23679f37baed86c61eab5f0f77e0ab050f9e71',
       'H7':'47340c3ece72b7331051fe5f09100d85590314fd48aa8162ee7a8a6426ca2fd0',
       'H5':'5e66d7d7708165cdc90b7dbedce28bf1a07b93aa57dedaaf527f14b38882cdfe'}
PPIN = {'H2':'35dc9758ca68ff75e870bb719312400e87167e31daf095d03b2e27b22154bd59',
        'H7':'847f0ba190d57ff83191f1edf54defebe29a6fdc2500461a61136da1c2665e11',
        'H5':'98b83b97cc01b9550e5789fce457a10bcfba59b7368a9f117acfebeae4d43f65'}
MODELS = {'00':[0,3], '10':[0,1,3], '01':[0,3,4], '11':[0,1,3,4]}
REG = 'SHBLF'
SHIFT = {'safe':(0,0),'i-1':(-1,0),'i+1':(1,0),'j-1':(0,-1),
         'j+1':(0,1),'both-1':(-1,-1),'both+1':(1,1)}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def verify(d, pin):
    m=d/'SHA256SUMS.txt'
    assert sha(m)==pin, m
    entries=set()
    for line in m.read_text(encoding='utf8').splitlines():
        h,n=line.split('  ',1)
        assert n==Path(n).name and n not in entries and sha(d/n)==h, n
        entries.add(n)
    return entries
def module(p):
    spec=importlib.util.spec_from_file_location('r2_'+p.stem,p)
    api=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return api
def get_inputs():
    for k in PIN:
        entries=verify(R/k,PIN[k])
        if k!='H2':
            assert ('read_h5.py' if k=='H5' else 'timing.py') in entries
        verify(P/k/('private' if k=='H5' else ''),PPIN[k])
    h7,h5=module(R/'H7/timing.py'),module(R/'H5/read_h5.py')
    _,api,ws,volts,hashes=h7.source()
    d,s,rev=h7.layout(hashes)
    ch7=load(R/'H7/channels.csv')
    ch5=load(R/'H5/channels.csv')
    assert len(ch7)==len(ch5)==208
    for i,(a,b) in enumerate(zip(ch7,ch5)):
        for f,g,x in zip(('channel','drive','sense','reciprocal','reciprocity_id'),
                         ('channel0','drive0','sense0','partner0','pair0'),(i,d[i],s[i],rev[i],min(i,rev[i]))):
            assert int(a[f])-1==int(b[g])==x
        assert int(a['even'])==int((d[i]+s[i])%2==0)
    cuts={k:(tr,te,drop) for k,tr,te,drop in h7.partitions((d,s,rev))}
    for row in load(R/'H7/groups.csv'):
        ix=lambda field: np.fromstring(row[field],dtype=int,sep=' ')-1 if row[field] else np.array([],int)
        for actual,name in zip(cuts[row['split_id']],('fit','test','embargo')):
            np.testing.assert_array_equal(actual,ix(name))
        tr=cuts[row['split_id']][0]
        np.testing.assert_array_equal(ix('even_fit'),tr[(d[tr]+s[tr])%2==0])
    even=(d+s)%2==0
    cuts['P_even']=np.where(even)[0],np.where(~even)[0],np.array([],int)
    del cuts['ALL']
    for tr,te,drop in cuts.values():
        assert sorted(np.r_[tr,te,drop])==list(range(208)) and set(rev[tr])==set(tr)
    blocks=defaultdict(list)
    for r in load(P/'H7/pairs.csv'):
        if r['keep']!='1' or r['detector'] not in h7.DETECTORS:
            continue
        if r['status']!='primary' and r['detector']!='BP3':
            continue
        k=r['split_id']
        if k=='ALL':
            if r['detector']!='EVEN' or r['scope']!='H2':
                continue
            assert r['marker_set']=='even_fit'
            k='P_even'
        else:
            assert r['marker_excludes_test']=='1' and int(r['window_excludes_test'])==(r['scope']=='TRAIN')
        blocks[r['window_id'],r['scope'],k,r['detector']].append(r)
    for scope,total in [('H2',688),('TRAIN',679)]:
        ll=list(h7.handoff(scope))
        assert len(ll)==80 and sum(len(b['pairs']) for b in ll)==total
        for b in ll:
            a=blocks[b['window_id'],scope,b['split_id'],'BP3']
            assert b['pairs']==[(int(x['minimum']),int(x['maximum'])) for x in a]
            assert b['ordinals']==[int(x['ordinal']) for x in a]
    # The independent parity test uses only the even channels for the markers.
    for w in ws:
        if w['status']!='primary':
            continue
        v=volts[w['source_key']]
        fixed=h7.candidates(api,h7.streams(api,v[:,even],np.ones(even.sum(),bool)),
                            int(w['first_frame']),int(w['last_frame']))
        a=blocks[w['window_id'],'H2','P_even','EVEN']
        assert [(i,j) for _,i,j,reason in fixed['BP3'] if not reason]==[(int(x['minimum']),int(x['maximum'])) for x in a]
    ops={}
    for m in load(R/'H5/operators.csv'):
        wid=m['window_id']
        w,=[a for a in ws if a['window_id']==wid]
        for k in ('method','record','series','condition','first_frame','last_frame','status'):
            assert m[k]==w[k]
        assert float(m['freq_kHz'])==79.505 and float(m['current_uA'])==7234
        op=h5.read_h5(wid,m['variant'])
        assert op['regions']==('soft_background','heart','bone','lung','fat')
        assert op['pulse_allowed'].tolist()==[True,True,False,True,True]
        ref,=[a for a in ws if a['window_id']==m['fit_window']]
        v=volts[ref['source_key']][int(ref['first_frame'])-1:int(ref['last_frame'])]
        np.testing.assert_allclose(v.mean(0),op['y_fit'],rtol=1.e-12,atol=1.e-14)
        assert all(np.isfinite(op[k]).all() for k in ('W','J_log_rho','rho'))
        ops[wid,m['variant']]=op
    assert len(ops)==110
    return h7,ws,volts,cuts,blocks,ops


def solution(y, J, W, tr, cols):
    a=J[tr][:,cols]*W[tr,None]
    x,_,rank,sv=np.linalg.lstsq(a,(y[:,tr]*W[tr]).T,rcond=None)
    assert rank==len(cols)
    z=np.zeros((len(y),5))
    z[:,cols]=x.T
    return z,sv[0]/sv[-1]
def sq(y):
    return np.einsum('ij,ij->i',y,y)
def calc(y,op,W,tr,te):
    J=op['J_log_rho']
    A=J[tr]*W[tr,None]
    Q=np.linalg.qr(A[:,[0,3]])[0]
    B=A[:,[1,4]]
    C=B-Q@(Q.T@B)
    cn=np.linalg.norm(C,axis=0)
    corr=(C[:,0]@C[:,1])/np.prod(cn)
    unique=cn*np.sqrt(1-corr**2)/np.linalg.norm(B,axis=0)
    xx={}
    s={'obs':sq(y[:,te]),'wobs':sq(y[:,te]*W[te])}
    for model,cols in MODELS.items():
        z,cond=solution(y,J,W,tr,cols)
        xx[model]=z
        e=y[:,te]-z@J[te].T
        s['e'+model]=sq(e)
        s['we'+model]=sq(e*W[te])
    zz,ct=solution(y,J,W,te,MODELS['11'])
    xx['probe']=zz
    for i in MODELS['11']:
        yhat=xx['11'][:,i,None]*J[te,i]
        s['dot'+REG[i]]=np.sum(yhat*y[:,te],axis=1)
        s['sq'+REG[i]]=sq(yhat)
    diag=dict(cond=cond,cond_probe=ct,partial_cos=corr,uniqH=unique[0],uniqF=unique[1])
    return xx,s,diag

def report(xx,s,rho,te_len):
    out={}
    for prefix in ('','w'):
        den=s[prefix+'obs'].sum()
        assert den>0
        e={m:100*np.sqrt(s[prefix+'e'+m].sum()/den) for m in MODELS}
        out.update({prefix+'E'+k:v for k,v in e.items()})
        out.update({prefix+'H0':e['00']-e['10'],prefix+'H1':e['01']-e['11'],
                    prefix+'F0':e['00']-e['01'],prefix+'F1':e['10']-e['11'],
                    prefix+'I':e['01']-e['11']-e['00']+e['10']})
    for k in ('obs','e00','e10','e01','e11'):
        out[k+'_uV']=1.e6*np.sqrt(s[k].mean()/te_len)
    for i in MODELS['11']:
        t=REG[i]
        out['proj'+t]=100*s['dot'+t].sum()/s['obs'].sum()
        out['rms'+t+'_uV']=1.e6*np.sqrt(s['sq'+t].mean()/te_len)
        for k in ('11','probe','10' if i!=4 else '01'):
            if i in (0,3) and k!='11':
                continue
            x=xx[k][:,i]
            r=np.expm1(np.median(x))
            out[t+k+'_pct']=100*r
            out[t+k+'_ohm_m']=rho[i]*r
            out[t+k+'_pos']=(x>0).sum()
    for i,k in ((1,'10'),(4,'01')):
        t=REG[i]
        vals=xx['11'][:,i]
        out['flip'+t]=np.sum(vals*xx[k][:,i]<0)
        out['probe_flip'+t]=np.sum(vals*xx['probe'][:,i]<0)
        out['exchange'+t+'_pp']=100*np.median(np.expm1(vals)-np.expm1(xx[k][:,i]))
    return out

def asnum(x):
    return format(x,'.14g') if isinstance(x,(float,np.floating)) else str(x)
def fmtrow(row):
    return [asnum(v) for v in row.values()]
def save(p,raw,check):
    if check:
        assert raw==p.read_bytes(),p.name
    else:
        p.write_bytes(raw)
def render(folder,name,rows,check):
    buf=io.StringIO(newline='')
    wr=csv.writer(buf,lineterminator='\n')
    wr.writerow(rows[0].keys())
    for r in rows:
        assert list(r)==list(rows[0])
        wr.writerow(fmtrow(r))
    save(folder/name,buf.getvalue().encode('utf-8'),check)
    print(name,len(rows),flush=True)

def cases(w,ops,ws):
    wid=w['window_id']
    variants=[k[1] for k in ops if k[0]==wid]
    for v in variants:
        for weight in (['pred','unit'] if v=='primary' else ['pred','unit','fixed']):
            for signal in ('band','raw'):
                for scope in (('H2','TRAIN') if w['status']=='primary' else ('H2',)):
                    yield scope,'BP3','all','drive',signal,v,weight,'real',None
    if w['status']!='primary':
        return
    for weight in ['pred','unit']:
        for scope in ('H2','TRAIN'):
            for det in ('BP3','MA','BP7','LOCAL','EVEN'):
                for subset in (('common5','trim10',*SHIFT) if det=='BP3' else ('all','common5')):
                    yield scope,det,subset,'drive','band','primary',weight,'real',None
        yield 'H2','EVEN','all','parity','band','primary',weight,'real',None
    low,=[a for a in ws if a['source_key']==w['source_key'] and a['condition'] in ('s1','lower')]
    primary=(wid,'primary')
    swaps=[(primary,primary,'match'),(primary,(low['window_id'],'primary'),'low_fit'),
           ((low['window_id'],'primary'),primary,'low_gen')]
    for v in variants:
        if ops[wid,v]['meta']['operator_id']!=ops[primary]['meta']['operator_id']:
            swaps.extend([(primary,(wid,v),'geom_fit'),((wid,v),primary,'geom_gen')])
    for src,inv,why in swaps:
        for null in ('H','F'):
            for weight in ('fixed','unit'):
                yield 'H2','BP3','all','drive','band',inv[1],weight,'zero'+null,(src,inv,why)
def get_block(blocks,w,scope,split,det,subset):
    rr=blocks[w['window_id'],scope,split,det]
    assert rr
    if subset!='all':
        rr=[r for r in rr if r['shift_safe' if subset in SHIFT else subset]=='1']
    if not rr:
        return rr,None
    pp=np.array([(int(r['minimum']),int(r['maximum'])) for r in rr])+SHIFT.get(subset,(0,0))
    assert np.all(pp[:,0]<pp[:,1]) and pp.min()>=int(rr[0]['first_frame']) and pp.max()<=int(rr[0]['last_frame'])
    return rr,pp
def bounds(op):
    return '|'.join(REG[i] for i in (0,1,3) if op['bound_base'][i]) or '-'
def join(data):
    return {k:np.concatenate([x[k] for x in data]) for k in data[0]}
def run(check=False):
    h7,ws,volts,cuts,blocks,ops=get_inputs()
    summary,groups,trace=[],[],[]
    buf=io.BytesIO()
    gz=gzip.GzipFile(filename='',fileobj=buf,mode='wb',mtime=0,compresslevel=3)
    text=io.TextIOWrapper(gz,encoding='utf-8',newline='')
    writer=csv.writer(text,lineterminator='\n')
    n=0
    for w in ws:
        wid=w['window_id']
        v=volts[w['source_key']]
        bp=h7.band(v)
        base=ops[wid,'primary']
        for scope,det,subset,split_type,signal,var,weight,kind,swap in cases(w,ops,ws):
            src,inv,why=swap or (None,(wid,var),'actual')
            op=ops[inv]
            meta=op['meta']
            W={'pred':op['W'],'unit':np.ones(208),'fixed':base['W']}[weight]
            keys={k:w[k] for k in ('method','series','record','condition','window_id','status','fs_Hz','freq_kHz')}
            cid=f'C{len(summary)+1:04d}'
            keys.update(case_id=cid,scope=scope,detector=det,subset=subset,split_type=split_type,
                        signal=signal,variant=var,weight=weight,kind=kind,swap=why,
                        inv_window=inv[0],operator_id=meta['operator_id'],fit_id=meta['fit_id'],
                        fit_window=meta['fit_window'],fit_here=meta['fit_uses_record'],
                        geometry_here=meta['geometry_uses_record'],bounds_full=meta['bounds_use_full_data'],
                        active=bounds(op),marker_blind=1,window_blind=int(scope=='TRAIN'),
                        gen_window=src[0] if src else '',gen_variant=src[1] if src else '',
                        gen_id=ops[src]['meta']['operator_id'] if src else '')
            metrics=[]
            bx,bs=[],[]
            for split,(tr,te,drop) in cuts.items():
                if (split=='P_even')!=(split_type=='parity'):
                    continue
                rr,pp=get_block(blocks,w,scope,split,det,subset)
                if not rr:
                    continue
                y=h7.delta(bp if signal=='band' else v,pp)
                true=np.zeros((len(pp),5))
                if src:
                    cols=MODELS['01' if kind=='zeroH' else '10']
                    true,_=solution(y,base['J_log_rho'],W,tr,cols)
                    y=true@ops[src]['J_log_rho'].T
                    if why in ('low_fit','low_gen'):
                        assert np.array_equal(ops[src]['centres_m'],op['centres_m'])
                        assert not np.array_equal(ops[src]['rho'],op['rho'])
                    elif why.startswith('geom'):
                        assert np.array_equal(ops[src]['rho'],op['rho'])
                xx,s,diag=calc(y,op,W,tr,te)
                if why=='match':
                    np.testing.assert_allclose(xx['11'],true,atol=2.e-13,rtol=1.e-11)
                bx.append(xx)
                bs.append(s)
                row=dict(case_id=cid,split_id=split,first_frame=rr[0]['first_frame'],
                         last_frame=rr[0]['last_frame'],n=len(rr),fit=len(tr),test=len(te),embargo=len(drop),
                         **diag,**report(xx,s,op['rho'],len(te)))
                metrics.append(row)
                groups.append(row)
                for i,r in enumerate(rr):
                    a=dict(case_id=cid,split_id=split,pair_id=r['pair_id'],bp3_ordinal=r['bp3_ordinal'],
                           first_frame=row['first_frame'],last_frame=row['last_frame'],ordinal=r['ordinal'],
                           minimum=pp[i,0],maximum=pp[i,1])
                    for k,vals in xx.items():
                        for j in MODELS.get(k,MODELS['11']):
                            a[REG[j]+k]=vals[i,j]
                    for j in MODELS['11']:
                        a['truth'+REG[j]]=true[i,j] if src else ''
                    a.update({k:b[i] for k,b in s.items()})
                    if not n:
                        writer.writerow(a.keys())
                    writer.writerow(fmtrow(a))
                    n+=1
            assert metrics
            xx,s=join(bx),join(bs)
            row=dict(**keys,n=len(xx['11']),groups=len(metrics),**report(xx,s,op['rho'],metrics[0]['test']))
            for k in ('H0','H1','F0','F1','I','wH1','wF1'):
                values=[x[k] for x in metrics]
                row[k+'_wins']=sum(t>1.e-9 for t in values)
                row[k+'_min']=min(values)
                row[k+'_max']=max(values)
            for k in ('H','F'):
                row[k+'_opposite']=sum(x[k+'11_pct']*x[k+'probe_pct']<0 for x in metrics)
            row['cond_max']=max(x['cond'] for x in metrics)
            for k in ('partial_cos','uniqH','uniqF'):
                row[k+'_min']=min(x[k] for x in metrics)
                row[k+'_max']=max(x[k] for x in metrics)
            summary.append(row)
        print(wid,len(summary),n,flush=True)
    text.close()
    assert len({tuple(v for k,v in r.items() if k!='case_id') for r in summary})==len(summary)
    for (wid,v),op in ops.items():
        m=op['meta']
        trace.append(dict(**m,active=bounds(op),**{REG[i]:x for i,x in enumerate(op['rho'])}))
    render(DEST,'operators.csv',trace,check)
    render(DEST,'inputs.csv',[dict(branch=k,public=PIN[k],private=PPIN[k]) for k in PIN],check)
    render(HERE,'factorial.csv',summary,check)
    render(HERE,'groups.csv',groups,check)
    save(DEST/'paired.csv.gz',buf.getvalue(),check)
    print('paired.csv.gz',n,len(buf.getvalue()))
if __name__=='__main__':
    run('--check' in sys.argv)

