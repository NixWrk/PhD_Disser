"""Match all exported rows at fixed candidate scales; no waveform analysis."""
import sys,json
from pathlib import Path
from datetime import datetime
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parent
meta=json.loads((ROOT/'independent_structure.json').read_text(encoding='utf-8'))

def uint(a,off,n):
    out=a[:,off].astype('int64')
    for k in range(1,n):out|=a[:,off+k].astype('int64')<<(8*k)
    return out

def sint(a,off,n):
    out=uint(a,off,n);return np.where(out>=(1<<(8*n-1)),out-(1<<(8*n)),out)

txt=[(m,np.load(ROOT/f'txt_{m["id"]}.npy')) for m in meta['files'] if m['name'].endswith('.txt')]
result={'method':'Exhaustive candidate search by COUNT and both signed24 fields at fixed scale 0.001; full-record comparison, no fitted scale or waveform alignment','index_base':0,'matches':[],'candidate_diagnostics':[]}
for bm in meta['files']:
    if not bm['name'].endswith('.bin'):continue
    bid=bm['id'];b=np.load(ROOT/f'bin_{bid}_records.npy',mmap_mode='r');offs=np.load(ROOT/f'bin_{bid}_offsets.npy',mmap_mode='r');states=np.load(ROOT/f'bin_{bid}_states.npy',mmap_mode='r')
    e1=sint(b,2,3);e2=sint(b,5,3)
    for tm,t in txt:
        candidates=np.flatnonzero((b[:,1]==t[0,0])&(abs(e1-round(t[0,1]*1000))<=5)&(abs(e2-round(t[0,2]*1000))<=5))
        result['candidate_diagnostics'].append({'bin_id':bid,'txt_id':tm['id'],'prefix_one_row_candidates':len(candidates)})
        for start in candidates:
            end=int(start)+len(t)
            if end>len(b):continue
            sl=slice(start,start+min(len(t),32));tt=t[:32]
            if not (np.array_equal(b[sl,1],tt[:,0]) and np.max(abs(e1[sl]*.001-tt[:,1]))<=.005000001 and np.max(abs(e2[sl]*.001-tt[:,2]))<=.005000001):continue
            sl=slice(start,end)
            errors=[float(np.max(abs(e1[sl]*.001-t[:,1]))),float(np.max(abs(e2[sl]*.001-t[:,2])))]
            if not np.array_equal(b[sl,1],t[:,0]) or max(errors)>.005000001:continue
            m={'txt_id':tm['id'],'txt_name':tm['name'],'bin_id':bid,'bin_name':bm['name'],'start_data_index':int(start),'end_exclusive':end,'rows':len(t),'first_byte_offset':int(offs[start]),'last_packet_byte_offset':int(offs[end-1]),'counter_equal_all':True,'emg_max_residual_mV':errors,'states':np.unique(states[sl]).tolist(),'n_values':np.unique(b[sl,8]).tolist(),'first_packet_hex':bytes(b[start]).hex(' '),'txt_first_row':t[0].tolist()}
            if m['n_values']==[1]:
                a=b[sl]
                predicted=np.column_stack([uint(a,13,4)*1e-5,uint(a,17,4)*1e-5,sint(a,21,2)/360,sint(a,23,2)/360,uint(a,25,3)*.001,uint(a,28,3)*.001,sint(a,31,2)/360,sint(a,33,2)/360])
                m['other_columns_fixed_scale_max_residual']=np.max(abs(predicted-t[:,3:]),axis=0).tolist()
                m['unassigned_bytes_9_12_unique']=np.unique(a[:,9:13],axis=0).tolist()
            result['matches'].append(m)
            print('MATCH',tm['name'],'BIN',bid,'start',int(start),'rows',len(t),'state',m['states'],'errors',errors,'other',m.get('other_columns_fixed_scale_max_residual'),flush=True)
    del b,e1,e2,offs,states
matches=sorted(result['matches'],key=lambda m:(m['bin_id'],m['start_data_index']))
result['unmatched_txt']=[m['name'] for m,t in txt if not any(q['txt_id']==m['id'] for q in matches)]
result['time_checks']=[]
for first,last in zip(matches[:-1],matches[1:]):
    if first['bin_id']!=last['bin_id']:continue
    a=next(q for q in meta['files'] if q['id']==first['txt_id']);b=next(q for q in meta['files'] if q['id']==last['txt_id'])
    dt=(datetime(*b['zip_datetime'])-datetime(*a['zip_datetime'])).total_seconds()
    dn=last['end_exclusive']-first['end_exclusive']
    result['time_checks'].append({'from_id':a['id'],'to_id':b['id'],'end_sample_delta':dn,'zip_mtime_delta_s':dt,'implied_samples_per_second':dn/dt if dt else None})
if matches:
    first,last=matches[0],matches[-1]
    a=next(q for q in meta['files'] if q['id']==first['txt_id']);b=next(q for q in meta['files'] if q['id']==last['txt_id'])
    dt=(datetime(*b['zip_datetime'])-datetime(*a['zip_datetime'])).total_seconds();dn=last['end_exclusive']-first['end_exclusive']
    result['overall_time_check']={'first_txt':a['name'],'last_txt':b['name'],'end_sample_delta':dn,'zip_mtime_delta_s':dt,'implied_samples_per_second':dn/dt}
(ROOT/'independent_matches.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('UNMATCHED',result['unmatched_txt']);print('TIME',result.get('overall_time_check'))
