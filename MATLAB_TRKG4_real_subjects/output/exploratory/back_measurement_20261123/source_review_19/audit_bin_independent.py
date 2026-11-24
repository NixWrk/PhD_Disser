"""Independent, local archive inspection. No source extraction or source writes."""
import sys, io, json, zipfile, hashlib, struct, re
from pathlib import Path
from collections import Counter
from array import array
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parent
ZIP = Path(r'C:/Users/ELVIS_NIX/Downloads/Telegram Desktop/Scorp_19_11_26.zip')

def decode(b):
    out=bytearray(); i=0
    while i<len(b):
        c=b[i]
        if not c or i+c>len(b): raise ValueError('COBS length')
        out.extend(b[i+1:i+c]); i+=c
        if c!=255 and i<len(b): out.append(0)
    return bytes(out)

def inspect():
    result={'archive':str(ZIP),'sha256':hashlib.file_digest(ZIP.open('rb'),'sha256').hexdigest(),'files':[]}
    with zipfile.ZipFile(ZIP) as z:
        result['archive_comment_hex']=z.comment.hex()
        for file_id,zi in enumerate(q for q in z.infolist() if not q.is_dir()):
            source=z.read(zi)
            meta={'id':file_id,'name':zi.filename,'size':len(source),'sha256':hashlib.sha256(source).hexdigest(),
                  'zip_datetime':list(zi.date_time),'zip_extra_hex':zi.extra.hex(),'zip_comment_hex':zi.comment.hex()}
            if zi.filename.endswith('.txt'):
                lines=source.decode('ascii').splitlines()
                data=pd.read_csv(io.BytesIO(source),sep='\t',decimal=',',index_col=False,usecols=range(11)).to_numpy(float)
                np.save(ROOT/f'txt_{file_id}.npy',data)
                meta.update(header=lines[0].split('\t'),rows=len(data),first_count=int(data[0,0]),last_count=int(data[-1,0]),
                            counter_nonunit_steps=np.flatnonzero(np.diff(data[:,0].astype(int))%256!=1).tolist(),
                            all_finite=bool(np.isfinite(data).all()),field_count_hist=dict(Counter(len(s.split('\t')) for s in lines[1:])),
                            nonnumeric_lines=[i+1 for i,s in enumerate(lines[1:],1) if s and not re.match(r'^\d+\t',s)],
                            text_ascii=True)
                print('TXT',file_id,zi.filename,'rows',len(data),'gaps',len(meta['counter_nonunit_steps']),flush=True)
            else:
                counts=Counter();controls={};transitions=[];other={};failures=[];offset=0;state=-1
                offsets=array('Q');states=array('h');records=bytearray();prev=None;gaps=[];idx=0
                parts=source.split(b'\0')
                for enc in parts[:-1]:
                    start=offset;offset+=len(enc)+1
                    if not enc: counts['empty']+=1;continue
                    try: d=decode(enc)
                    except ValueError:
                        failures.append({'offset':start,'length':len(enc)});continue
                    key=f'{d[0]:02x}/{len(d)}';counts[key]+=1
                    if d[0]==0x10 and len(d)>=15 and len(d)==15+22*d[8]:
                        offsets.append(start);states.append(state);records.extend(d[:37])
                        if prev is not None and (d[1]-prev)%256!=1: gaps.append({'index':idx,'before':prev,'after':d[1],'offset':start})
                        prev=d[1];idx+=1
                    elif d[0]==0x11:
                        h=d.hex()
                        if h not in controls:
                            control={'state_id':len(controls),'length':len(d),'hex':h,'first_offset':start,'occurrences':0}
                            if len(d) in (22,64):control.update(u16_at_2_4_6_8_10=list(struct.unpack_from('<5H',d,2)),byte_1=d[1],byte_12=d[12],byte_13=d[13],groups_u32_u16=[list(struct.unpack_from('<IH',d,i)) for i in range(14,len(d)-2,6)])
                            controls[h]=control
                        control=controls[h];control['occurrences']+=1
                        if state!=control['state_id']:
                            state=control['state_id'];transitions.append({'state_id':state,'next_data_index':idx,'byte_offset':start})
                    else:
                        h=d.hex()
                        if h not in other:other[h]={'key':key,'first_offset':start,'next_data_index':idx,'hex':h,'ascii':d[1:-2].decode('ascii',errors='replace'),'occurrences':0}
                        other[h]['occurrences']+=1
                    if idx and idx%1000000==0: print('PARSE',file_id,idx,'samples',flush=True)
                np.save(ROOT/f'bin_{file_id}_records.npy',np.frombuffer(records,dtype='u1').reshape(-1,37))
                np.save(ROOT/f'bin_{file_id}_offsets.npy',np.array(offsets))
                np.save(ROOT/f'bin_{file_id}_states.npy',np.array(states))
                meta.update(packet_counts=dict(counts),decode_failures=failures,trailing_bytes=len(parts[-1]),samples=idx,
                            controls=list(controls.values()),transitions=transitions,other_packets=list(other.values()),counter_gaps=gaps)
                print('BIN',file_id,zi.filename,'samples',idx,'kinds',dict(counts),'controls',len(controls),'gaps',len(gaps),flush=True)
            result['files'].append(meta)
            (ROOT/'independent_structure.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__': inspect()
