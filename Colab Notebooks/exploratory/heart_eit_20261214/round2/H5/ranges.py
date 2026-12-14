"""Delete each stimulus and all its reciprocal rows. No refitting."""
from collections import defaultdict
import numpy as np
from prepare import OUT,HERE,getdata,sample,rows,write
from evaluate import read_h5,rel
def main():
    win,dat,_=getdata()
    m={r['window_id']:r for r in win}
    out=[]
    groups=defaultdict(list)
    base={(r['window_id'],r['variant']):float(r['base_pct']) for r in rows(OUT/'base.csv')}
    for r in rows(OUT/'transfer.csv'):
        p,q=r['from_window'],r['to_window']
        i,j=r['from_variant'],r['to_variant']
        a,b=read_h5(p,i),read_h5(q,j)
        dy=sample(m[q],dat).mean(1)-sample(m[p],dat).mean(1)
        dv=b['V_pred']-a['V_pred']
        block=[]
        for k in range(16):
            keep=(a['drive0']!=k)&(a['sense0']!=k)
            assert keep.sum()==182 and np.array_equal(keep,keep[a['partner0']])
            block.append(rel(dv[keep],dy[keep]))
        out.append(dict(from_window=p,to_window=q,from_variant=i,to_variant=j,
                        **{f'without_{k}':v for k,v in enumerate(block)}))
        r['block_min']=min(block)
        r['block_max']=max(block)
        r['base_pct']=base[q,j]
        g=(r['series'],i,j,r['direct'])
        groups[g].append(r)
    write(OUT/'blocks.csv',out)
    summary=[]
    for (s,i,j,d),data in groups.items():
        rec=dict(series=s,from_variant=i,to_variant=j,direct=d,n=len(data),
                 better_zero=sum(float(r['error_pct'])<100 for r in data),
                 better_all_blocks=sum(r['block_max']<100 for r in data))
        for col in ('base_pct','error_pct','J_log_pct','J_heart_pct','J_fat_pct','WJ_log_pct',
                    'S_pct','J_rho_pct','floor_pct','halves_min','halves_max','omit_min','omit_max','block_min','block_max'):
            v=[float(r[col]) for r in data]
            rec[col+'_lo']=round(min(v),6)
            rec[col+'_hi']=round(max(v),6)
        summary.append(rec)
    write(HERE/'ranges.csv',summary)
if __name__=='__main__': main()
