"""Read-only self tests on the exported summaries and synthetic data (no participant files)."""
from evaluate import adjacent_mapping, choose, scenario, GROUPS, H, error, relshape
from audit import csvrows
import numpy as np

def verify():
    idx=np.arange(208)
    mirror=adjacent_mapping(-1,0)
    assert np.array_equal(mirror[mirror],idx)
    assert np.array_equal(adjacent_mapping(1,-1)[adjacent_mapping(1,1)],idx)
    assert mirror[0]==14*13+12
    y=np.linspace(.01,.03,208)
    assert np.isclose(error(1.2*y,y),20) and relshape(1.2*y,y)<1e-10
    for g,grid in GROUPS.items():
        predictions={scenario(g,v,0):y*(i+1) for i,v in enumerate(grid)}
        assert choose(predictions,2*y,g)==grid[1]
    obs=csvrows(H/'signals.csv')
    assert [r['record'] for r in obs]==['A01','A02','A04','A05','A06','A08','B01','B02','B03','B04']
    assert all(r['belt']==('M' if r['record'][0]=='A' else 'L') for r in obs)
    qc=csvrows(H/'quality.csv')
    assert len(qc)==84 and all(r['valid']=='1' and r['max_components']=='1' for r in qc)
    full=csvrows(H/'all.csv')
    chosen=csvrows(H/'transfer.csv')
    assert len(full)==224 and len(chosen)==64
    for row in chosen:
        peers=[r for r in full if all(r[k]==row[k] for k in ('model','fit','factor')) and r['record']==row['fit']]
        best=min(peers,key=lambda r:float(r['residual_pct']))
        assert best['setting']==row['setting']
        assert np.isclose(float(row['ref_pct'])-float(row['residual_pct']),float(row['change_pp']))
    ctr=csvrows(H/'contrast.csv')
    assert len(ctr)==10
    for r in ctr:
        if r['cosine']:
            ratio=float(r['pred_pct'])/float(r['obs_pct'])
            assert np.isclose((float(r['difference_residual_pct'])/100)**2,
                              1+ratio**2-2*ratio*float(r['cosine']))
    assert len(csvrows(H/'contacts.csv'))==22
    assert len(csvrows(H/'previous.csv'))==8 and len(csvrows(H/'trim.csv'))==8
    for r in csvrows(H/'contacts.csv'):
        if r['variant']=='mixed':
            assert int(r['at_limits'])==16 and 0<float(r['change_pp'])<.8
    for r in ctr:
        if r['model']=='A2':
            assert float(r['opposite_pct'])>float(r['freeze_pct'])>float(r['protocol_pct'])
    for r in chosen:
        if r['model']=='A2' and r['factor']=='arc':
            assert (float(r['change_pp'])>0)==(r['record']==r['fit'])
    print('H5: control checks passed')

if __name__=='__main__': verify()
