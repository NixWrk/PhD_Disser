"""Audit on local research files. Use python -B check_transfer.py <archive.zip> from the project root.
The source archive, private CT and waveform products stay in place. Only group statistics are exported.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np
from scipy import signal

sys.dont_write_bytecode = True
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
archive = args.archive
base = Path("Colab Notebooks/exploratory/posterior_lv_20261209").resolve()
sys.path.insert(0, str(base/"direction_error"))
from phase_direction import phase
from ecg_timing import rec
from phase_clocks import sample_impedance_phases
assert rec.FS == 1000 and rec.sha(archive) == rec.ARCHIVE_SHA256
out = args.output.resolve()
out.mkdir(parents=True,exist_ok=True)
if any(out.iterdir()):
    raise ValueError("Choose a new, empty output directory")

# Use original CT volumes, recompute coefficient and inverse without importing a prediction.
train, test = phase.load_ct()
lv, heart, rr, f = np.array([[r[k] for r in train+test] for k in (
    'LV_volume_mL','whole_heart_volume_mL','rr_interval_ms','phase_percent')])
lv -= lv[0]
heart -= heart[0]
f /= 100
assert len(train) == 9 and len(test) == 3
beta = np.dot(heart[:9],lv[:9])/np.dot(heart[:9],heart[:9])
assert abs(beta-phase.fit_map(train).slope)<1e-12
check_at = np.array([0,9,10,11])
truth = lv[9:]
group = {(s.posture,s.size):s for s in phase.november_signals()}
windows = {r["record_id"]:r for r in phase.table(phase.BACK/"ttrkg_transfer/paired_arm_waves.csv")
           if r["window"]=="inspiration_candidate"}
audit = {}
for r in rec.load_csv(phase.BACK/"ecg_assignment_20261119.csv"):
    if r["row_type"] == "record":
        audit.setdefault(rec.condition(r), {})[int(r["channel"])] = r
probes = phase.table(base/'range10_probes.csv')
frozen = {(r['set_id'],r['clock']):r for r in phase.table(base/'direction_error/clock_lv_errors.csv')}

def curve(name):
    rows = sorted((float(r['factor']),float(r['represented_ml']),float(r['Z_ohm'])) for r in probes
                  if r['set_id']==name and r['role']=='curve' and r['q']=='4096')
    factor,x,y = np.array(rows).T
    np.testing.assert_array_equal(factor,[.9,.95,.975,1,1.025,1.05,1.1])
    y = (y-y[3])*1000
    x = x-x[3]
    assert np.all(np.diff(x)>0) and (np.all(np.diff(y)<0) or np.all(np.diff(y)>0))
    assert np.all((heart >= x.min()) & (heart <= x.max()))
    idx = np.argsort(y)
    return y[idx],x[idx]

def rms(errors):
    return np.sqrt(np.mean(errors**2,axis=-1))

def stats(a):
    return (np.min(a),np.median(a),np.max(a)) if len(a) else (None,None,None)

def check(samples, y, x, label):
    def invert(z):
        return beta*np.interp(z[...,1:]-z[...,0:1],y,x,left=np.nan,right=np.nan)
    pooled = invert(np.median(samples,axis=0))
    beats = invert(samples)
    good = np.isfinite(beats).all(axis=1)
    per_beat = rms(beats[good]-truth)
    lo,med,hi = stats(per_beat)
    jack = np.array([invert(np.median(np.delete(samples,i,axis=0),axis=0)) for i in range(len(samples))])
    valid = np.isfinite(jack).all(axis=1)
    jlo,_,jhi = stats(rms(jack[valid]-truth))
    n = np.isfinite(pooled).sum()
    return dict(**label, n_beats=len(samples),median_roots=n,
        median_rmse_ml=rms(pooled-truth) if n==3 else None,
        median_two_directions=int(np.all(np.diff(pooled)<0)) if n==3 else None,
        n_complete_beats=good.sum(), n_both_correct_directions=np.all(np.diff(beats[good],axis=1)<0,axis=1).sum(),
        beat_rmse_min_ml=lo,beat_rmse_median_ml=med,beat_rmse_max_ml=hi,
        jackknife_complete=valid.sum(),jackknife_min_ml=jlo,jackknife_max_ml=jhi)

def export(name, data):
    with (out/name).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=data[0].keys(),lineterminator='\n')
        writer.writeheader()
        for row in data:
            writer.writerow({k:format(v,'.9g') if isinstance(v,(float,np.floating)) else v for k,v in row.items()})

results,spans = [],[]
seen=set()
bands={'primary':(.7,12),'low05':(.5,12),'low10':(1.,12),'high20':(.7,20)}
for key,data in rec.iter_exports(archive):
    participant,pose,pair,size=key
    if participant!='U1' or pair!='back_arm' or (pose,size) not in group:
        continue
    sig=group[pose,size]
    w=windows[sig.record]
    assert (pose,size) not in seen and w["arm_channel"]=='BEI2'
    seen.add((pose,size))
    pairs,qc=rec.timing(data,key,audit)
    pairs=pairs[(pairs[:,0]>=1000*float(w["start_s"])) & (pairs[:,1]<1000*float(w["stop_s"]))]
    assert rec.cycle_hash(pairs)==w['cycle_set_sha256'] and len(pairs)==sig.n
    for band,limits in bands.items():
        raw=rec.centred(data[:,4])
        sos=signal.butter(4,limits,btype='bandpass',fs=1000,output='sos')
        arm=signal.sosfiltfilt(sos, raw-np.median(raw),padlen=min(5000,len(raw)-1))
        if band=='primary':
            np.testing.assert_allclose(np.median(rec.stack(arm,pairs),axis=0),sig.arm,rtol=0,atol=1e-8)
        for state in ('h1p5','ref'):
            case=pose+'_'+state
            y,x=curve(case)
            if band=='primary':
                zct=sig.arm[np.rint(f*200).astype(int)]
                delta=zct[1:]-zct[0]
                pred=beta*np.interp(delta,y,x,left=np.nan,right=np.nan)
                ok=np.isfinite(pred)
                initial=ok[:8]
                exp=lv[1:9][initial]
                est=pred[:8][initial]
                # Check the first RR separately. Its volumes were used to set beta.
                spans.append(dict(set_id=case,back_mm=size,span_FEM_mohm=np.ptp(y),
                    span_9_sampled_mohm=np.ptp(zct[:9]),span_12_sampled_mohm=np.ptp(zct),
                    span_full_wave_mohm=np.ptp(sig.arm),first_rr_feasible_of_8=initial.sum(),
                    first_rr_same_sign_of_feasible=(np.sign(est)==np.sign(exp)).sum(),
                    first_rr_partial_rmse_ml=rms(est-exp) if len(est) else None,
                    roots_including_test_of_11=ok.sum(),first_rr_true_H_min_ml=heart[:9].min(),
                    first_rr_true_H_max_ml=heart[:9].max(),FEM_H_min_ml=x.min(),FEM_H_max_ml=x.max()))
            for clock in ('percent_rr','ms_from_qrs'):
                _,z=sample_impedance_phases(arm,pairs,1000,f[check_at],rr[check_at],clock)
                row=check(z*1000,y,x,dict(set_id=case,back_mm=size,filter_variant=band,clock=clock))
                if band=='primary' and size==100:
                    frozen_row=frozen[case,clock]
                    assert row['median_roots']==int(frozen_row['n_feasible'])
                    if row['median_roots']==3:
                        assert abs(row['median_rmse_ml']-float(frozen_row['within_range_10pct_rmse_ml']))<1e-8
                results.append(row)
assert seen==set(group) and len(results)==96 and len(spans)==12
export('transfer.csv',results)
export('span.csv',spans)
print('Verified',len(seen),'recordings,',sum(s.n for s in group.values()),'beats, beta',beta)
print('CT geometry at the three check frames, RMSE (mL)',rms(beta*heart[9:]-truth))
for name in ('transfer.csv','span.csv'):
    print(name,hashlib.sha256((out/name).read_bytes()).hexdigest())

# Additional diagnostics using the same fitted parameters and the same raw export.
from phase_offsets import observe, OFFSETS, KERNELS
from pulse_20261119 import analyze_pulse

def diagnostic(series,sim):
    u=sim-np.mean(sim)
    v=series-np.mean(series)
    a=np.dot(u,v)/np.dot(u,u)
    r=np.corrcoef(u,v)[0,1]
    return a, r, rms(v-a*u), np.sum(np.diff(series)*np.diff(sim)>0)

sweep,summary=[],[]
plot_points={}
for (pose,size),sig in group.items():
    for state in ('h1p5','ref'):
        case=pose+'_'+state
        y,x=curve(case)
        j=np.argsort(x)
        sim=np.interp(heart,x[j],y[j])
        obs=sig.arm[np.rint(f*200).astype(int)]
        a,r,err,signs=diagnostic(obs[:9],sim[:9])
        if size==100 and state=='h1p5':
            plot_points[pose]=(obs-obs[0],sim)
        summary.append(dict(set_id=case,back_mm=size,first_rr_signs_of_eight=signs,
            r=r,signed_scale=a,rmse_after_affine_mohm=err,rmse_after_free_offset_and_positive_gain_mohm=rms(
                (obs[:9]-obs[:9].mean())-max(0,a)*(sim[:9]-sim[:9].mean())),
            constant_rmse_mohm=np.std(obs[:9]),span_lower_bound_max_error_mohm=max(0,(np.ptp(obs[:9])-np.ptp(y))/2)))
        for kernel in KERNELS:
            for offset in OFFSETS:
                z=observe(sig.arm,train,offset,kernel)
                a,r,err,signs=diagnostic(z,sim[:9])
                sweep.append(dict(set_id=case,back_mm=size,kernel=kernel,phase_shift_pct=offset,
                    first_rr_signs_of_eight=signs,r=r,signed_scale=a,rmse_after_affine_mohm=err,
                    span_mohm=np.ptp(z),span_ratio_to_FEM=np.ptp(z)/np.ptp(y)))
export('gain.csv',summary)
export('offsets.csv',sweep)

# Compare the two error terms, a previous CT mask and a no-signal benchmark.
alt={r['phase_id']:float(r['volume_ml']) for r in phase.table(base/'direction_error/ct_alternatives.csv')
     if r['region']=='LV' and r['method']=='TS_v1_LV'}
alternative=np.array([alt[r['phase_id']]-alt[train[0]['phase_id']] for r in test])
decomp=[]
for (case,clock),r in frozen.items():
    if r['n_feasible']!='3':
        continue
    dl=np.array([float(r['bounded_lv_'+str(p)+'_ml']) for p in (1,11,21)])
    mapping=beta*heart[9:]-truth
    electrical=dl-beta*heart[9:]
    np.testing.assert_allclose(rms(mapping+electrical),float(r['within_range_10pct_rmse_ml']),rtol=0,atol=1e-8)
    decomp.append(dict(set_id=case,clock=clock,model_error_in_lv_ml=rms(electrical),map_error_ml=rms(mapping),
                       twice_mean_product_ml2=2*np.mean(electrical*mapping),
                       total_rmse_ml=rms(dl-truth),alt_rmse_ml=rms(dl-alternative),
                       predicted_drop_ml=dl[0]-dl[2],ct_drop_ml=truth[0]-truth[2],
                       alternative_drop_ml=alternative[0]-alternative[2]))
export('decomposition.csv',decomp)
print('Benchmarks, no change and periodic linear CT interpolation using RR1 only, mL:',
      rms(truth),rms(np.interp(f[9:],f[:9],lv[:9],period=1.)-truth))

# Same-sign resistivity perturbations imply a weighted mean of sensitivity ratios.
ratios=[]
weights=phase.table(base/'lead_weights.csv')
for r in phase.table(base/'direction_error/forward_residuals.csv'):
    if (r['from_pct'],r['to_pct'])!=('11','21'):
        continue
    name=r['set_id']
    fields={t['lead']:t for t in weights if t['set_id']==name and t['geometry']=='STL'}
    deriv=np.array([[float(fields[k]['j_'+t+'_ohm']) for t in ('soft','lung','bone','heart','fat')]
                    for k in ('arm','rear_100')])
    assert np.all(deriv>0)
    ratio=deriv[0]/deriv[1]
    u,v=[float(r[x+'_residual_mohm']) for x in ('arm','posterior')]
    ratios.append(dict(set_id=name,arm_residual_mohm=u,back_residual_mohm=v,
        target_ratio=u/v,minimum_j_ratio=ratio.min(),maximum_j_ratio=ratio.max(),
        inside_cone=ratio.min()<=u/v<=ratio.max()))
export('ratios.csv',ratios)

# Direct baseline consistency between simultaneously recorded leads.
levels=phase.table(phase.BACK/'pulse_levels_20261119.csv')
dc=[]
for s in phase.table(base/'matched_sensitivity.csv'):
    if s['matches_ref_0p03_ohm']!='True':
        continue
    entry,=[t for t in levels if (t['participant'],t['posture'],t['pair'],t['size_mm'],t['window'])==
            ('U1',s['posture'],'back_arm','100','inspiration_candidate')]
    obs_arm,obs_back=float(entry['ch2_median_Z_ohm']),float(entry['ch1_median_Z_ohm'])
    model_arm,model_back=float(s['arm_z0_ohm']),float(s['rear_100_z0_ohm'])
    dc.append(dict(set_id=s['set_id'],obs_arm_ohm=obs_arm,obs_back_ohm=obs_back,model_arm_ohm=model_arm,
                   model_back_ohm=model_back,arm_error_pct=100*(model_arm/obs_arm-1),
                   obs_ratio=obs_arm/obs_back,model_ratio=model_arm/model_back,
                   arm_sensitivity_mohm_per_ml=s['kv_mohm_per_ml']))
assert len(dc)==8
export('baseline.csv',dc)
qc_rows=[]
for key,data in rec.iter_exports(archive):
    participant,pose,pair,size=key
    if (participant,pair,size)!=('U1','back_arm',100):
        continue
    w=windows[group[pose,size].record]
    interval=(float(w['start_s']),float(w['stop_s']))
    result=analyze_pulse(np.arange(len(data))/1000,data[:,2],data[:,3],data[:,4],
                         interval_s=interval,return_cycles=True)
    in_window=sum('outside_interval' not in c['timing_reasons'] for c in result['cycles'])
    qc=result['qc']
    qc_rows.append(dict(posture=pose,candidate_all=qc['n_candidate_cycles'],candidate_window=in_window,
                        n_common=qc['n_common_cycles'],fraction_saved=qc['common_fraction'],
                        fraction_within=qc['n_common_cycles']/in_window,
                        warning='less_than_half_candidate_cycles_common' in qc['warnings']))
export('qc.csv',qc_rows)

# Diagnostics of the model on the actual 9 + 3 CT instants, without vertical scaling.
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                     'text.color':'#122e44','xtick.color':'#365366','ytick.color':'#365366'})
fig,axes=plt.subplots(2,2,figsize=(11.9,6.45),gridspec_kw={'width_ratios':[2.15,1]})
fig.subplots_adjust(left=.097,right=.982,top=.75,bottom=.18,wspace=.10,hspace=.22)
fig.text(.032,.93,'ТТРКГ У1 и расчёт по изменению объёма сердца',fontsize=18,weight='bold')
fig.text(.032,.876,'Заднее отведение 100 мм  ·  ρ сердца 1,50 Ом·м  ·  отсчёт от 14 % первого R–R',fontsize=11)
fig.text(.098,.78,'Первый интервал R–R   /   9 фаз',weight='bold',fontsize=11)
fig.text(.719,.78,'Второй R–R   /   3 фазы',weight='bold',fontsize=11)
for row,pose in enumerate(('seated','lying')):
    z,sim=plot_points[pose]
    for col,ix in enumerate((slice(None,9),slice(9,None))):
        ax=axes[row,col]
        x=np.rint(f[ix]*100)
        ax.axhline(0,color='#9bb2bf',lw=1)
        ax.plot(x,z[ix],'-o',color='#006890',lw=2.3,ms=5,label='Измеренная ТТРКГ')
        ax.plot(x,sim[ix],'--s',color='#be4a14',lw=2.1,ms=4.5,label='Расчёт FEM по объёму сердца на КТ')
        ax.grid(axis='y',color='#dfebf0',lw=.8)
        ax.set_ylim(-137,36)
        ax.set_yticks([-120,-90,-60,-30,0,30])
        ax.set_xticks(x)
        ax.margins(x=.04)
        ax.tick_params(length=0,pad=5)
        if col:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(('Сидя' if not row else 'Лёжа')+'   ·   ΔZ, мОм',weight='bold',color='#122e44',labelpad=9)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.992,.966),frameon=False,
           fontsize=10)
fig.text(.098,.088,'Фаза, % R–R',weight='bold')
fig.text(.098,.038,'КТ и электрические сигналы получены в разных сеансах. Линии соединяют имеющиеся точки для сравнения.',fontsize=10,color='#365366')
fig.savefig(out/'comparison.png',dpi=165,facecolor='white')
plt.close(fig)
