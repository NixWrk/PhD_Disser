"""Оценка границ по медианному ЭКГ-комплексу и измеренные импедансы в этих границах."""
from inspect_ecg import load_records,HERE,ROOT,sha
from measure_boundaries import bounds,clean,stat
import json,math
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

SPAN=np.arange(-350,651);PHASE=np.linspace(0,1,200,endpoint=False)

def estimate(template,rr,qfrac=.05,qsg=11,ptsg=51):
 q=bounds(template,350,350+round(rr*1000),qsg,qfrac)
 t=bounds(template,350,350+round(rr*1000),ptsg,qfrac)
 t['QRS_onset_sample']=q['QRS_onset_sample'];t['QRS_onset_relative_s']=q['QRS_onset_relative_s']
 t['QT_s']=(t['T_end_sample']-t['QRS_onset_sample'])/1000
 for key in ['qrs_threshold_mV','noise_PR_mV','QRS_baseline_mV','R_amplitude_mV']:t[key]=q[key]
 t['reasons']=[x for x in t['reasons'] if x!='QRS_onset_not_found']+([x for x in q['reasons'] if x=='QRS_onset_not_found'])
 return t

def endpoints(r,peaks,nexts,offsets):
 prefix='pulse_' if r['code']=='У1' else 'bei_pulse_band_';result={}
 for role,ch in [('ttrkg',r['ttrkg_channel']),('lateral',r['lateral_channel'])]:
  pulse=r['arrays'][prefix+str(ch)];samples=[]
  for left,right in zip(peaks,nexts):
   center=np.median(np.interp(left+PHASE*(right-left),np.arange(left,right+1),pulse[left:right+1]))
   at={name:float(np.interp(left+dt*1000,np.arange(len(pulse)),pulse)-center) for name,dt in offsets.items()}
   at['R']=float(pulse[left]-center);samples.append(at)
  ref=float(np.median([a['R'] for a in samples]))
  d={name:float(np.median([a[name] for a in samples])-ref) for name in offsets}
  result[role]=dict(channel=ch,deltaZ_ohm=d,centered_R_median_ohm=ref,per_cycle_centered=samples)
 return result

def main():
 records=load_records();out=[];fig,axs=plt.subplots(2,2,figsize=(13,9));qfig,qaxs=plt.subplots(2,2,figsize=(12,7))
 for r,ax,qax in zip(records,axs.ravel(),qaxs.ravel()):
  cycles=r['signal']['lateral']['cycles'];peaks=np.array([int(c['start_sample']) for c in cycles]);nexts=np.array([int(c['stop_sample']) for c in cycles])
  rrvals=(nexts-peaks)/1000;rr=float(np.median(rrvals));sign=1 if np.median(r['filtered'][peaks])>0 else -1
  f=sign*r['filtered'];refinements=[int(np.argmax(f[p-10:p+11]))-10 for p in peaks]
  assert max(abs(np.array(refinements)))<=1,refinements
  beats=np.array([f[p+SPAN] for p in peaks]);base=np.median(beats[:,(SPAN>=-90)&(SPAN<=-60)],axis=1);beats-=base[:,None]
  med=np.median(beats,axis=0);a=estimate(med,rr);assert not a['reasons'],(r['code'],r['record_id'],a)
  offsets={'QRS_onset':a['QRS_onset_relative_s'],'T_end':a['T_end_relative_s'],'R_peak':0.0}
  channels=endpoints(r,peaks,nexts,offsets)
  # Никакие величины УО или КТ не используются при выборе алгоритма и границ.
  rng=np.random.default_rng(20261109);bs=[];bs_failures=[]
  for k in range(400):
   ix=rng.integers(0,len(beats),len(beats));b=estimate(np.median(beats[ix],axis=0),float(np.median(rrvals[ix])))
   if not b['reasons']:bs.append({key:b[key] for key in ['QRS_onset_relative_s','T_end_relative_s','PRpeak_s','QT_s']})
   else:bs_failures.append({'replicate':k,'reasons':b['reasons'],'cycle_indices':ix.tolist()})
  robust={key:dict(q10=float(np.quantile([b[key] for b in bs],.1)),q90=float(np.quantile([b[key] for b in bs],.9))) for key in bs[0]}
  sensitivity=[]
  for qfr in [.025,.05,.1]:
   for ptsg in [31,51,71]:
    b=estimate(med,rr,qfr,11,ptsg)
    if b['reasons']:continue
    times={'QRS_onset':b['QRS_onset_relative_s'],'T_end':b['T_end_relative_s'],'R_peak':0.0}
    sensitivity.append(dict(qrs_threshold_fraction=qfr,pt_smoothing_ms=ptsg,
     QRS_onset_relative_s=times['QRS_onset'],T_end_relative_s=times['T_end'],QT_s=b['QT_s'],PRpeak_s=b['PRpeak_s'],
     channels=endpoints(r,peaks,nexts,times)))
  num=r['record_id'].split('-')[-1]
  record=dict(participant_code=r['code'],record_number=num,size_mm=r['size_mm'],ecg_channel=r['ecg_channel'],
   n_cycles=len(cycles),fs_hz=1000,window_s=r['window_s'],polarity_multiplier=sign,
   source_sha256=r['source_sha256'],source_cache_sha256=r['cache_sha256'],
   R_samples=peaks.tolist(),next_R_samples=nexts.tolist(),R_refinement_displacements_samples=refinements,
   RR_s=rr,RR_distribution=stat(rrvals),QRS_onset_relative_s=offsets['QRS_onset'],T_end_relative_s=offsets['T_end'],
   Ts_QT_s=a['QT_s'],Ts_RTend_s=a['RTend_s'],TPR_peak_s=a['PRpeak_s'],
   P_peak_relative_s=-a['PRpeak_s'],QRS_onset_fraction_of_median_RR=offsets['QRS_onset']/rr,
   T_end_fraction_of_median_RR=offsets['T_end']/rr,
   channels=channels,bootstrap_valid=len(bs),bootstrap_attempted=400,bootstrap_interdecile=robust,bootstrap_failures=bs_failures,
   landmark_diagnostics=a,
   algorithm_sensitivity=sensitivity,mechanical_ejection_measured=False,expert_accepted=False,
   annotation_status='algorithmic_visual_QC_median_template')
  out.append(record)
  for beat in beats:ax.plot(SPAN,beat,lw=.5,color='#94a3b8',alpha=.35)
  smooth=savgol_filter(med,51,3);ax.plot(SPAN,med,color='#334155',lw=1,label='Медианный комплекс')
  ax.plot(SPAN,smooth,color='black',lw=1.3,label='Сглаживание P и T')
  for dt,label,color in [(offsets['QRS_onset'],'Пороговое начало QRS','#c2410c'),(-a['PRpeak_s'],'Пик P','#15803d'),(0,'R','#be123c'),(offsets['T_end'],'Конец T','#1d4ed8')]:
   ax.axvline(dt*1000,color=color,lw=1.1,label=f'{label}: {dt*1000:.1f} мс')
  ti=a['T_tangent_sample']-350;te=offsets['T_end']*1000
  tangent_x=np.array([ti-25,te+15]);tangent_y=smooth[a['T_tangent_sample']]+(tangent_x-ti)/1000*a['T_slope_mV_s']
  ax.plot(tangent_x,tangent_y,'--',color='#1d4ed8',lw=1)
  tp=a['T_baseline_mV']
  ax.axhline(tp,lw=.8,color='#64748b',ls=':',label='Уровень TP')
  ax.axvspan(450,min(550,rr*1000-220),color='#a5b4fc',alpha=.18)
  ax.set_xlim(-310,550);ax.set_ylim(min(np.quantile(beats,.01)-.02,-.05),np.max(med)+.03)
  ax.set_title(f"{r['code']}, запись {num}, {r['size_mm']} мм; n = {len(cycles)}")
  ax.set_xlabel('Время относительно R, мс');ax.set_ylabel('ЭКГ, мВ');ax.grid(alpha=.2);ax.legend(fontsize=7.5,loc='upper right')
  np.savez_compressed(HERE/'exploratory'/f'template_{r["code"]}_{num}.npz',time_relative_ms=SPAN,ecg_cycles_mV=beats,median_ecg_mV=med,smoothed_PT_mV=smooth)
  qax.plot(SPAN,med,color='#334155',label='Медианный QRS');qax.plot(SPAN,savgol_filter(med,11,3),color='#0f766e',label='Сглаживание 11 мс')
  qax.axhline(a['QRS_baseline_mV']+a['qrs_threshold_mV'],ls=':',color='#c2410c');qax.axhline(a['QRS_baseline_mV']-a['qrs_threshold_mV'],ls=':',color='#c2410c',label='Порог ±max(5 % R, 3σ)')
  qax.axvline(offsets['QRS_onset']*1000,color='#c2410c',label='Выбранный переход')
  qax.axvspan(-90,-60,color='#cbd5e1',alpha=.3);qax.set_xlim(-100,40)
  qax.set_title(f"{r['code']}, запись {num}");qax.set_xlabel('Время относительно R, мс');qax.set_ylabel('ЭКГ, мВ');qax.grid(alpha=.2);qax.legend(fontsize=7)
  print(r['code'],num,'n',len(cycles),'QT',a['QT_s'],'PR',a['PRpeak_s'],'Q',offsets['QRS_onset'],'T',offsets['T_end'],'bootstrap',len(bs),robust)
 fig.tight_layout();fig.savefig(HERE/'ecg_template_boundaries.png',dpi=170);plt.close(fig)
 qfig.tight_layout();qfig.savefig(HERE/'ecg_QRS_threshold_review.png',dpi=160);plt.close(qfig)
 subj=[]
 for code in ['У1','У2']:
  rs=[r for r in out if r['participant_code']==code];primary=rs[0]
  endpoints_order=['QRS_onset','T_end']
  subj.append(dict(participant_code=code,record_number=primary['record_number'],
   endpoint_names=endpoints_order,deltaZT_ohm=[primary['channels']['ttrkg']['deltaZ_ohm'][e] for e in endpoints_order],
   deltaZb_ohm=[[r['channels']['lateral']['deltaZ_ohm'][e] for r in rs] for e in endpoints_order],
   RR_s=primary['RR_s'],Ts_s=primary['Ts_QT_s'],TPR_s=primary['TPR_peak_s'],
   R_to_T_end_s=primary['Ts_RTend_s'],record_order=[r['record_number'] for r in rs],
   boundary_source='record-specific ECG median template; negative onset relative to R; actual sample interpolation',
   sequential_record_reproducibility_assumed=True,mechanical_systole_measured=False))
 result=dict(schema='ecg_endpoint_inputs_v1',status='algorithmic_visual_QC',
  method=dict(reference='existing QRS extrema, visually reviewed and refined within ±10 samples; sign change only ECG display/analysis',
   ensemble='same complete retained cycles; time alignment to R without RR scaling; subtract each ECG PR-segment median before median ensemble',
   ecg_filter='50/100/150 Hz notch Q30 and Butterworth4 0.5–40 Hz, zero-phase; unchanged canonical code',
   qrs='Savitzky–Golay11ms degree3; baseline -90..-60ms; first 6ms run >max(5%R,3 robustSD) within -80..-5ms',
   p='Savitzky–Golay51ms degree3; maximum in -300..-80ms',
   t='same51ms smoothing; peak120..450ms; steepest descending tangent in next160ms intersects TP median450..550ms',
   impedance='existing0.7–12Hz pulse; per-cycle median centered on200 original RR samples; median endpoint minus median R; real record-specific ECG offsets in seconds',
   selection_uses_CT_or_SV=False,PR_definition='P_peak to R_peak, not clinical PR onset-onset',
   QT_interpretation='electrical systole; mechanical ejection boundaries are not measured',
   bootstrap='400 resamples of whole cycles with replacement, seed20261109; q10–q90 is conditional annotation variability, not total physiological uncertainty'),
  subjects=subj,records=out)
 dest=HERE.parent/'ecg_endpoint_inputs.json';dest.write_text(json.dumps(clean(result),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
 print(dest)

if __name__=='__main__':main()
