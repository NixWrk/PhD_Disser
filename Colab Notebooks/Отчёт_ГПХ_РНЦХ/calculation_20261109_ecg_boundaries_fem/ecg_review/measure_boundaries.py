"""Детерминированная разметка P/QRS/T; электрический QT не приравнивается LVET."""
from inspect_ecg import load_records,HERE,ROOT,sha
import os,json,csv,math
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

OUT=HERE/'exploratory';OUT.mkdir(exist_ok=True)
FS=1000
PARAMS=dict(smoothing_ms=31,smoothing_polynomial=3,qrs_search_ms=[-80,-5],
 qrs_baseline_ms=[-90,-60],qrs_relative_threshold=.05,qrs_min_run_ms=6,
 p_search_ms=[-300,-80],p_sign='same_as_oriented_R',t_search_ms=[120,450],
 t_descending_search_after_peak_ms=160,tp_baseline_ms=[450,550],
 ecg_filter='existing 50/100/150 Hz notch Q30, Butterworth4 0.5–40 Hz, forward/backward',
 declaration='electrical_QRS_onset_to_T_end_not_measured_mechanical_ejection')

def median(a):return float(np.median(a))
def mad(a):return float(1.4826*np.median(abs(a-np.median(a))))
def bounds(x,r,next_r,sg_ms=31,qfrac=.05):
 smooth=savgol_filter(x,sg_ms,3);rr=(next_r-r)/FS
 base=median(smooth[r-90:r-59]);amp=float(np.max(smooth[r-15:r+16])-base)
 noise=mad(smooth[r-90:r-59]);qth=max(qfrac*amp,3*noise)
 dev=np.abs(smooth-base);over=dev[r-80:r-4]>qth
 # Первое устойчивое отклонение в окне непосредственно перед R.
 runs=np.convolve(over.astype(int),np.ones(6,dtype=int),'valid')
 q_candidates=np.flatnonzero(runs==6)
 onset=float(r-80+int(q_candidates[0])) if len(q_candidates) else math.nan
 p=r-300+int(np.argmax(smooth[r-300:r-79]));pamp=float(smooth[p]-base)
 tp0=r+450;tp1=min(r+550,next_r-220)
 if tp1<=tp0:tp0=r+400;tp1=min(r+500,next_r-200)
 tbase=median(smooth[tp0:tp1]);t=r+120+int(np.argmax(smooth[r+120:min(r+450,next_r-220)]))
 derivative=np.gradient(smooth)*FS
 right=min(t+160,r+500,next_r-180)
 slope_i=t+int(np.argmin(derivative[t:right]));slope=float(derivative[slope_i])
 tend=float(slope_i+(tbase-smooth[slope_i])/slope*FS) if slope<0 else math.nan
 reasons=[]
 if not (r-80<=onset<r):reasons.append('QRS_onset_not_found')
 if not (r-300<p<r-80):reasons.append('P_at_search_boundary')
 if pamp<=max(3*noise,.02*amp):reasons.append('weak_P')
 if not (t<tend<min(r+500,next_r-180)):reasons.append('T_end_outside_local_domain')
 if float(smooth[t]-tbase)<max(3*noise,.03*amp):reasons.append('weak_T')
 return dict(R_sample=int(r),next_R_sample=int(next_r),RR_s=rr,
  P_peak_sample=int(p),QRS_onset_sample=onset,T_peak_sample=int(t),
  T_tangent_sample=int(slope_i),T_end_sample=tend,T_slope_mV_s=slope,
  PRpeak_s=(r-p)/FS,QT_s=(tend-onset)/FS,RTend_s=(tend-r)/FS,
  QRS_onset_relative_s=(onset-r)/FS,T_end_relative_s=(tend-r)/FS,
  qrs_threshold_mV=qth,noise_PR_mV=noise,R_amplitude_mV=amp,P_amplitude_mV=pamp,
  T_baseline_mV=tbase,QRS_baseline_mV=base,reasons=reasons)

def clean(obj):
 if isinstance(obj,(np.integer,np.floating)):return clean(obj.item())
 if isinstance(obj,float) and not math.isfinite(obj):return None
 if isinstance(obj,np.ndarray):return [clean(v) for v in obj.tolist()]
 if isinstance(obj,list):return [clean(v) for v in obj]
 if isinstance(obj,dict):return {k:clean(v) for k,v in obj.items()}
 return obj

def stat(vals):
 a=np.array(vals,dtype=float);return dict(median=float(np.median(a)),q25=float(np.quantile(a,.25)),q75=float(np.quantile(a,.75)),min=float(min(a)),max=float(max(a)))

def main():
 records=load_records();measured=[];electrical=[]
 fig,axes=plt.subplots(2,2,figsize=(13,9));rows=[]
 for r,ax in zip(records,axes.ravel()):
  code=r['code'];num=r['record_id'].split('-')[-1];raw=r['filtered'];peaks=np.array(r['candidate_QRS_samples'])
  sign=1 if median(raw[peaks])>0 else -1;f=raw*sign
  # Те же полные циклы и исходное окно, что в сохранённом пульсовом расчёте.
  cycles=r['signal']['lateral']['cycles'];oldstarts=[int(c['start_sample']) for c in cycles]
  annotations=[]
  for c in cycles:
   left=int(c['start_sample']);right=int(c['stop_sample'])
   a=bounds(f,left,right);a['retained']=not a['reasons'];annotations.append(a)
  valid=[a for a in annotations if a['retained']]
  assert len(valid)>=3,(code,num,'too few ECG cycles',annotations)
  spans=np.arange(-350,601);beatwaves=np.array([f[a['R_sample']+spans]-a['QRS_baseline_mV'] for a in valid])
  for wave in beatwaves:ax.plot(spans,wave,lw=.6,alpha=.23,color='#64748b')
  med=np.median(beatwaves,axis=0);smooth=savgol_filter(med,31,3);ax.plot(spans,smooth,lw=1.5,color='black',label='Медиана циклов')
  for key,label,color in [('P_peak_sample','P','#15803d'),('QRS_onset_sample','Начало QRS','#c2410c'),('R_sample','R','#be123c'),('T_end_sample','Конец T','#1d4ed8')]:
   t=median([a[key]-a['R_sample'] for a in valid]);ax.axvline(t,color=color,lw=1.1,label=f'{label}: {t:.1f} мс')
  ax.set_title(f'{code}, запись {num}; {r["size_mm"]} мм; циклов {len(valid)}/{len(cycles)}')
  ax.set_xlabel('Время относительно R, мс');ax.set_ylabel('ЭКГ, мВ');ax.grid(alpha=.2);ax.legend(fontsize=8)
  stats={key:stat([a[key] for a in valid]) for key in ['RR_s','PRpeak_s','QT_s','RTend_s','QRS_onset_relative_s','T_end_relative_s']}
  # Изменён только выбор реально измеренных времён. Центрирование и R-база
  # соответствуют прежнему ансамблю; сам импеданс не сглаживается повторно.
  prefix='pulse_' if code=='У1' else 'bei_pulse_band_';a0=r['arrays'];channel_values={}
  for role,ch in [('ttrkg',r['ttrkg_channel']),('lateral',r['lateral_channel'])]:
   pulse=a0[prefix+str(ch)];vals=[]
   for a in valid:
    left=a['R_sample'];right=a['next_R_sample']
    center=median(np.interp(np.linspace(left,right,200,endpoint=False),np.arange(left,right+1),pulse[left:right+1]))
    entry={k:float(np.interp(a[k],np.arange(len(pulse)),pulse)-center) for k in ['QRS_onset_sample','R_sample','T_end_sample']}
    entry['R_sample_index']=left;vals.append(entry)
   ref=median([v['R_sample'] for v in vals]);delta={key:median([v[key] for v in vals])-ref for key in ['QRS_onset_sample','T_end_sample']}
   channel_values[role]=dict(channel=ch,median_centered_R_ohm=ref,endpoint_deltaZ_ohm=delta,per_cycle_centered_values=vals)
  # Чувствительность разметки к порогу QRS и сглаживанию T/P, без изменения FEM.
  perturb=[]
  for sg in [21,31,41]:
   for qfr in [.025,.05,.1]:
    vv=[bounds(f,a['R_sample'],a['next_R_sample'],sg,qfr) for a in valid]
    vv=[a for a in vv if not a['reasons']]
    if vv:perturb.append(dict(smoothing_ms=sg,qrs_relative_threshold=qfr,n=len(vv),QT_s=median([a['QT_s'] for a in vv]),PRpeak_s=median([a['PRpeak_s'] for a in vv]),QRS_onset_relative_s=median([a['QRS_onset_relative_s'] for a in vv]),T_end_relative_s=median([a['T_end_relative_s'] for a in vv])))
  rec=dict(participant_code=code,record_number=num,size_mm=r['size_mm'],ecg_channel=r['ecg_channel'],
   polarity_display_multiplier=sign,window_s=r['window_s'],fs_hz=FS,source_sha256=r['source_sha256'],
   previous_QRS_extrema_reused=True,expert_clinical_annotation_accepted=False,mechanical_ejection_measured=False,
   n_previous_cycles=len(cycles),n_ECG_retained=len(valid),timing=stats,cycles=annotations,channel_values=channel_values,algorithm_sensitivity=perturb)
  measured.append(rec)
  for a in annotations:rows.append(dict(participant=code,record=num,**a))
  # Каждое включённое и исключённое сокращение доступно для визуальной проверки.
  ncols=4;nrows=math.ceil(len(annotations)/ncols);ff,aa=plt.subplots(nrows,ncols,figsize=(14,2.6*nrows),squeeze=False)
  for bx,a in zip(aa.ravel(),annotations):
   xx=np.arange(a['R_sample']-320,a['R_sample']+550);bx.plot((xx-a['R_sample'])/FS,f[xx],lw=.7,color='black')
   bx.plot((xx-a['R_sample'])/FS,savgol_filter(f,31,3)[xx],lw=1,color='#64748b')
   for key,col in [('P_peak_sample','#15803d'),('QRS_onset_sample','#c2410c'),('T_end_sample','#1d4ed8')]:
    if math.isfinite(a[key]):bx.axvline((a[key]-a['R_sample'])/FS,color=col,lw=.8)
   bx.set_title(f"R={a['R_sample']/FS:.3f} с; QT={a['QT_s']*1000:.1f}; PR={a['PRpeak_s']*1000:.0f}"+(f"\n{a['reasons']}" if a['reasons'] else ''),fontsize=8);bx.grid(alpha=.2)
  for bx in aa.ravel()[len(annotations):]:bx.set_visible(False)
  ff.suptitle(f'{code}, {num}: P — зелёный, начало QRS — оранжевый, конец T — синий',fontsize=12);ff.tight_layout();ff.savefig(HERE/f'cycles_{code}_{num}.png',dpi=135);plt.close(ff)
  print(code,num,clean(stats),'excluded',[(a['R_sample'],a['reasons']) for a in annotations if not a['retained']])
 fig.tight_layout();fig.savefig(HERE/'ecg_boundaries_review.png',dpi=170);plt.close(fig)
 result=dict(schema='ecg_measured_boundaries_v1',status='awaiting_visual_QC',parameters=PARAMS,records=measured)
 (HERE/'ecg_measurements.json').write_text(json.dumps(clean(result),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
 with (HERE/'ecg_cycles.csv').open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

if __name__=='__main__':main()
