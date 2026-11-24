"""Два основных медианных комплекса для печатного описания границ."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
a=json.loads((HERE.parent/'ecg_endpoint_inputs.json').read_text(encoding='utf8'))
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9})
fig,axs=plt.subplots(2,1,figsize=(6.5,6.3),layout='constrained')
for ax,code,num in zip(axs,['У1','У2'],['001','003']):
 r=next(x for x in a['records'] if x['participant_code']==code and x['record_number']==num)
 z=np.load(HERE/'exploratory'/f'template_{code}_{num}.npz');t=z['time_relative_ms'];med=z['median_ecg_mV'];sm=z['smoothed_PT_mV']
 for beat in z['ecg_cycles_mV']:ax.plot(t,beat,color='#cbd5e1',lw=.5,alpha=.5)
 ax.plot(t,med,color='#111827',lw=1.1,label='Медиана');ax.plot(t,sm,color='#0f766e',lw=1,label='Сглаживание P/T')
 for dt,label,c in [(r['P_peak_relative_s'],'P','#15803d'),(r['QRS_onset_relative_s'],'QRS','#c2410c'),(r['T_end_relative_s'],'Конец T','#1d4ed8')]:
  align='right' if code=='У2' and label=='P' else ('left' if code=='У2' and label=='QRS' else 'center')
  ax.axvline(dt*1000,color=c,lw=.9);ax.text(dt*1000,1.02,f'{label}\n{dt*1000:.1f} мс'.replace('.',','),transform=ax.get_xaxis_transform(),ha=align,va='bottom',fontsize=8,color=c)
 d=r['landmark_diagnostics'];ti=d['T_tangent_sample']-350;te=r['T_end_relative_s']*1000
 tx=np.array([ti-20,te+30]);ty=sm[d['T_tangent_sample']]+(tx-ti)*d['T_slope_mV_s']/1000
 ax.plot(tx,ty,'--',color='#1d4ed8',lw=1);ax.axhline(d['T_baseline_mV'],color='#64748b',ls=':',lw=.8);ax.axvspan(450,550,color='#c7d2fe',alpha=.3)
 ax.set_xlim(-310,550);ax.set_ylim(min(np.quantile(z['ecg_cycles_mV'],.005)-.01,-.03),max(med)*1.06)
 ax.set_xlabel('Время относительно пика R, мс');ax.set_ylabel('ЭКГ, мВ');ax.set_title(f'{code}, запись {num}; циклов: {r["n_cycles"]}',loc='left',pad=35)
 ax.grid(alpha=.2);ax.legend(fontsize=8,loc='upper right')
fig.savefig(HERE/'ecg_boundaries_report.png',dpi=240)
