from pathlib import Path
import os,sys,json,hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
os.environ['MPLCONFIGDIR']=str(HERE/'_mpl_cache')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal
sys.path.insert(0,str(ROOT/'Colab Notebooks/scorpion_v2'))
from scorpion_qc import ecg_filter

BASE=HERE.parent.parent/'calculation_20261109_two_lateral_fem'
S=json.loads((BASE/'exploratory/signals.json').read_text(encoding='utf-8'))
OUT=HERE/'exploratory';OUT.mkdir(exist_ok=True)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load_records():
 records=[]
 for sub,code in [('nik','У1'),('georg','У2')]:
  exp=ROOT/('Experiments/scorpion_20261022' if sub=='nik' else 'Experiments/scorpion_v2_georg')
  sf=exp/('derived/exploratory/session_3340/summary.local.json' if sub=='nik' else 'derived/scorpion_review/summary.local.json')
  summary=json.loads(sf.read_text(encoding='utf-8-sig'))
  for r in S['subjects'][sub]['records']:
   r=dict(r);rec=next(x for x in summary['records'] if x['record_id']==r['record_id'] and x.get('fs_hz_scenario',x.get('fs'))==1000)
   cache=sf.parent/(r['record_id']+'.local.npz' if sub=='nik' else rec['key']+'.npz')
   assert sha(cache)==r['cache_sha256'];assert sha(ROOT/r['source_relative_path'])==r['source_sha256']
   a=np.load(cache);ch=str(r['ecg_channel']);x=a['ecg_raw_'+ch]
   _,f=ecg_filter(x,1000)
   r.update(code=code,cache=cache,arrays=a,raw=x,filtered=f)
   records.append(r)
 return records

if __name__=='__main__':
 records=load_records();fig,axs=plt.subplots(4,2,figsize=(15,12),gridspec_kw={'width_ratios':[2,1]})
 for row,r in enumerate(records):
  f=r['filtered'];x=r['raw'];fs=r['fs_hz'];start,end=r['window_samples_half_open'];rr=np.array(r['candidate_QRS_samples']);idx=np.arange(start,end)
  axs[row,0].plot(idx/fs,x[idx],color='.7',lw=.5,alpha=.6,label='Исходная')
  axs[row,0].plot(idx/fs,f[idx],lw=.8,label='0,5–40 Гц')
  axs[row,0].scatter(rr/fs,f[rr],color='red',s=10,label='Прежние QRS-метки')
  axs[row,0].set_title(f"{r['code']}, запись {r['record_id'].split('-')[-1]}, {r['size_mm']} мм, ЭКГ{r['ecg_channel']}")
  axs[row,0].set_xlabel('Время, с');axs[row,0].set_ylabel('ЭКГ, мВ');axs[row,0].grid(alpha=.2)
  grid=np.arange(-350,651);beats=np.array([f[p+grid] for p in rr if p+grid[0]>=0 and p+grid[-1]<len(f)])
  beats-=np.median(beats[:,(grid>=-90)&(grid<=-60)],axis=1)[:,None]
  for beat in beats:axs[row,1].plot(grid,beat,lw=.5,alpha=.35)
  axs[row,1].plot(grid,np.median(beats,axis=0),color='black',lw=1.5)
  axs[row,1].axvline(0,color='red',lw=.5);axs[row,1].grid(alpha=.2);axs[row,1].set_xlabel('От прежней QRS-метки, мс')
  np.savez_compressed(OUT/f"{r['code']}_{r['record_id'].split('-')[-1]}_preview.npz",grid_ms=grid,beats=beats)
 axs[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(HERE/'ecg_first_review.png',dpi=140)
 print(json.dumps([dict(participant=r['code'],record=r['record_id'].split('-')[-1],n=len(r['raw']),channel=r['ecg_channel']) for r in records],ensure_ascii=False))
