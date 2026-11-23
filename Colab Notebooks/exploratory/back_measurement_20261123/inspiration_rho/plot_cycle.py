"""One physical-amplitude cardiac cycle: exact flat_rho ECG2-strict contract.

python -B plot_cycle.py --archive PATH_TO_PRIMARY_ZIP
Public writes: this script and cycle_manifest.csv only. PDFs and waveform
arrays are private in figures/У1|У2, supporting files in one_cycle/ only.
No solver, changed source, timing-only rescue, polarity fitting, or amplitude
normalisation. All 32 subject/posture/pair/size slots have two manifest rows;
absent recordings/windows and n<5 have blank pulse fields and empty panels.

Call unchanged flat_rho.pulse_observation(..., selected_clock=False), then
repeat its unchanged analyze_pulse call to obtain the exact paired_accepted
indices. Verify cycle SHA, N, both contrasts and median-wave PTP against that
function. Also verify all 16 back_arm records against ALL flat_fields models:
raw BEI1 window median Z, bounds, cycle SHA, N, both signed contrasts and PTP.
ECG2 is EMG2 in the export. BEI1 is right posterior; BEI2 is TTRKG for back_arm
and left posterior for bilateral. Both channels always share accepted cycles.

Filter the entire recording using the original raw QC and zero-phase fourth
order .7--12 Hz bandpass, 5-s padding/edges, without the newer recovery FIR.
Interpolate the 200 canonical phases 0,.005,...,.995; axis spans 0--100% RR,
but no synthetic endpoint or phase/polarity adjustment is appended.
signed_contrast_mohm = median_cycles(mean[15,35)% - mean[65,85)%) * 1000.
ensemble_ptp_mohm = ptp(pointwise median of UNCENTRED filtered cycles) * 1000.
Quantiles are pointwise 25/50/75 percentiles across these same strict cycles.
For display only subtract ONE constant per channel/record: the mean of its
median waveform, shared by every cycle and quantile. No per-cycle centring.
This constant preserves both PTP and phase contrast. IQR is not a confidence
interval. Fixed symmetric scale for both participants and every panel is the
next 10 mOhm above 1.05*max(abs(all displayed 25/50/75-percentile points)).
No clipping, individual panel scaling or 60-mm diagnostic raw traces.

Manifest signed contrasts support the user's subsequent simultaneous-pair
calculation; this script does not infer tissue rho or join different sessions.
Dependencies: existing flat_rho/pulse/loader modules, numpy, scipy,
matplotlib, reportlab, Pillow; Poppler is used for PDF visual inspection.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=HERE.parents[3]
OUT=ROOT/'MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho/figures'
os.environ['MPLCONFIGDIR']=str(OUT/'У1/one_cycle/matplotlib_cache')
import flat_rho as flat
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4, landscape
from pypdf import PdfReader

GROUPS=[('seated','back_arm'),('lying','back_arm'),('seated','bilateral'),('lying','bilateral')]
COLORS=('#075985','#ba4d0b')
ROLE={'back_arm':('right_posterior','ttrkg_arm_arm'), 'bilateral':('right_posterior','left_posterior')}
TITLES=['Сидя · спина + ТТРКГ','Лёжа · спина + ТТРКГ','Сидя · двусторонняя запись','Лёжа · двусторонняя запись']


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def extract(data,bounds):
    reference=flat.pulse_observation(data,bounds,False)
    report=flat.analyze_pulse(np.arange(len(data))/1000,data[:,2],data[:,3],data[:,4],
        interval_s=bounds,return_cycles=True)
    pairs=np.asarray([(c['start_index'],c['end_index']) for c in report['cycles'] if c['paired_accepted']],dtype='<i8').reshape(-1,2)
    assert hashlib.sha256(pairs.tobytes()).hexdigest()==reference['cycle_set_sha256']
    assert len(pairs)==reference['strict_common_cycles']
    waves=np.empty((0,2,200));statistics=[]
    if len(pairs)>=5:
        fs=report['timebase']['fs_hz'];channels=[]
        for ch in (3,4):
            good,_=flat._raw_quality(data[:,ch],fs)
            y,good=flat._filter_segments(data[:,ch],good,fs,
                signal.butter(4,[.7,12],fs=fs,btype='bandpass',output='sos'),5,5)
            assert all(good[a:b+1].all() for a,b in pairs)
            channels.append(np.array([np.interp(a+(b-a)*flat.PHASE,np.arange(a,b+1),y[a:b+1]) for a,b in pairs]))
        waves=np.stack(channels,axis=1)
        for i in range(2):
            w=waves[:,i,:]
            contrast=float(1000*np.median(w[:,flat.POS].mean(axis=1)-w[:,flat.NEG].mean(axis=1)))
            ptp=float(1000*np.ptp(np.median(w,axis=0)))
            expected_c=reference['pulse_contrast_mohm' if i==0 else 'arm_contrast_mohm']
            expected_p=reference['pulse_median_wave_ptp_mohm' if i==0 else 'arm_median_wave_ptp_mohm']
            np.testing.assert_allclose([contrast,ptp],[expected_c,expected_p],atol=1e-10,rtol=0)
            quantiles=1000*np.quantile(w,[.25,.5,.75],axis=0)
            offset=float(quantiles[1].mean());display=quantiles-offset
            np.testing.assert_allclose(np.ptp(display[1]),ptp,atol=1e-10,rtol=0)
            statistics.append(dict(signed_contrast_mohm=contrast,ensemble_ptp_mohm=ptp,
                                   display_constant_mohm=offset,display=display))
    return reference,pairs,waves,statistics


def verify_fields(key,record,fields):
    u,posture,pair,size=key
    if pair!='back_arm':return None
    matches=[r for r in fields if r['participant']==u and r['posture']==posture and int(r['size_mm'])==size]
    assert matches
    errors=[]
    for r in matches:
        np.testing.assert_allclose(record['Z'][0],float(r['measured_Z_ohm']),atol=5e-9,rtol=0)
        np.testing.assert_array_equal(record['bounds'],[float(r['start_s']),float(r['stop_s'])])
        ref=record['reference'];assert int(r['strict_common_cycles'])==ref['strict_common_cycles']
        assert r['cycle_set_sha256']==ref['cycle_set_sha256'] and r['timing_ecg']=='EMG2'
        for i in (0,1):
            for target,source in [('signed_contrast_mohm','pulse_contrast_mohm' if i==0 else 'arm_contrast_mohm'),
                                  ('ensemble_ptp_mohm','pulse_median_wave_ptp_mohm' if i==0 else 'arm_median_wave_ptp_mohm')]:
                if ref['strict_common_cycles']<5:assert r[source]==''
                else:
                    error=abs(record['statistics'][i][target]-float(r[source]));errors.append(error)
                    assert error<5e-8,(key,source,error)
    return dict(models=len(matches),max_pulse_error_mohm=max(errors,default=0),
                max_Z_error_ohm=max(abs(record['Z'][0]-float(r['measured_Z_ohm'])) for r in matches))


def draw(u,records,limit):
    label=u.replace('U','У');folder=OUT/label;support=folder/'one_cycle';support.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8,
        'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,
        'path.simplify':False,'agg.path.chunksize':0,'pdf.fonttype':42})
    fig,axes=plt.subplots(4,4,figsize=(11.69,8.27),sharex=True,sharey=True)
    fig.subplots_adjust(left=.065,right=.99,top=.83,bottom=.15,hspace=.52,wspace=.21)
    fig.suptitle(f'{label} · Один сердечный цикл',x=.065,y=.975,ha='left',fontsize=16,fontweight='bold')
    fig.text(.065,.935,'Кандидатные окна вдоха · ECG2-strict · общие принятые циклы обоих каналов',fontsize=9,color='#475569')
    handles=[Line2D([0],[0],color=COLORS[0],lw=1.5,label='Правое заднее (BEI1)'),
             Line2D([0],[0],color=COLORS[1],lw=1.5,label='ТТРКГ / левое заднее (BEI2)')]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.995,.982),frameon=False,fontsize=8)
    for col,title in enumerate(TITLES):
        pos=axes[0,col].get_position();fig.text(pos.x0,.885,title,fontsize=8.5,fontweight='bold')
    for row,size in enumerate(flat.SIZES):
        for col,(posture,pair) in enumerate(GROUPS):
            ax=axes[row,col];r=records[u,posture,pair,size]
            ax.set_xlim(0,100);ax.set_ylim(-limit,limit);ax.set_xticks([0,25,50,75,100]);ax.set_yticks([-limit,0,limit])
            ax.grid(color='#e2e8f0',lw=.5);ax.axhline(0,color='#94a3b8',lw=.65)
            suffix='' if r['bounds'] is None else f" · {r['bounds'][0]:g}-{r['bounds'][1]:g} с"
            ax.set_title(f'{size} мм'+suffix,loc='left',fontsize=8,pad=4)
            if col==0:ax.set_ylabel('ΔZ, мОм',fontsize=8)
            if row==3:ax.set_xlabel('Фаза R-R, %',fontsize=8)
            if r['status']=='accepted':
                for ch,s in enumerate(r['statistics']):
                    lo,med,hi=s['display'];ax.fill_between(flat.PHASE*100,lo,hi,color=COLORS[ch],alpha=.17,lw=0)
                    ax.plot(flat.PHASE*100,med,color=COLORS[ch],lw=1.15)
                    assert np.max(abs(s['display']))<=limit
                ax.text(.98,.96,f"N = {r['reference']['strict_common_cycles']}",transform=ax.transAxes,
                    ha='right',va='top',fontsize=7,bbox=dict(facecolor='white',edgecolor='none',alpha=.75,pad=.6))
            else:
                messages={'missing_record':'Запись отсутствует','missing_window':'Окно вдоха не задано',
                          'insufficient_cycles':f"Недостаточно общих циклов\nN = {r.get('reference',{}).get('strict_common_cycles',0)} < 5"}
                msg=messages[r['status']]
                if size==60 and r['status']=='insufficient_cycles':msg+='\n60 мм: помеха; форма не показана'
                ax.set_facecolor('#f8fafc');ax.text(.5,.5,msg,transform=ax.transAxes,ha='center',va='center',
                    fontsize=7.3,color='#64748b',bbox=dict(facecolor='#f8fafc',edgecolor='none',pad=2))
    notes=[f'Линия: медиана; полоса: 25-75% циклов, не доверительный интервал. Единая шкала всех панелей и обоих участников: ±{limit:g} мОм.',
        'Исходный QC и фильтр 0,7-12 Гц; N ≥ 5 общих циклов. Без нормировки амплитуды, инверсии или индивидуального центрирования циклов.',
        'Для отображения из ансамбля каждого канала вычтена одна константа (среднее медианной формы). PTP и фазовый контраст сохранены.',
        '200 фазовых точек: 0-99,5% R-R; значение на 100% не достраивается. Разные размеры записаны последовательно; окна вдоха кандидатные.']
    for y,note in zip([.095,.074,.053,.032],notes):fig.text(.065,y,note,fontsize=7.1,color='#475569')
    png=support/'one_cycle.png';fig.savefig(png,dpi=300,facecolor='white');plt.close(fig)
    pdf=folder/f'{label}_один_цикл.pdf';page=landscape(A4);c=canvas.Canvas(str(pdf),pagesize=page)
    c.setTitle(f'{label}: Один сердечный цикл');c.setAuthor('');c.setSubject('ECG2-strict, 0.7-12 Hz, physical mOhm')
    c.drawImage(ImageReader(str(png)),0,0,width=page[0],height=page[1]);c.showPage();c.save()
    assert len(PdfReader(pdf).pages)==1
    return pdf,png


def main(archive):
    assert subprocess.run(['git','check-ignore','-q',str(OUT/'У1/one_cycle/probe.npz')],cwd=ROOT).returncode==0
    paths={'flat_code':Path(flat.__file__),'flat_fields':HERE/'flat_fields.csv',
        'pulse_code':STUDY/'pulse_20261119.py','loader':STUDY/'analyze_recordings_20261119.py',
        'window_reader':STUDY/'summarize_pulse_20261119.py','windows':STUDY/'inspiration_windows_20261119.csv'}
    hashes={k+'_sha256':sha(v) for k,v in paths.items()}
    fields=flat.read(paths['flat_fields']);windows=flat.review_windows();records={}
    # Direct source-code/data identities inherited by every flat_fields row.
    for r in fields:
        for field,expected in [('code_sha256',hashes['flat_code_sha256']),('pulse_code_sha256',hashes['pulse_code_sha256']),
             ('loader_code_sha256',hashes['loader_sha256']),('windows_sha256',hashes['windows_sha256']),('archive_sha256',flat.ARCHIVE_SHA256)]:
            assert r[field]==expected,(field,'flat_fields source changed')
    for key,data in flat.iter_exports(archive):
        bounds,evidence=windows[key];r=dict(bounds=bounds,window_evidence=evidence,status='missing_window',Z=[None,None],statistics=[])
        if bounds is not None:
            a,b=[round(v*1000) for v in bounds];r['Z']=np.median(data[a:b,3:5],axis=0).tolist()
            reference,pairs,waves,stats=extract(data,bounds)
            r.update(reference=reference,statistics=stats,status='accepted' if len(pairs)>=5 else 'insufficient_cycles')
            r['flat_check']=verify_fields(key,r,fields)
            u,posture,pair,size=key;folder=OUT/u.replace('U','У')/'one_cycle';folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/f'{posture}_{pair}_{size}.npz',pairs=pairs,phase=flat.PHASE,waves_ohm=waves,
                display_quantiles_mohm=np.array([s['display'] for s in stats]),
                metadata_json=json.dumps(dict(key=key,bounds=bounds,reference=reference,**hashes),ensure_ascii=False))
        records[key]=r
        print(*key,r['status'],r.get('reference',{}).get('strict_common_cycles'),flush=True)
    for u in ('U1','U2'):
        for posture,pair in GROUPS:
            for size in flat.SIZES:records.setdefault((u,posture,pair,size),dict(status='missing_record',bounds=None,Z=[None,None],statistics=[]))
    peak=max(np.max(abs(s['display'])) for r in records.values() for s in r['statistics'])
    limit=max(10,10*math.ceil(1.05*peak/10));rows=[]
    for key,r in sorted(records.items()):
        u,posture,pair,size=key;ref=r.get('reference',{});check=r.get('flat_check') or {}
        for ch in (0,1):
            s=r['statistics'][ch] if r['statistics'] else {}
            rows.append(dict(participant=u,posture=posture,pair=pair,size_mm=size,channel=f'BEI{ch+1}',channel_number=ch+1,
                placement=ROLE[pair][ch],status=r['status'],start_s=None if r['bounds'] is None else r['bounds'][0],
                stop_s=None if r['bounds'] is None else r['bounds'][1],window_evidence=r.get('window_evidence',''),
                measured_Z_ohm=r['Z'][ch],strict_common_cycles=ref.get('strict_common_cycles'),timing_ecg='EMG2',
                timing_pass_cycles=ref.get('timing_pass_cycles'),signed_contrast_mohm=s.get('signed_contrast_mohm'),
                ensemble_ptp_mohm=s.get('ensemble_ptp_mohm'),display_constant_mohm=s.get('display_constant_mohm'),
                same_strict_cycles_both_channels=True,phase_bins=200,phase_last_percent=99.5,band_low_hz=.7,band_high_hz=12,
                scale_min_mohm=-limit,scale_max_mohm=limit,clipped_points=0,per_cycle_centering=False,amplitude_normalization=False,
                polarity_inversion=False,cycle_set_sha256=ref.get('cycle_set_sha256',''),pulse_source_warnings=ref.get('pulse_source_warnings',''),
                flat_fields_models_checked=check.get('models'),flat_fields_max_pulse_error_mohm=check.get('max_pulse_error_mohm'),
                flat_fields_max_Z_error_ohm=check.get('max_Z_error_ohm'),archive_sha256=flat.ARCHIVE_SHA256,
                code_sha256=sha(__file__),**hashes))
    for u in ('U1','U2'):
        pdf,png=draw(u,records,limit)
        audit=dict(definition=__doc__,scale_limit_mohm=limit,max_displayed_abs_mohm=float(peak),
            PDF_sha256=sha(pdf),PNG_sha256=sha(png),code_sha256=sha(__file__),**hashes)
        (png.parent/'audit.local.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    assert all(sha(v)==hashes[k+'_sha256'] for k,v in paths.items()),'Inputs changed during plotting'
    assert len(rows)==64
    flat.write(HERE/'cycle_manifest.csv',rows)
    print('Complete: 2 one-page PDFs; 64 manifest rows; fixed scale +/-',limit,'mOhm',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True)
    main(p.parse_args().archive)
