"""Respiratory-only review of all 25 posterior recordings, 19 November 2026.

python -B extended_windows.py --archive PATH

No ECG, cardiac-band traces, pulse QC, cycle counts or recovery outputs are
read. The parser validates the primary ZIP and source COUNT; only BEI columns
are passed to this analysis. Prior 8-s windows provide historical anchors,
not ground-truth breath-hold durations. Protocol: quiet breathing, deep
inspiration hold, enhanced breathing, deep expiration hold; commands untimed.

Slow visual aid: average each adjacent pair (2 ms), median within 0.25-s
blocks, centred 1.25-s median, then Gaussian sigma=0.25 s. This does NOT
recover a validated physiological signal at 60 mm. Original ohms and signs
are preserved. No respiratory/pulse waveform is subtracted from another.
Mixed BEI2 may be a labelled auxiliary boundary input, never plotted here.

REVIEW below records visual decisions on complete slow recordings. Bounds
are descriptive, approximate, and separate from the fixed 10/12/15-s tests.
Diagnostics quantify drift, detrended spread, entry/exit and adjacent activity;
they do not turn retrospective visual annotation into measured commands.
Numerical checks are descriptive, declared in this script after visual review,
not independently validated acceptance thresholds. Relative to whole-record
P95-P05: drift <=25%, detrended P90-P10 <=8%; median absolute derivative within
<=50% of the two 6-s flank activities. Boundary peak slopes in [-3,+1] s for
entry and [-1,+3] s for exit must exceed max(3*inside_activity, .02*whole_span).
Peak-time agreement <=2 s is a diagnostic only; 60-mm back signals are hints.
Primary is the whole candidate when <=15 s, otherwise a 15-s subsection nearest
the historical core centre but wholly inside the candidate. Full candidate
bounds are retained; this cap is not an estimate of physiological duration.
Output intervals use source-record seconds, [start,stop), at 1000 Hz.
The public CSV contains no waveforms or personal source filenames.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import textwrap

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent.parent
ROOT = next(p for p in HERE.parents if (p/'Experiments').is_dir())
sys.path.insert(0, str(STUDY))
from analyze_recordings_20261119 import iter_exports, ARCHIVE_SHA256
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy.stats import theilslopes
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

OUT = ROOT/'MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho/extended_holds'
FS = 1000
DT = .25
PROTOCOL = ROOT/'Experiments/posterior_20261119/PROTOCOL.md'
OLD = STUDY/'inspiration_windows_20261119.csv'
PARSER = STUDY/'analyze_recordings_20261119.py'
BIN = STUDY/'bin_intervals_20261119.csv'
COLORS = ('#075985','#b54708')
RU_POSE = {'seated':'сидя','lying':'лёжа'}
RU_STATUS = {'respiratory_supported_candidate':'Поддержанный кандидат; команды не измерены',
 'respiratory_ambiguous':'Неоднозначный кандидат; диагностический интервал',
 'unsupported_extension':'Расширение вне вероятного плато; диагностика',
 'diagnostic_only':'Только диагностический интервал; задержка не установлена'}

# (plateau_start, plateau_stop, status, informative_channels, boundary_inputs,
#  evidence, visual-review note). Filled solely from the respiratory review.
S = 'respiratory_supported_candidate'
A = 'respiratory_ambiguous'
REVIEW = {
 'U1_lying_back_arm_100': (18.5,32.5,S,'BEI1;BEI2','BEI1;BEI2','clear_entry_flat_interval_clear_exit',
  'После подъёма уровня виден ровный участок; после него возобновляются дыхательные колебания.'),
 'U1_lying_back_arm_140': (22,35.5,S,'BEI1;BEI2','BEI1;BEI2','clear_entry_mild_drift_clear_exit',
  'Подъём заканчивается около 22 с; до 35,5 с дыхательные колебания подавлены, небольшой дрейф сохранён.'),
 'U1_lying_back_arm_200': (18.5,31.5,S,'BEI1;BEI2','BEI1;BEI2','clear_entry_flat_interval_clear_exit',
  'Устойчивый высокий уровень между подъёмом на вдохе и последующим усиленным дыханием.'),
 'U1_lying_back_arm_60': (19.5,32,S,'BEI2;BEI1_hint_only','BEI2','auxiliary_TTRKG_plateau_back_corrupted',
  'Границы поддерживает медленный BEI2 (ТТРКГ); задний канал после парного усреднения служит только подсказкой.'),
 'U1_seated_back_arm_100': (27,41.5,S,'BEI1;BEI2','BEI1;BEI2','clear_entry_flat_interval_clear_exit',
  'Согласованные переходы двух каналов; вероятное плато заметно шире прежнего восьмисекундного ядра.'),
 'U1_seated_back_arm_140': (18,31.5,S,'BEI1;BEI2','BEI1;BEI2','clear_entry_flat_interval_clear_exit',
  'После подъёма около 17 с следует устойчивый уровень; спад и усиленное дыхание начинаются после 31,5 с.'),
 'U1_seated_back_arm_200': (23.5,38,S,'BEI1;BEI2','BEI1;BEI2','clear_entry_flat_interval_clear_exit',
  'Высокий устойчивый уровень после подъёма; выход из участка сопровождается большими дыхательными колебаниями.'),
 'U1_seated_back_arm_60': (20.5,32.5,S,'BEI2;BEI1_hint_only','BEI2','auxiliary_TTRKG_plateau_back_drift',
  'BEI2 поддерживает границы; в заднем канале заметен дрейф. Парное усреднение при 60 мм не валидирует сигнал.'),
 'U1_seated_bilateral_100': (21,36,S,'BEI1;BEI2','BEI1;BEI2','two_back_channels_common_plateau',
  'Оба задних канала согласованно показывают вход, устойчивый высокий уровень и возврат дыхательных колебаний.'),
 'U1_seated_bilateral_140': (28,49,S,'BEI1;BEI2','BEI1;BEI2','two_back_channels_long_plateau_mild_left_drift',
  'Вероятный участок 28–49 с длиннее 15 с. Основное окно ограничено 15 с; полный кандидат сохранён отдельно.'),
 'U1_seated_bilateral_200': (24.5,38,S,'BEI1;BEI2','BEI1;BEI2','two_back_channels_common_plateau',
  'Оба задних канала поддерживают один высокий участок между спокойным и усиленным дыханием.'),
 'U1_seated_bilateral_60': (19.5,32,S,'BEI2;BEI1_hint_only','BEI1;BEI2','two_back_slow_hints_common_transitions_60mm',
  'После усреднения соседних отсчётов переходы согласуются. При 60 мм это только подсказка о дыхательной пробе.'),
 'U2_lying_back_arm_100': (20.5,36.5,A,'BEI2;BEI1_with_internal_event','BEI1;BEI2','auxiliary_plateau_internal_back_event',
  'BEI2 содержит вероятную задержку; в заднем канале внутри неё есть подъём и выброс около 26–28 с. Стабильность Z не подтверждена.'),
 'U2_lying_back_arm_140': (21,38.5,A,'BEI1;BEI2','BEI1;BEI2','suppressed_oscillations_with_large_two_channel_drift',
  'Колебания подавлены между переходами, но оба уровня заметно снижаются. Это наклонный кандидат, а не устойчивое плато Z.'),
 'U2_lying_back_arm_200': (21.5,35.5,S,'BEI1;BEI2','BEI1;BEI2','common_transitions_mild_drift',
  'Общий участок после подъёма и перед усиленным дыханием; небольшой дрейф показан без удаления.'),
 'U2_lying_back_arm_60': (20.5,36.5,A,'BEI2;BEI1_hint_only','BEI2','auxiliary_TTRKG_sloping_candidate_60mm',
  'BEI2 помогает установить переходы, но во время кандидата существенно снижается. Задний сигнал при 60 мм — только подсказка.'),
 'U2_lying_bilateral_100': (29.5,39.5,A,'BEI1;BEI2','BEI1;BEI2','alternative_common_quiet_segment_discordant_entry',
  'Альтернатива прежнему отсутствующему окну: оба уровня спокойнее около 29,5–39,5 с. Входы различаются по времени и знаку; полная задержка не установлена.'),
 'U2_seated_back_arm_100': (18.5,34.5,S,'BEI1;BEI2','BEI1;BEI2','clear_entry_flat_interval_clear_exit',
  'Высокий ровный уровень после подъёма; вероятный участок 16 с, основное окно ограничено 15 с.'),
 'U2_seated_back_arm_140': (20.5,32.5,S,'BEI2;BEI1_drifting','BEI1;BEI2','auxiliary_plateau_common_transitions_back_drift',
  'Временные переходы согласуются; BEI2 имеет плато, задний уровень продолжает дрейфовать. Постоянство заднего Z не предполагается.'),
 'U2_seated_back_arm_200': (23,42,S,'BEI1;BEI2','BEI1;BEI2','long_suppressed_oscillations_mild_drift',
  'Вероятный участок 23–42 с длиннее 15 с; основной отрезок 15 с расположен внутри него, дрейф сохранён.'),
 'U2_seated_back_arm_60': (22,37,S,'BEI2;BEI1_hint_only','BEI2','auxiliary_TTRKG_plateau_back_transition_uncertain',
  'BEI2 поддерживает участок 22–37 с; задний канал даёт запаздывающий подъём и ранний спад, поэтому служит только подсказкой.'),
 'U2_seated_bilateral_100': (22.5,38,S,'BEI1;BEI2','BEI1;BEI2','two_back_common_transitions_mild_drift',
  'Оба канала показывают согласованные границы; медленное снижение уровня внутри участка сохранено.'),
 'U2_seated_bilateral_140': (28,42.5,A,'BEI1;BEI2','BEI1;BEI2','two_back_large_drift_not_flat_plateau',
  'Между общими переходами нет дыхательных колебаний, но выраженный спад обоих уровней не позволяет считать участок стабильным плато.'),
 'U2_seated_bilateral_200': (22,40,S,'BEI1;BEI2','BEI1;BEI2','two_back_long_common_interval',
  'Оба канала поддерживают более длинный участок 22–40 с; основной отрезок ограничен 15 с внутри этих границ.'),
 'U2_seated_bilateral_60': (28,38,A,'BEI1_hint_only;BEI2_hint_only','BEI1;BEI2','alternative_after_large_transient_60mm',
  'Альтернатива прежнему отсутствующему окну: 28–38 с после общего выброса. Уровни ещё меняются; при 60 мм физиологическая задержка не подтверждена.'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return row['participant'],row['posture'],row['pair'],int(row['size_mm'])


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def slow_curve(x):
    n=len(x)//250
    paired=x[:n*250].reshape(n,125,2).mean(axis=2)
    binned=np.median(paired,axis=1)
    smooth=gaussian_filter1d(median_filter(binned,size=5,mode='nearest'),sigma=1,mode='nearest')
    return (np.arange(n)*250+124.5)/FS,binned,smooth


def metrics(t,y,lo,hi):
    ix=(t>=lo)&(t<hi); pre=(t>=max(0,lo-6))&(t<lo);post=(t>=hi)&(t<hi+6)
    tt=t[ix];z=y[ix]
    slope,intercept,*_=theilslopes(z,tt)
    resid=z-(slope*tt+intercept)
    derivative=np.gradient(y,DT)
    span=float(np.quantile(y,.95)-np.quantile(y,.05))
    activity=lambda mask: float(np.median(abs(derivative[mask]))) if mask.any() else np.nan
    avg=lambda a,b:float(np.median(y[(t>=a)&(t<b)]))
    entry=avg(lo,lo+2)-avg(max(0,lo-2),lo)
    exit_delta=avg(hi,hi+2)-avg(hi-2,hi)
    before=activity(pre);after=activity(post);within=activity(ix)
    residual=float(np.quantile(resid,.9)-np.quantile(resid,.1))
    entry_zone=(t>=lo-3)&(t<lo+1);exit_zone=(t>=hi-1)&(t<hi+3)
    entry_index=np.flatnonzero(entry_zone)[np.argmax(abs(derivative[entry_zone]))]
    exit_index=np.flatnonzero(exit_zone)[np.argmax(abs(derivative[exit_zone]))]
    entry_peak=abs(float(derivative[entry_index]));exit_peak=abs(float(derivative[exit_index]))
    threshold=max(3*within,.02*span)
    return dict(median_Z_ohm=float(np.median(z)),slope_ohm_per_s=float(slope),
        detrended_p90_p10_ohm=residual,range_p90_p10_ohm=float(np.quantile(z,.9)-np.quantile(z,.1)),
        whole_p95_p05_ohm=span,drift_fraction_of_whole_span=abs(float(slope))*(hi-lo)/max(span,1e-9),
        residual_fraction_of_whole_span=residual/max(span,1e-9),
        entry_2s_delta_ohm=entry,exit_2s_delta_ohm=exit_delta,
        pre6_activity_ohm_per_s=before,inside_activity_ohm_per_s=within,post6_activity_ohm_per_s=after,
        inside_to_flanks_activity_ratio=within/max(.000001,(before+after)/2),
        entry_direction=int(np.sign(entry)),exit_direction=int(np.sign(exit_delta)),
        entry_transition_peak_s=float(t[entry_index]),exit_transition_peak_s=float(t[exit_index]),
        entry_peak_slope_ohm_per_s=entry_peak,exit_peak_slope_ohm_per_s=exit_peak,
        entry_transition_check=entry_peak>=threshold,exit_transition_check=exit_peak>=threshold,
        drift_check=abs(float(slope))*(hi-lo)<=.25*span,
        detrended_stability_check=residual<=.08*span,
        quiet_vs_flanks_check=within<=.5*max(.000001,(before+after)/2))


def load_records(archive):
    old={key(r):r for r in read_csv(OLD)}
    bins={key(r):r for r in read_csv(BIN)}
    records=[]
    for k,data in iter_exports(archive):
        t,b1,s1=slow_curve(data[:,3]);_,b2,s2=slow_curve(data[:,4])
        rr=old[k];core=(float(rr['start_s']),float(rr['stop_s'])) if rr['start_s'] else None
        records.append(dict(key=k,rid='_'.join(map(str,k)),t=t,b=np.column_stack((b1,b2)),
            slow=np.column_stack((s1,s2)),core=core,old_interpretation=rr['interpretation'],
            duration=len(data)/FS,n_samples=len(data),binrow=bins[k],
            raw_BEI_sha256=hashlib.sha256(np.asarray(data[:,3:5],dtype='<f8').tobytes()).hexdigest()))
    return records


def windows(rec):
    reviewed=rec['rid'] in REVIEW
    if reviewed:
        lo,hi,status,informative,inputs,evidence,note=REVIEW[rec['rid']]
    else:
        lo=hi=None;status='diagnostic_only';informative='pending_review';inputs='pending_review'
        evidence='staging_pending_respiratory_review';note='Промежуточная версия: ручной просмотр ещё не завершён.'
    if rec['core']:
        center=sum(rec['core'])/2;anchor='old_core_center'
    elif lo is not None:
        center=(lo+hi)/2;anchor='alternative_respiratory_candidate'
    else:
        center=30.;anchor='diagnostic_time_only'
    primary=(lo,hi) if lo is not None else (center-6,center+6)
    if lo is not None and hi-lo>15:
        primary_start=max(lo,min(center-7.5,hi-15));primary=(primary_start,primary_start+15)
    plateau_diagnostics={}
    if lo is not None:
        for j in range(2):
            plateau_diagnostics.update({f'plateau_BEI{j+1}_{name}':value for name,value in metrics(rec['t'],rec['slow'][:,j],lo,hi).items()})
    result=[]
    for variant in ('primary','fixed10','fixed12','fixed15'):
        a,b=primary if variant=='primary' else (center-int(variant[5:])/2,center+int(variant[5:])/2)
        assert 0<=a<b<=rec['duration']
        containment=(max(0,min(b,hi)-max(a,lo))/(b-a)) if lo is not None else None
        st=status
        if variant!='primary' and lo is not None and (a<lo or b>hi):st='unsupported_extension'
        row_evidence=evidence
        if variant!='primary':
            row_evidence+=';fixed_time_test_'+('extends_outside_candidate' if st=='unsupported_extension' else 'inside_candidate' if lo is not None else 'no_respiratory_candidate')
        result.append(dict(participant=rec['key'][0],posture=rec['key'][1],pair=rec['key'][2],size_mm=rec['key'][3],
            variant=variant,record_id=rec['rid'],start_s=a,stop_s=b,duration_s=b-a,
            status=st,respiratory_supported=st=='respiratory_supported_candidate',
            respiratory_evidence=row_evidence,manual_review_note=note,manual_review_complete=reviewed,
            annotation_version='respiratory_review_v1',
            anchor_origin=anchor,anchor_center_s=center,old_start_s=rec['core'][0] if rec['core'] else '',
            old_stop_s=rec['core'][1] if rec['core'] else '',old_interpretation=rec['old_interpretation'],
            plateau_start_s=lo if lo is not None else '',plateau_stop_s=hi if hi is not None else '',
            candidate_plateau_duration_s=(hi-lo) if lo is not None else '',
            primary_is_full_candidate_plateau=(primary==(lo,hi)),
            primary_duration_rule='whole_candidate_if_le15_else_15s_nearest_old_center_inside_candidate',
            fraction_inside_candidate_plateau=containment if containment is not None else '',
            outside_candidate_plateau_s=(b-a)*(1-containment) if containment is not None else '',
            informative_channels=informative,boundary_input_channels=inputs,
            auxiliary_TTRKG_used=('BEI2' in inputs and rec['key'][2]=='back_arm'),
            time_origin='source_record_start',interval_convention='start_inclusive_stop_exclusive',fs_hz=FS,
            probe_khz=100,slow_unit='ohm',source_start_sample=int(round(a*FS)),source_stop_sample_exclusive=int(round(b*FS)),
            source_txt_line_first_1based=int(round(a*FS))+2,source_txt_line_last_1based=int(round(b*FS))+1,
            source_record_samples=rec['n_samples'],source_duration_s=rec['duration'],
            source_bin_start_data_index=rec['binrow']['start_data_index'],
            source_bin_stop_data_index_exclusive=rec['binrow']['end_data_index_exclusive'],
            slow_processing='adjacent_pair_mean_then_250ms_median_then_1.25s_median_then_gaussian_sigma0.25s',
            timing_resolution_s=.25,boundary_uncertainty_s=1.0,uncertainty_kind='visual_smoothing_resolution_not_statistical_CI',
            respiratory_command_times='not_recorded',physiological_validation='not_validated',
            pulse_selection_used=False,raw_BEI_sha256=rec['raw_BEI_sha256']))
        for j in range(2):
            result[-1].update({f'BEI{j+1}_{name}':value for name,value in metrics(rec['t'],rec['slow'][:,j],a,b).items()})
        context=(rec['t']>=a-6)&(rec['t']<b+6)
        result[-1]['slow_context_channel_correlation']=float(np.corrcoef(rec['slow'][context].T)[0,1])
        result[-1]['entry_channel_transition_difference_s']=abs(result[-1]['BEI1_entry_transition_peak_s']-result[-1]['BEI2_entry_transition_peak_s'])
        result[-1]['exit_channel_transition_difference_s']=abs(result[-1]['BEI1_exit_transition_peak_s']-result[-1]['BEI2_exit_transition_peak_s'])
        result[-1]['transition_agreement_check']=max(result[-1]['entry_channel_transition_difference_s'],result[-1]['exit_channel_transition_difference_s'])<=2
        result[-1].update(plateau_diagnostics)
    return result


def plot_record(rec,rows,path):
    u,posture,pair,size=rec['key'];lab=u.replace('U','У')
    nch=2 if pair=='bilateral' else 1
    fig,axs=plt.subplots(2,nch,figsize=(14,8.8),squeeze=False)
    fig.subplots_adjust(left=.07,right=.97,bottom=.15,top=.78,wspace=.24,hspace=.42)
    p=rows[0];color='#15803d' if p['respiratory_supported'] else '#b45309'
    for j in range(nch):
        for i in range(2):
            ax=axs[i,j];t=rec['t']
            ax.plot(t,rec['b'][:,j],lw=.7,color='#a8b2bd',label='Медианы соседних пар за 0,25 с')
            ax.plot(t,rec['slow'][:,j],lw=1.6,color=COLORS[j],label='Медленная кривая')
            if rec['core']:ax.axvspan(*rec['core'],color='#64748b',alpha=.14)
            if p['plateau_start_s']!='':
                for bound in (p['plateau_start_s'],p['plateau_stop_s']):ax.axvline(bound,color='#334155',lw=.9,ls='--')
            ax.axvspan(p['start_s'],p['stop_s'],color=color,alpha=.10)
            for bound in (p['start_s'],p['stop_s']):ax.axvline(bound,color=color,lw=1.6)
            for row,style in zip(rows[1:],(':','--','-.')):
                for bound in (row['start_s'],row['stop_s']):ax.axvline(bound,color='#6d28d9',lw=.7,ls=style,alpha=.65)
            starts=[p['start_s'],rows[-1]['start_s']];stops=[p['stop_s'],rows[-1]['stop_s']]
            if p['plateau_start_s']!='':starts.append(p['plateau_start_s']);stops.append(p['plateau_stop_s'])
            left,right=(0,rec['duration']) if i==0 else (max(0,min(starts)-6),min(rec['duration'],max(stops)+6))
            ax.set_xlim(left,right)
            if i:
                vals=rec['b'][(t>=left)&(t<=right),j];low,high=np.min(vals),np.max(vals)
                pad=max(.01,.1*(high-low));ax.set_ylim(low-pad,high+pad)
            ax.set_xlabel('Время от начала исходной записи, с');ax.set_ylabel('Уровень BEI, Ом')
            ax.set_title(('Полная запись' if i==0 else 'Контекст границ')+' · '+('правое заднее (BEI1)' if j==0 else 'левое заднее (BEI2)'),loc='left',fontsize=11)
            ax.grid(color='#dce2e7',lw=.6)
    fig.suptitle(f'{lab} · {RU_POSE[posture]} · {size} мм · '+('два задних отведения' if pair=='bilateral' else 'правое заднее отведение'),x=.07,ha='left',y=.97,fontsize=18,weight='bold')
    fig.text(.07,.919,f"{RU_STATUS[p['status']]} · primary {p['start_s']:g}–{p['stop_s']:g} с ({p['duration_s']:g} с)",fontsize=12,color=color)
    fig.text(.07,.875,'\n'.join(textwrap.wrap(p['manual_review_note'],135)),fontsize=9.5)
    legend=[Line2D([],[],color='#64748b',lw=7,alpha=.3),Line2D([],[],color=color,lw=2),Line2D([],[],color='#334155',ls='--',lw=.9)]+[Line2D([],[],color='#6d28d9',ls=s,lw=1) for s in (':','--','-.')]
    fig.legend(legend,['Прежнее ядро 8 с','Основной интервал','Вероятные границы','Тест 10 с','Тест 12 с','Тест 15 с'],loc='lower left',bbox_to_anchor=(.065,.066),ncol=6,frameon=False,fontsize=9)
    foot='Только задние отведения. Абсолютный Z в Ом, знак сохранён. Разметка без ЭКГ, числа циклов и пульсового QC.'
    fig.text(.07,.047,foot,fontsize=9)
    aux=' BEI2 (ТТРКГ) использован как вспомогательный вход границ; его кривая не показана.' if p['auxiliary_TTRKG_used'] else ''
    fig.text(.07,.024,'Метки команд отсутствуют; границы приблизительны (порядка 1 с), это не доверительный интервал.'+aux,fontsize=8.5)
    path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=145);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path,required=True)
    args=ap.parse_args();plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    hashes={name+'_sha256':sha(path) for name,path in dict(old_windows=OLD,protocol=PROTOCOL,parser=PARSER,bin_intervals=BIN,annotation_code=Path(__file__)).items()}
    records=load_records(args.archive);allrows=[];pages={'U1':[],'U2':[]}
    for rec in records:
        rows=windows(rec);u=rec['key'][0];lab=u.replace('U','У')
        png=OUT/'context'/lab/(rec['rid']+'_контекст.png')
        for row in rows:
            row.update(hashes);row['archive_sha256']=ARCHIVE_SHA256
            row['context_png_relative']=png.relative_to(OUT).as_posix()
            row['context_pdf_relative']=f'context/{lab}/{lab}_контекст_дыхания.pdf'
            row['context_pdf_page_1based']=len(pages[u])+1
        allrows.extend(rows);plot_record(rec,rows,png);pages[u].append(png)
    assert len(allrows)==100
    write_csv(HERE/'extended_windows.csv',allrows)
    for u,images in pages.items():
        lab=u.replace('U','У');pdf=OUT/'context'/lab/f'{lab}_контекст_дыхания.pdf'
        c=canvas.Canvas(str(pdf),pagesize=(14*72,8.8*72));c.setTitle(f'{lab}: дыхательный контекст, задние отведения')
        for img in images:c.drawImage(ImageReader(str(img)),0,0,width=14*72,height=8.8*72);c.showPage()
        c.save()
    # Private slow series support audit without access to any ECG/pulse arrays.
    for rec in records:
        d=OUT/'slow_context';d.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(d/(rec['rid']+'.npz'),source_time_s=rec['t'],pair_bin_median_ohm=rec['b'],slow_ohm=rec['slow'])
    audit=dict(rows=len(allrows),records=len(records),manual_review_records=len(REVIEW),
        extended_windows_sha256=sha(HERE/'extended_windows.csv'),**hashes)
    (OUT/'annotation_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit),flush=True)


if __name__=='__main__':main()
