"""Posterior-only extended-window figures. Run: python -B plot_back_only.py.

Read Plato's final primary windows and Zeno's ecg2_fixed per-channel results
and private arrays. Never load a BEI2 trace from back_arm, never plot or subtract
an arm trace. All absolute source indices, exclusions and source hashes remain
traceable. Public writes: back_plot_manifest.csv only. All PDFs/images/arrays
stay under the assigned private extended_holds/figures directory.

Time panels include ALL samples in [start,stop), not just accepted cycles.
Use Zeno's original raw-quality/zero-phase Butterworth4 .7--12 Hz, 5-s edge
guard, no recovery FIR, no normalization/inversion/offset correction. QRS
ticks are automatic candidates (dark if morphology screened, grey otherwise),
not individually confirmed R events. Counts distinguish candidates, complete
RR, ECG timing pass and posterior-channel strict acceptance. Unsupported or
ambiguous windows are diagnostic, not confirmed breath holds. Primary may be
a 15-s subwindow of a longer candidate plateau; its full limits are retained.

Global full time scale: ceil10(1.05*max absolute posterior sample). Global
zoom: ceil5(1.10*pooled99.5percentile absolute posterior NON60 sample), across
both participants and all primary windows, including diagnostic windows.
Every excursion is marked and counted; full-scale pages have no clipping.

Strict cycle page uses individual channel accepted masks (not arm pairing),
N>=5, unchanged 200 half-open RR phases, median/IQR in mOhm. No per-cycle
or ensemble centring. Verify C/PTP against source CSV. Bilateral channels can
have different accepted sets: these plots are not a simultaneous-pair inverse.

Separate 60-mm diagnostic page uses ALL ECG-timing-pass RR with finite
posterior data, regardless of posterior morphology. Thin individual waves,
median and IQR are labelled timing-only, without accepted pulse amplitude.
No RR -> actual time trace; never fabricate an ensemble. Global diagnostic
scale covers every displayed thin wave and fallback trace for both people.

U2 lying140 cross-lead recount is a separate labelled page, retaining standard
results. Use provided real paired ECG1/ECG2 indices and primary_back_pairs;
verify N/C/PTP and exact final window identity. No automatic clock switching.
IQR describes cycle spread, not a CI. No solver, AI, fitting, or old PDF edits.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PRIVATE=ROOT/'MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho/extended_holds'
OUT=PRIVATE/'figures'
os.environ['MPLCONFIGDIR']=str(OUT/'support/matplotlib_cache')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from pypdf import PdfReader

PHASE=np.arange(200)/200
POS=(PHASE>=.15)&(PHASE<.35);NEG=(PHASE>=.65)&(PHASE<.85)
GROUPS=[('seated','back_arm'),('lying','back_arm'),('seated','bilateral'),('lying','bilateral')]
COLORS={'BEI1':'#075985','BEI2':'#b54708'}
SIZES=(60,100,140,200)


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def key(r):return r['participant'],r['posture'],r['pair'],int(r['size_mm'])
def boolean(v):return str(v).lower() in ('true','1')
def ceilstep(v,s):return max(s,s*math.ceil(v/s))
def lab(u):return u.replace('U','У')
def side(ch):return 'Правое заднее' if ch=='BEI1' else 'Левое заднее'
def posture(p):return 'Сидя' if p=='seated' else 'Лёжа'


def stack(y,pairs):
    if len(pairs)==0:return np.empty((0,200))
    return 1000*np.interp(pairs[:,:1]+np.diff(pairs,axis=1)*PHASE,np.arange(len(y)),y)


def stats(w):
    if not len(w):return None
    q=np.quantile(w,[.25,.5,.75],axis=0)
    return dict(q=q,ptp=float(np.ptp(q[1])),contrast=float(np.median(w[:,POS].mean(1)-w[:,NEG].mean(1))))


def load():
    paths={n:HERE/(n+'.csv') for n in ('extended_windows','extended_cycles','cross_lead_140')}
    source_hash={n+'_sha256':sha(p) for n,p in paths.items()}
    windows={key(r):r for r in read(paths['extended_windows']) if r['variant']=='primary'}
    assert len(windows)==25 and all(boolean(r['manual_review_complete']) for r in windows.values())
    cycles=[r for r in read(paths['extended_cycles']) if r['variant']=='primary' and r['timing_basis']=='ecg2_fixed']
    assert len(cycles)==34
    records=[];cache={}
    for row in cycles:
        k=key(row);window=windows[k];ch=row['channel'];assert ch=='BEI1' or k[2]=='bilateral'
        assert row['windows_sha256']==source_hash['extended_windows_sha256']
        bounds=[float(window['start_s']),float(window['stop_s'])]
        np.testing.assert_array_equal(bounds,[float(row['start_s']),float(row['stop_s'])])
        if k not in cache:
            npz=PRIVATE/row['private_npz'];meta=PRIVATE/row['private_json']
            a=dict(np.load(npz));j=json.loads(meta.read_text(encoding='utf-8'))
            assert j['windows_sha256']==source_hash['extended_windows_sha256']
            cache[k]=(a,j,sha(npz),sha(meta))
        a,j,npzh,jsonh=cache[k];prefix=row['private_array_prefix']
        time=a['time_s'];y=a[ch.lower()+'_filtered_ohm'];pairs=a[prefix+'full_rr_pairs'].astype(int)
        timing=a[prefix+'ecg_timing_pass'].astype(bool);accepted=a[prefix+ch.lower()+'_accepted'].astype(bool)
        qrs=a[prefix+'qrs_indices'].astype(int);morph=a[prefix+'qrs_morphology_ok'].astype(bool)
        assert len(pairs)==int(row['n_complete_rr']) and int(timing.sum())==int(row['n_ecg_timing_pass'])
        assert int(accepted.sum())==int(row['n_channel_accepted']) and len(qrs)==int(row['n_qrs_candidates_in_window'])
        assert np.all(~accepted|timing) and len(qrs)==len(morph)
        start,stop=int(window['source_start_sample']),int(window['source_stop_sample_exclusive'])
        assert start==round(bounds[0]*1000) and stop==round(bounds[1]*1000)
        if len(pairs):assert np.all((pairs>=start)&(pairs<stop))
        if len(qrs):assert np.all((qrs>=start)&(qrs<stop))
        strict=stack(y,pairs[accepted]);timed=stack(y,pairs[timing]);finite=np.isfinite(timed).all(1)
        assert np.isfinite(strict).all()
        ss=stats(strict) if len(strict)>=5 else None
        if ss:
            np.testing.assert_allclose([ss['contrast'],ss['ptp']],
                [float(row['pulse_contrast_mohm']),float(row['pulse_median_wave_ptp_mohm'])],atol=5e-8,rtol=0)
        r=dict(key=k,ch=ch,row=row,window=window,bounds=bounds,start=start,stop=stop,
            t=time[start:stop],y=1000*y[start:stop],qrs_s=time[qrs],morph=morph,
            strict=strict,strict_stats=ss,timing_waves=timed[finite],timing_nonfinite=int((~finite).sum()),
            npz_sha256=npzh,json_sha256=jsonh,y_full=y,time_full=time)
        records.append(r)
    cross=next(r for r in read(paths['cross_lead_140']) if r['variant']=='primary')
    assert cross['windows_sha256']==source_hash['extended_windows_sha256']
    base=next(r for r in records if r['key']==('U2','lying','back_arm',140))
    np.testing.assert_array_equal(base['bounds'],[float(cross['start_s']),float(cross['stop_s'])])
    cxpath=PRIVATE/'cross_lead_140.npz';cx=dict(np.load(cxpath));cp=cx['primary_back_pairs'].astype(int)
    cw=stack(base['y_full'],cp);cs=stats(cw)
    assert len(cp)==int(cross['n_back'])
    np.testing.assert_allclose([cs['contrast'],cs['ptp']],[float(cross['signed_contrast_mohm']),float(cross['ensemble_ptp_mohm'])],atol=5e-8,rtol=0)
    cq=cx['qrs_emg2_samples'].astype(int);cq=cq[(cq>=base['start'])&(cq<base['stop'])]
    assert len(cq)==int(cross['n_qrs'])
    repeat=dict(base=base,row=cross,waves=cw,stats=cs,qrs_s=base['time_full'][cq],npz_sha256=sha(cxpath))
    return records,repeat,paths,source_hash


def marks(ax,t,y,limit,color):
    for mask,sign,marker in ((y>limit,1,'^'),(y< -limit,-1,'v')):
        edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
        ix=[(a+b-1)//2 for a,b in zip(edges[::2],edges[1::2])]
        if ix:ax.scatter(t[ix],np.full(len(ix),sign*.965*limit),s=16,marker=marker,c=color,zorder=6,lw=0)


def ticks(ax,r,override=None):
    times=r['qrs_s'] if override is None else override
    good=r['morph'] if override is None else np.ones(len(times),bool)
    ax.vlines(times[~good],1.012,1.05,transform=ax.get_xaxis_transform(),colors='#a8b1ba',lw=.6,clip_on=False)
    ax.vlines(times[good],1.012,1.065,transform=ax.get_xaxis_transform(),colors='#334155',lw=.75,clip_on=False)


def setup(ax,limit,xlim,xlabel):
    ax.set_ylim(-limit,limit);ax.set_xlim(*xlim);ax.set_yticks([-limit,0,limit])
    ax.axhline(0,color='#94a3b8',lw=.65);ax.grid(color='#e2e8f0',lw=.6)
    ax.set_xlabel(xlabel,fontsize=9);ax.set_ylabel('ΔZ, мОм',fontsize=9)


def status(r):
    return 'Кандидат задержки вдоха' if boolean(r['window']['respiratory_supported']) else 'ДИАГНОСТИКА: задержка не подтверждена'


def reasons(r):
    d=json.loads(r['row']['channel_rejected_reasons_json'] or '{}')
    words={'pulse_morphology':'форма спины','pulse_amplitude_outlier':'амплитудный выброс',
           'qrs_morphology':'форма QRS','ecg_artifact_or_filter_edge':'QC ЭКГ',
           'bei_artifact_or_filter_edge':'QC импеданса','rr_outside_bounds':'длительность RR'}
    parts=[f'{words.get(k,k)}: {v}' for k,v in d.items() if v]
    if r['row']['visual_review_status']=='visible_QRS_rejected_by_original_raw_QC':
        return 'Видимые QRS отвергнуты исходным QC ЭКГ2; повторный счёт на отдельной странице'
    return 'Отказы: '+', '.join(parts[:3]) if parts else 'Канал прошёл технические критерии; тканевое происхождение не проверено'


def time_panel(ax,r,limit,zoom=False):
    setup(ax,limit,r['bounds'],'Время от первого отсчёта записи, с')
    ax.plot(r['t'],r['y'],color=COLORS[r['ch']],lw=.72);ticks(ax,r)
    if zoom:marks(ax,r['t'],r['y'],limit,COLORS[r['ch']])
    a=r['row'];nq=int(a['n_qrs_candidates_in_window']);nr=int(a['n_complete_rr']);ne=int(a['n_ecg_timing_pass']);nb=int(a['n_channel_accepted'])
    ax.set_title(f"{r['key'][3]} мм · {side(r['ch'])} ({r['ch']}) · {r['bounds'][0]:g}-{r['bounds'][1]:g} с\n"
        f'QRS-канд. {nq} | полных RR {nr} | ЭКГ-RR {ne} | задний канал {nb}',loc='left',fontsize=9,pad=13)
    note=status(r)+'\n'+reasons(r)
    if zoom:note+=f"\nВне шкалы: {np.sum(r['y']>limit)} ↑ / {np.sum(r['y']< -limit)} ↓ отсчётов"
    ax.text(.012,.025,note,transform=ax.transAxes,fontsize=7.1,va='bottom',color='#7c2d12' if not boolean(r['window']['respiratory_supported']) else '#475569',
        bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1.5))


def save(fig,u,name):
    folder=OUT/lab(u)/'pages';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(name+'.png');size=tuple(v*72 for v in fig.get_size_inches())
    fig.savefig(path,dpi=180,facecolor='white');plt.close(fig)
    return path,size


def time_page(records,u,group,limit,zoom):
    chosen=[r for r in records if r['key'][0]==u and r['key'][1:3]==group]
    sizes=sorted({r['key'][3] for r in chosen});nc=2 if group[1]=='bilateral' else 1
    height=3.1*len(sizes)+2.4;fig,axes=plt.subplots(len(sizes),nc,figsize=(16,height),squeeze=False)
    fig.subplots_adjust(left=.06,right=.98,top=1-1.4/height,bottom=.85/height,hspace=.78,wspace=.17)
    for i,size in enumerate(sizes):
        for j in range(nc):time_panel(axes[i,j],next(r for r in chosen if r['key'][3]==size and r['ch']==f'BEI{j+1}'),limit,zoom)
    desc='Два задних отведения' if nc==2 else 'Только правое заднее отведение'
    fig.suptitle(f'{lab(u)} · {posture(group[0])} · {desc}',x=.06,y=1-.15/height,ha='left',fontsize=19,fontweight='bold')
    fig.text(.06,1-.65/height,('Увеличение' if zoom else 'Полная амплитуда')+f' · единая шкала ±{limit:g} мОм · основные интервалы 10-15 с',fontsize=12)
    fig.text(.06,.5/height,'Штрихи сверху: QRS-кандидаты ЭКГ2; тёмные прошли проверку формы, серые не прошли. Это не ручные метки R.',fontsize=9)
    fig.text(.06,.25/height,'Исходный QC, 0,7-12 Гц без FIR; все отсчёты. Отбор заднего канала не требует пригодности другого отведения. Причины отказов могут пересекаться.',fontsize=8.5)
    return save(fig,u,f'{group[0]}_{group[1]}_'+('zoom' if zoom else 'full'))


def cycle_page(records,u,limit):
    fig,axes=plt.subplots(4,4,figsize=(16,11.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.06,right=.98,top=.82,bottom=.14,hspace=.54,wspace=.2)
    for col,(post,pair) in enumerate(GROUPS):
        fig.text(axes[0,col].get_position().x0,.87,posture(post)+' · '+('двусторонние' if pair=='bilateral' else 'правое заднее'),fontsize=10,fontweight='bold')
        for row,size in enumerate(SIZES):
            ax=axes[row,col];setup(ax,limit,(0,100),'Фаза R-R, %');ax.set_title(f'{size} мм',loc='left')
            rs=[r for r in records if r['key']==(u,post,pair,size)];shown=False
            for r in rs:
                if r['strict_stats'] is not None:
                    lo,med,hi=r['strict_stats']['q'];ax.fill_between(PHASE*100,lo,hi,color=COLORS[r['ch']],alpha=.2,lw=0)
                    ax.plot(PHASE*100,med,color=COLORS[r['ch']],lw=1.2,label=f"{r['ch']}: N={len(r['strict'])}");shown=True
            if shown:ax.legend(fontsize=7,frameon=False,loc='upper right')
            else:
                label='Запись отсутствует' if not rs else 'Задних строгих циклов <5'
                if (u,post,pair,size)==('U2','lying','back_arm',140):label='Отказ QC ЭКГ2; повторный\nсчёт на отдельной странице'
                ax.text(.5,.5,label,transform=ax.transAxes,ha='center',va='center',fontsize=8,color='#64748b')
    fig.suptitle(f'{lab(u)} · Один цикл заднего импеданса · поканальный строгий отбор',x=.06,ha='left',y=.98,fontsize=18,fontweight='bold')
    fig.text(.06,.93,f'Медиана / IQR · единая шкала ±{limit:g} мОм · синий BEI1 справа, оранжевый BEI2 слева',fontsize=11)
    fig.text(.06,.075,'Нет вычитания среднего цикла, инверсии или нормировки. Только каналы с N≥5. Полоса не является доверительным интервалом.',fontsize=9)
    fig.text(.06,.047,'Двусторонние каналы могут иметь разные принятые наборы. Статус дыхания берётся из временных страниц; неоднозначный интервал не становится задержкой.',fontsize=9)
    return save(fig,u,'cycle_back_strict')


def diagnostic60(records,u,limit):
    rs=[r for r in records if r['key'][0]==u and r['key'][3]==60]
    rs.sort(key=lambda r:(r['key'][2]=='bilateral',r['key'][1]=='lying',r['ch']))
    fig,axes=plt.subplots(2,2,figsize=(16,10));fig.subplots_adjust(left=.065,right=.98,top=.79,bottom=.16,hspace=.52,wspace=.2)
    for ax,r in zip(axes.flat,rs):
        w=r['timing_waves'];nr=int(r['row']['n_ecg_timing_pass']);nb=int(r['row']['n_channel_accepted'])
        title=posture(r['key'][1])+' · '+side(r['ch'])+(' · двусторонняя запись' if r['key'][2]=='bilateral' else '')
        ax.set_title(title+f'\nЭКГ-RR={nr}; показано волн={len(w)}; строгих задних={nb}',loc='left',fontsize=10,pad=8)
        if len(w):
            setup(ax,limit,(0,100),'Фаза реального R-R, %')
            for wave in w:ax.plot(PHASE*100,wave,color='#6b7280',alpha=.42,lw=.65)
            lo,med,hi=stats(w)['q'];ax.fill_between(PHASE*100,lo,hi,color=COLORS[r['ch']],alpha=.22,lw=0)
            ax.plot(PHASE*100,med,color=COLORS[r['ch']],lw=2)
        else:
            setup(ax,limit,r['bounds'],'Время от первого отсчёта записи, с')
            ax.plot(r['t'],r['y'],color=COLORS[r['ch']],lw=.75);ticks(ax,r)
            ax.text(.5,.9,'Пригодных RR ЭКГ нет: показана временная кривая',transform=ax.transAxes,ha='center',fontsize=9,
                bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
        ax.text(.015,.025,status(r)+f"\nИнтервал {r['bounds'][0]:g}-{r['bounds'][1]:g} с; {reasons(r)}",transform=ax.transAxes,
            fontsize=7.6,va='bottom',bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
    fig.suptitle(f'{lab(u)} · 60 мм: видимые удары и повторяемость задней волны',x=.065,ha='left',y=.975,fontsize=18,fontweight='bold')
    fig.text(.065,.91,f'Временное усреднение без принятой амплитуды · единая диагностическая шкала ±{limit:g} мОм',fontsize=12,color='#9a3412')
    fig.text(.065,.855,'Тонкие линии: все пригодные по ЭКГ RR, даже при отказе формы спины; цветная линия: медиана, полоса: IQR.',fontsize=10)
    fig.text(.065,.09,'Не применяется отбор по форме задней волны. Исключаются только нечисловые фильтрованные отсчёты; их число сохранено в указателе.',fontsize=9)
    fig.text(.065,.057,'Нет индивидуального центрирования, нормировки амплитуды или изменения знака. Эти диагностические ансамбли не дают принятой пульсовой амплитуды.',fontsize=9)
    return save(fig,u,'diagnostic60_all_ECG_RR')


def cross_page(repeat,full,zoom,cycle):
    r=repeat['base'];row=repeat['row'];fig,axes=plt.subplots(3,1,figsize=(16,12))
    fig.subplots_adjust(left=.065,right=.98,top=.78,bottom=.12,hspace=.65)
    for ax,lim,mode in zip(axes[:2],[full,zoom],['Полная шкала','Увеличение']):
        setup(ax,lim,r['bounds'],'Время от первого отсчёта записи, с');ax.plot(r['t'],r['y'],color=COLORS['BEI1'],lw=.85)
        ticks(ax,r,repeat['qrs_s']);marks(ax,r['t'],r['y'],lim,COLORS['BEI1'])
        ax.set_title(f'{mode} ±{lim:g} мОм · реальные согласованные метки двух ЭКГ',loc='left')
    ax=axes[2];setup(ax,cycle,(0,100),'Фаза R-R, %')
    for w in repeat['waves']:ax.plot(PHASE*100,w,color='#64748b',alpha=.4,lw=.7)
    lo,med,hi=repeat['stats']['q'];ax.fill_between(PHASE*100,lo,hi,color=COLORS['BEI1'],alpha=.2,lw=0);ax.plot(PHASE*100,med,color=COLORS['BEI1'],lw=2)
    ax.set_title(f"Задних циклов {row['n_back']}; C={float(row['signed_contrast_mohm']):.3f} мОм; PTP={float(row['ensemble_ptp_mohm']):.3f} мОм",loc='left')
    fig.suptitle('У2 · Лёжа · Правое заднее 140 мм · отдельный повторный счёт',x=.065,ha='left',y=.975,fontsize=18,fontweight='bold')
    fig.text(.065,.925,f"{r['bounds'][0]:g}-{r['bounds'][1]:g} с · согласованы ЭКГ1 и ЭКГ2: {row['n_qrs']} QRS, {row['n_rr']} RR, {row['n_back']} задних циклов",fontsize=12)
    fig.text(.065,.875,'Стандартный ECG2-fixed не дал кандидатов из-за исходного QC. Это отдельная разметка, а не автоматическое переключение.',fontsize=11)
    fig.text(.065,.835,'Дыхательный статус: неоднозначный интервал с дрейфом; повторный счёт QRS не подтверждает задержку вдоха.',fontsize=10,color='#9a3412')
    fig.text(.065,.055,'Источник: cross_lead_140.csv и реальные парные индексы ЭКГ. Исходные стандартные результаты сохранены на предыдущих страницах.',fontsize=9)
    return save(fig,'U2','cross_lead_140_recount')


def main():
    assert subprocess.run(['git','check-ignore','-q',str(OUT/'probe.png')],cwd=ROOT).returncode==0
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
        'path.simplify':False,'agg.path.chunksize':0,'savefig.facecolor':'white'})
    records,repeat,paths,hashes=load()
    all_samples=np.concatenate([r['y'][np.isfinite(r['y'])] for r in records])
    non60=np.concatenate([r['y'][np.isfinite(r['y'])] for r in records if r['key'][3]!=60])
    full=ceilstep(1.05*np.max(abs(all_samples)),10);zoom=ceilstep(1.1*np.quantile(abs(non60),.995),5)
    cycle=ceilstep(1.05*max([np.max(abs(r['strict_stats']['q'])) for r in records if r['strict_stats']]+[np.max(abs(repeat['waves']))]),10)
    diag=ceilstep(1.05*max(np.max(abs(r['timing_waves'])) if len(r['timing_waves']) else np.nanmax(abs(r['y'])) for r in records if r['key'][3]==60),10)
    rows=[]
    for u in ('U1','U2'):
        pages=[];page_map={}
        for group in GROUPS:
            if not any(r['key'][0]==u and r['key'][1:3]==group for r in records):continue
            for mode,lim in [('full',full),('zoom',zoom)]:
                pages.append(time_page(records,u,group,lim,mode=='zoom'));page_map[group,mode]=len(pages)
        pages.append(cycle_page(records,u,cycle));cycle_page_no=len(pages)
        pages.append(diagnostic60(records,u,diag));diag_page_no=len(pages)
        cross_page_no=None
        if u=='U2':pages.append(cross_page(repeat,full,zoom,cycle));cross_page_no=len(pages)
        pdf=OUT/lab(u)/(lab(u)+'_задние_расширенные_интервалы.pdf')
        c=canvas.Canvas(str(pdf),pagesize=pages[0][1]);c.setTitle(lab(u)+' · Только задние отведения · расширенные интервалы');c.setAuthor('')
        for path,size in pages:c.setPageSize(size);c.drawImage(ImageReader(str(path)),0,0,width=size[0],height=size[1]);c.showPage()
        c.save();assert len(PdfReader(pdf).pages)==len(pages)
        for r in records:
            if r['key'][0]!=u:continue
            k=r['key'];a=r['row'];w=r['window'];s=r['strict_stats'] or {}
            row=dict(participant=u,posture=k[1],pair=k[2],size_mm=k[3],channel=r['ch'],placement=side(r['ch']),
                variant='primary',timing_basis='ecg2_fixed',start_s=r['bounds'][0],stop_s=r['bounds'][1],
                source_start_sample=r['start'],source_stop_sample_exclusive=r['stop'],duration_s=r['bounds'][1]-r['bounds'][0],
                source_txt_line_first_1based=r['start']+2,source_txt_line_last_1based=r['stop']+1,
                respiratory_status=w['status'],respiratory_supported=w['respiratory_supported'],respiratory_evidence=w['respiratory_evidence'],
                plateau_start_s=w.get('plateau_start_s',''),plateau_stop_s=w.get('plateau_stop_s',''),
                primary_is_full_candidate_plateau=w.get('primary_is_full_candidate_plateau',''),
                qrs_status=a['qrs_status'],visual_review_status=a['visual_review_status'],qrs_limitation=a.get('qrs_limitation',''),
                **{f:a[f] for f in ['n_qrs_candidates_in_window','n_complete_rr','n_ecg_timing_pass','n_channel_accepted','n_old_paired','cycle_set_sha256']},
                channel_rejected_reasons_json=a['channel_rejected_reasons_json'],timing_rejected_reasons_json=a['timing_rejected_reasons_json'],
                ensemble_ptp_mohm=s.get('ptp',''),signed_contrast_mohm=s.get('contrast',''),
                timing_diagnostic_waves=len(r['timing_waves']),timing_nonfinite_omitted=r['timing_nonfinite'],
                full_limit_mohm=full,zoom_limit_mohm=zoom,cycle_limit_mohm=cycle,diagnostic60_limit_mohm=diag,
                zoom_above_samples=int(np.sum(r['y']>zoom)),zoom_below_samples=int(np.sum(r['y']< -zoom)),
                full_outside_samples=int(np.sum(abs(r['y'])>full)),samples_plotted=len(r['y']),
                full_page=page_map[k[1:3],'full'],zoom_page=page_map[k[1:3],'zoom'],strict_cycle_page=cycle_page_no,
                diagnostic60_page=diag_page_no if k[3]==60 else '',cross_lead_page=cross_page_no if k==('U2','lying','back_arm',140) else '',
                pdf_relative=str(pdf.relative_to(OUT)),pdf_sha256=sha(pdf),source_npz_sha256=r['npz_sha256'],source_json_sha256=r['json_sha256'],
                code_sha256=sha(__file__),**hashes)
            rows.append(row)
        audit=dict(definition=__doc__,pages=[dict(page=i+1,png=str(p.relative_to(OUT)),sha256=sha(p)) for i,(p,size) in enumerate(pages)],
            scales=dict(full=full,zoom=zoom,cycle=cycle,diagnostic60=diag),PDF_sha256=sha(pdf),code_sha256=sha(__file__),**hashes)
        (pdf.parent/'audit.local.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(u,'PDF',len(pages),'pages',flush=True)
    for n,p in paths.items():assert sha(p)==hashes[n+'_sha256'],'Source changed during rendering'
    assert len(rows)==34 and all(r['full_outside_samples']==0 for r in rows)
    with (HERE/'back_plot_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('scales',full,zoom,cycle,diag,'manifest rows',len(rows),flush=True)


if __name__=='__main__':main()
