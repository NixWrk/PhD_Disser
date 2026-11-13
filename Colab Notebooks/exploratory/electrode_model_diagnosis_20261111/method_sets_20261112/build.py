"""Printable, standalone explanation of estimates, observation sets and depths."""
import base64
import csv
import hashlib
import html
import json
import re
import sys
import zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
from matplotlib.ticker import FuncFormatter
from bs4 import BeautifulSoup

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import ROOT,PIPE,WORK,read,write,sha
from formulas import CARDS
from compute import GROUPS,csvwrite,LOCAL
from physiology import REFERENCES, SOURCE as RFBR_SOURCE, LUNG_ENVELOPE, LUNG_INSPIRATION

ASSETS=HERE/'assets';ASSETS.mkdir(exist_ok=True)
NAME='Способы_расчёта_и_глубины.html'
TITLE='ρ и пульсовое Δρ: способы расчёта, две сборки и полный набор'
PEOPLE={'nik':'Ник','georg':'Георгий'}
SERIES={'bmstu':'МГТУ / реокардиомонитор','scorpion':'Scorpion'}
METHODS={
 'full_FEM_separate':'а · FEM: мягкие ткани, лёгкие, жир — 3 неизвестных',
 'full_FEM_merged':'а · FEM: мягкие ткани и жир объединены — 2 неизвестных',
 'full_FEM_five':'а · FEM: пять свободных тканевых параметров',
 'full_flat':'б · Двуслойная плоская — 2 неизвестных',
 'sequential_flat_rho60_CT':'в.1 · 60 мм по КТ → двуслойная',
 'sequential_FEM_fat_fixed_rho60_CT':'в.2 · 60 мм по КТ → FEM, жир задан',
 'sequential_FEM_fat_merged_rho60_CT':'в.2 · 60 мм по КТ → FEM, жир объединён',
 'sequential_flat_rho60_flat':'в.1 · 60 мм по полупространству → двуслойная',
 'sequential_FEM_fat_fixed_rho60_flat':'в.2 · 60 мм по полупространству → FEM, жир задан',
 'sequential_FEM_fat_merged_rho60_flat':'в.2 · 60 мм по полупространству → FEM, жир объединён'}
MAIN=['full_FEM_separate','full_FEM_merged','full_flat','sequential_flat_rho60_CT',
      'sequential_FEM_fat_fixed_rho60_CT','sequential_FEM_fat_merged_rho60_CT']
SHORT=['а · FEM: 3 неизвестных\nмягкие ткани, лёгкие, жир','а · FEM: 2 неизвестных\nмягкие ткани + жир, лёгкие',
       'б · Двуслойная\nдва сопротивления','в.1 · 60 мм → двуслойная',
       'в.2 · 60 мм → FEM\nжир задан','в.2 · 60 мм → FEM\nжир объединён']
SOURCES=set()
SEQUENTIAL=[
 ('sequential_flat_rho60_CT','#b5571e','o','60 мм по КТ → двуслойная'),
 ('sequential_flat_rho60_flat','#8a5b93','s','60 мм по полупространству → двуслойная'),
 ('sequential_FEM_fat_fixed_rho60_CT','#195e83','D','60 мм по КТ → FEM, жир задан'),
 ('sequential_FEM_fat_merged_rho60_CT','#36845a','^','60 мм по КТ → FEM, жир объединён')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'path',
  'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})


def load(path):SOURCES.add(path);return read(path)
def rows(path):
    SOURCES.add(path)
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def esc(x):return html.escape(str(x),quote=True)
def fmt(v):
    if v is None or v=='':return '—'
    return f'{float(v):.4g}'.replace('.',',').replace('-','−')
def uri(path):return 'data:image/svg+xml;base64,'+base64.b64encode(path.read_bytes()).decode('ascii')
def save(fig,key):
    fig.savefig(ASSETS/(key+'.png'),dpi=300);fig.savefig(ASSETS/(key+'.svg'));plt.close(fig)
def method_kind(name):
    if name=='full_FEM_separate':return 'ρ мягких тканей без отдельно выделенного жира'
    if 'merged' in name:return 'общее эффективное ρ мягких тканей и жира'
    if name=='full_flat':return 'эффективное ρ верхнего слоя'
    return 'кажущееся ρ₆₀, принятое за ρ мягких тканей'
def boolval(v):return v is True or v=='True'
def flags(r):
    out=[]
    if r['boundary']:out.append('граница поиска')
    if int(r['rank'])<int(r['free_parameters']):out.append('недостаточный ранг')
    if not boolval(r['local_stationarity']):out.append('стационарность не подтверждена')
    if not boolval(r['pulse_within_bounds']):out.append('пульсовая кривая вне диапазона')
    return '; '.join(out) or 'численный кандидат; ткани не валидированы'


def sequential_figures():
    data=rows(HERE/'lung_from60_by_size.csv');assert len(data)==84
    figures=[]
    for series,subject in GROUPS:
        group=[r for r in data if r['series']==series and r['subject']==subject]
        fig,axes=plt.subplots(2,1,figsize=(8.8,7.4),sharex=True)
        for method,color,marker,label in SEQUENTIAL:
            rr=sorted([r for r in group if r['method']==method],key=lambda r:int(r['size_mm']))
            x=np.array([int(r['size_mm']) for r in rr])
            for ax,field in zip(axes,['rho_lung_ohm_m','delta_lung_p2p_ohm_m']):
                v=np.array([float(r[field]) for r in rr]);assert np.all(v>0)
                ax.plot(x,v,marker=marker,color=color,ms=5,lw=1.3,label=label,
                    ls='--' if method.endswith('_flat') else '-')
                bad=np.array([boolval(r['boundary']) for r in rr])
                ax.scatter(x[bad],v[bad],marker='x',color='#b32237',s=75,lw=1.5,zorder=5)
            axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v,p:fmt(v)))
        axes[0].axhspan(*LUNG_ENVELOPE,color='#68a684',alpha=.15,zorder=0)
        axes[0].axhline(LUNG_INSPIRATION,color='#41795b',lw=1,ls=':')
        axes[0].set(yscale='log',ylim=(.075,140),yticks=[.1,1,3.7,11.2,21.7,100],ylabel='Базовое ρ лёгких, Ом·м')
        axes[1].set(yscale='log',xlabel='Размер L, мм; каждое решение использует 60 мм и только этот L',
            ylabel='Размах Δρ лёгких, Ом·м')
        axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v,p:fmt(v)))
        axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v,p:fmt(v)))
        for ax in axes:
            ax.grid(alpha=.2);ax.set_xticks(sorted({int(r['size_mm']) for r in group}))
            for line in ax.lines:
                yy=np.asarray(line.get_ydata());assert np.all(yy>=ax.get_ylim()[0]) and np.all(yy<=ax.get_ylim()[1])
        ct=next(r for r in group if r['rho60_conversion']=='CT')
        fp=next(r for r in group if r['rho60_conversion']=='flat')
        fig.suptitle(PEOPLE[subject]+' · '+SERIES[series]+'\nЛёгкие при гипотезе «60 мм измеряет только мягкие ткани»',fontsize=12)
        fig.text(.5,.885,'Принятое ρ мягких тканей: '+fmt(ct['rho_soft_from60_ohm_m'])+' по КТ; '+fmt(fp['rho_soft_from60_ohm_m'])+' по полупространству, Ом·м',ha='center',fontsize=9)
        fig.text(.5,.86,'РФФИ: полоса 3,7–21,7; пунктир — вдох 11,2 Ом·м',ha='center',fontsize=9,color='#315d42')
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,.035),ncol=2,fontsize=8.4)
        fig.text(.5,.012,'Красный ×: базовый подбор на технической границе; Δρ в такой точке только формальное. Оси ρ и Δρ логарифмические.',ha='center',fontsize=8)
        fig.subplots_adjust(left=.12,right=.97,top=.825,bottom=.20,hspace=.16)
        key=f'from60_{series}_{subject}';save(fig,key)
        figures.append(dict(key=key,title=PEOPLE[subject]+' · '+SERIES[series]+': лёгкие из каждой пары с 60 мм',
          caption='Каждая точка соответствует отдельному расчёту по 60 мм и одному размеру L; остальные размеры не участвуют в его подборе. Зелёная полоса 3,7–21,7 Ом·м охватывает приведённые в РФФИ 2021 значения лёгких при разных условиях, а пунктир отмечает 11,2 Ом·м для вдоха. Это литературные ориентиры, не установленный индивидуальный диапазон для глубокой задержки. Для пульсового Δρ физиологические границы предоставленными таблицами не заданы. Все показанные размахи локальные; числа на границе и при ненадёжной опоре 60 мм нельзя трактовать как достоверные тканевые изменения.',
          source='lung_from60_by_size.csv; lung_from60_waveforms.csv; формула M11; '+RFBR_SOURCE))
    return figures


def reference_figure():
    csvwrite(HERE/'RFBR2021_reference_values.csv',[dict(tissue=t,condition=c,rho_ohm_m=v,
        citation_as_provided=s,source=RFBR_SOURCE,frequency='не указана в предоставленной таблице',
        individual_normal_range=False,primary_source_verified=False) for t,c,v,s in REFERENCES])
    fig,ax=plt.subplots(figsize=(8.8,6.4))
    ax.axvspan(.1,100,color='#8496a3',alpha=.09)
    labels=[]
    for i,(t,c,v,s) in enumerate(REFERENCES):
        color='#36845a' if t=='Лёгкие' else '#195e83'
        ax.scatter(v,i,color=color,s=27,zorder=3)
        ax.annotate(fmt(v),(v,i),xytext=(7,0),textcoords='offset points',va='center',fontsize=9)
        labels.append(t+' · '+c)
    ax.set(yticks=range(len(labels)),yticklabels=labels,xscale='log',xlim=(.09,380),
        xticks=[.1,1,10,100,300],xlabel='Удельное сопротивление ρ, Ом·м')
    ax.invert_yaxis();ax.tick_params(axis='y',labelsize=8.3);ax.grid(axis='x',alpha=.2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:fmt(v)))
    fig.suptitle('Литературные ориентиры из РФФИ 2021',fontsize=12)
    fig.text(.5,.035,'Серый участок — технический поиск 0,1–100 Ом·м. Он не охватывает все приведённые значения жира и кости.\nУсловия и источники сохранены; первичные публикации и частоты здесь не проверены.',ha='center',fontsize=8)
    fig.subplots_adjust(left=.46,right=.97,top=.9,bottom=.15)
    save(fig,'RFBR2021_references')
    return dict(key='RFBR2021_references',title='Физиологические ориентиры и технические ограничения',
      caption='Показаны отдельные литературные значения с условиями, указанными в предоставленных таблицах РФФИ 2021. Разные направления волокон и фазы дыхания не объединены в единую норму. Сопротивление скелетной мышцы не равно по определению эффективному сопротивлению всей области мягких тканей; сопротивление миокарда не равно эффективному сопротивлению целого сердца. Эти базовые значения не задают диапазоны пульсового Δρ.',source=RFBR_SOURCE+'; RFBR2021_reference_values.csv')


def apparent_figures():
    obs=load(WORK/'observed.local.json')['records'];data=[];figures=[]
    for r in obs:
        if r['rho_CT'] is None:continue
        data.append(dict(series=r['series'],subject=r['subject'],id=r['id'],size_mm=r['size_mm'],
          Z0_ohm=r['Z0_ohm'],rho_CT_ohm_m=r['rho_CT'],rho_flat_ohm_m=r['rho_flat'],
          K_CT_sec_per_m=r['Z0_ohm']/r['rho_CT'],K_CT_diff_per_m=1/r['CT_factor'],
          K_flat_per_m=1/r['flat_factor'],rho_difference_pct=100*(r['rho_CT']/r['rho_flat']-1),
          pulse_difference_pct=100*(r['CT_factor']/r['flat_factor']-1)))
    csvwrite(HERE/'apparent_conversion_comparison.csv',data)
    selected={}
    for series,subject in GROUPS:
        p=load(PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}/plan.local.json')
        ids={v['record_id'] for size,v in zip(p['sizes_mm'],p['record_sources']) if size>=60}
        selected[series,subject]=sorted([r for r in obs if r['id'] in ids],key=lambda r:r['size_mm'])
    for series in SERIES:
        fig,axes=plt.subplots(2,2,figsize=(8.7,6.4),sharex=True,sharey='row')
        for col,subject in enumerate(PEOPLE):
            rr=selected[series,subject];x=[r['size_mm'] for r in rr]
            for tag,color,marker,label in [('CT','#195e83','o','Однородная КТ / CEM'),('flat','#b5571e','s','Однородное полупространство')]:
                axes[0,col].plot(x,[r['rho_'+tag] for r in rr],marker=marker,color=color,ls='-' if tag=='CT' else '--',ms=4,label=label)
                axes[1,col].plot(x,[r['pulse_'+tag][1] for r in rr],marker=marker,color=color,ls='-' if tag=='CT' else '--',ms=4)
            axes[0,col].set_title(PEOPLE[subject]);axes[1,col].set_xlabel('Размер сборки, мм')
            for ax in axes[:,col]:
                ax.grid(alpha=.22);ax.set_xticks([60,80,100,120,140])
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:fmt(v)))
        for row in range(2):
            maximum=max(float(np.max(line.get_ydata())) for ax in axes[row] for line in ax.lines)
            axes[row,0].set_ylim(0,maximum*1.08)
            for ax in axes[row]:
                assert all(np.all(np.asarray(line.get_ydata())<=ax.get_ylim()[1]) for line in ax.lines)
        axes[0,0].set_ylabel('Кажущееся ρ, Ом·м')
        axes[1,0].set_ylabel('Размах кажущегося Δρ, Ом·м')
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.03),ncol=2,fontsize=9)
        fig.suptitle(SERIES[series]+' · одинаковые оси для двух способов и двух участников',fontsize=12)
        fig.tight_layout(rect=[0,.11,1,.95]);key='apparent_shared_'+series;save(fig,key)
        figures.append(dict(key=key,title='Кажущиеся ρ и Δρ на общих осях: '+SERIES[series],
          caption='Оба способа пересчитывают одни и те же измерения. Показаны записи, вошедшие в тканевую инверсию; дополнительные варианты и кресты здесь не подменяют основной набор. В каждой строке шкала одинакова для Ника и Георгия. Пульсовой показатель — медиана размахов отдельных циклов, а не размах медианной кривой. Для Scorpion сохраняются прежние неподтверждённые дыхательные окна и плохая повторяемость 60-мм пульсовых сигналов.',source='observed.local.json; исходные планы обратного расчёта; apparent_conversion_comparison.csv'))
    fig,axes=plt.subplots(1,2,figsize=(8.7,4.2),sharey=True)
    for col,series in enumerate(SERIES):
        for subject,color in [('nik','#195e83'),('georg','#b5571e')]:
            rr=selected[series,subject];x=[r['size_mm'] for r in rr]
            axes[col].plot(x,[100*(r['rho_CT']/r['rho_flat']-1) for r in rr],'o-',color=color,ms=4,label=PEOPLE[subject]+' · базовое ρ')
            axes[col].plot(x,[100*(r['CT_factor']/r['flat_factor']-1) for r in rr],'x--',color=color,ms=5,label=PEOPLE[subject]+' · пульсовой размах')
        axes[col].axhline(0,color='black',lw=.8);axes[col].set(title=SERIES[series],xlabel='Размер сборки, мм',xticks=[60,80,100,120,140]);axes[col].grid(alpha=.2)
    axes[0].set_ylabel('КТ относительно полупространства, %')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=2,fontsize=9)
    fig.suptitle('Сходство формы графиков не означает совпадения чисел',fontsize=12)
    fig.tight_layout(rect=[0,.16,1,.93]);save(fig,'apparent_relative')
    figures.append(dict(key='apparent_relative',title='Относительное различие двух пересчётов',
      caption='Нулевая линия означает совпадение. Отрицательное значение означает, что кажущееся ρ или его пульсовой размах по КТ меньше результата полупространства. В Scorpion различие базовых значений составляет 10,3–22,8% у Ника и 14,4–22,4% у Георгия. Пульсовые различия почти такие же, поскольку используются близкие коэффициенты пересчёта одних и тех же сигналов. Сходство кривых не подтверждает тканевые сопротивления или применимость двуслойной модели.',source='apparent_conversion_comparison.csv; формулы M04–M05'))
    return figures


def inverse_figures(ledger):
    figs=[]
    checked=load(LOCAL/'checked.local.json')['results']
    for series,subject in GROUPS:
        group=[r for r in ledger if r['series']==series and r['subject']==subject]
        original=load(WORK/series/subject/'inverse_checked.local.json')['results']
        fig,axes=plt.subplots(1,2,figsize=(10.0,6.4),sharey=True)
        for j,name in enumerate(MAIN):
            for setname,shift,marker in [('all_available',-.16,'o'),('pair_60_140',.16,'D')]:
                r=next((r for r in group if r['method']==name and r['set']==setname),None)
                if r is None:continue
                detail=next(x for x in (original if setname=='all_available' else checked)
                    if x['method']==name and (setname=='all_available' or (x['series']==series and x['subject']==subject)))
                curve=np.asarray(detail['exact_delta_rho_all'] if setname=='all_available' else detail['delta_rho'])
                rho=np.asarray(detail['rho'])
                for k,(field,color) in enumerate([('first','#195e83'),('lung','#b5571e')]):
                    y=j+shift+(k-.5)*.09
                    for col,key in enumerate([f'rho_{field}_ohm_m',f'delta_{field}_p2p_ohm_m']):
                        value=float(r[key]);bad=(value<=.100001 or value>=99.999) if col==0 else bool(np.min(rho[k]+curve[k])<.1-1e-10 or np.max(rho[k]+curve[k])>100+1e-10)
                        axes[col].scatter(max(value,1e-12),y,color=color,marker=marker,s=29,edgecolors='black' if setname=='pair_60_140' else 'none',linewidths=.5,zorder=3)
                        if bad:axes[col].scatter(max(value,1e-12),y,facecolors='none',edgecolors='#b32237',s=70,linewidths=.9,zorder=4)
        axes[0].set_yticks(range(len(MAIN)),SHORT,fontsize=9);axes[0].invert_yaxis()
        axes[0].set(xscale='log',xlim=(.08,130),xticks=[.1,1,10,100],xlabel='Базовое ρ, Ом·м')
        axes[1].set(xscale='log',xlabel='Размах расчётного Δρ, Ом·м')
        for ax in axes:ax.grid(axis='x',alpha=.22);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:fmt(v)))
        handles=[Line2D([],[],color='#195e83',marker='o',ls='',label='Первый параметр'),Line2D([],[],color='#b5571e',marker='o',ls='',label='Лёгкие'),
          Line2D([],[],color='black',marker='o',ls='',label='Все отобранные размеры'),Line2D([],[],color='black',marker='D',ls='',label='Пара 60 и 140 мм')]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.055),ncol=2,fontsize=9)
        fig.suptitle(PEOPLE[subject]+' · '+SERIES[series]+'\nСравнение состава измерений при одинаковых исходных окнах',fontsize=12)
        fig.text(.5,.012,'Красный контур: граница поиска или пульсовая кривая вне технического диапазона.\nТрёхпараметрическая FEM по двум наблюдениям не решалась. Физиологическая точность не установлена.',ha='center',fontsize=8)
        fig.subplots_adjust(left=.29,right=.985,top=.86,bottom=.23,wspace=.23)
        key=f'sets_{series}_{subject}';save(fig,key)
        figs.append(dict(key=key,title=PEOPLE[subject]+' · '+SERIES[series]+': две сборки и полный набор',
          caption='Круги — прежний расчёт по всем отобранным размерам; ромбы — новый контроль по 60 и 140 мм. В последовательных методах 60 мм задаёт первый параметр, а лёгкие определяются по 140 мм либо по всем размерам больше 60 мм. Первый параметр означает разные величины: физический параметр мягких тканей в раздельной FEM, общий эффективный параметр при объединении с жиром, эффективный верхний слой в плоской модели или кажущееся ρ₆₀ по гипотезе. Красные контуры запрещают трактовать показанные пределы как измеренные тканевые свойства. Пульсовые результаты новых пар рассчитаны локально по полным производным; отдельной проверки крайних фаз прямым FEM нет.',source='observation_sets_and_results.csv; pair_60_140_results.csv; 12 новых полных CEM-проверок базовых состояний и производных'))
    return figs


def prediction_figure():
    checked=load(LOCAL/'checked.local.json')['results']
    fig,axes=plt.subplots(2,2,figsize=(8.9,6.4))
    for ax,(series,subject) in zip(axes.flat,GROUPS):
        p=load(PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}/plan.local.json')
        sizes=np.array(p['sizes_mm']);use=sizes>=60;x=sizes[use];y=np.array(p['measured_Z_ohm'])[use]
        ax.plot(x,y,'o-',color='#343e46',ms=4,label='Измерено')
        pair=np.isin(x,[60,140]);ax.scatter(x[pair],y[pair],s=80,facecolors='none',edgecolors='black',zorder=4,label='Использовано в паре')
        for method,color,label in [('full_FEM_merged','#195e83','Пара → FEM, жир объединён'),('full_flat','#b5571e','Пара → двуслойная')]:
            r=next(r for r in checked if r['series']==series and r['subject']==subject and r['method']==method)
            ax.plot(x,r['Z_ohm'],'s--',color=color,ms=3,label=label)
        ax.set(title=PEOPLE[subject]+' · '+SERIES[series],xlabel='Размер сборки, мм',ylabel='Базовый Z, Ом',xticks=[60,80,100,120,140]);ax.grid(alpha=.2)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:fmt(v)))
    h,l=axes.flat[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=2,fontsize=8)
    fig.suptitle('Подбор по 60/140 мм и предсказание остальных размеров',fontsize=12)
    fig.tight_layout(rect=[0,.13,1,.94]);save(fig,'sets_predictions')
    return dict(key='sets_predictions',title='Что пара предсказывает на неиспользованных размерах',
      caption='Обведённые точки 60 и 140 мм используются в совместном подборе двух параметров. Остальные точки не участвовали в этом подборе. Сопоставлены индивидуальная FEM с объединением мягких тканей и жира и плоская двуслойная модель. Даже при совпадении по двум крайним размерам промежуточные наблюдения могут расходиться с предсказанием. У Георгия обе модели достигают границы поиска и не воспроизводят даже пару точно. Зависимость не является проверкой межсессионной воспроизводимости измерений.',source='Планы измерений; полные CEM-проверки; checked.local.json')


CSS='''
.sets-article{font-family:Arial,"DejaVu Sans",sans-serif;color:#171b20;line-height:1.4;font-size:11pt}
.sets-page{max-width:940px;background:white;margin:22px auto;padding:30px 32px;scroll-margin-top:85px}
.sets-page h2{font-size:18pt;line-height:1.2;margin:0 0 14px}.sets-page h3{font-size:13pt}.sets-page p{margin:0 0 13px}
.sets-page figure{margin:12px 0}.sets-page figure>img{display:block;width:100%;max-height:650px;object-fit:contain}
.sets-page figcaption{font-size:10pt;margin-top:10px}.sets-note{border-left:3px solid #b76518;padding-left:12px}
.sets-page details{margin:10px 0;border:1px solid #c4ccd1;padding:10px}.sets-page summary{cursor:pointer;font-weight:bold}
.sets-page table{border-collapse:collapse;font-size:9pt;width:100%;margin-top:10px}.sets-page td,.sets-page th{border:1px solid #b8c1c9;padding:5px;vertical-align:top;text-align:left;overflow-wrap:anywhere}
.sets-table{overflow-x:auto}.sets-source{font-size:8.5pt;color:#53616c;overflow-wrap:anywhere}.sets-eq{margin:14px 0;overflow-x:auto}.sets-eq img{display:block;width:auto;max-width:100%;height:auto;max-height:100px}
.sets-nav{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}.sets-nav a{color:#145274}.sets-actions button{padding:6px 10px;background:white;border:1px solid #abc;cursor:pointer}
@page{size:A4 portrait;margin:12mm}@media print{
 .sets-page{width:186mm;max-width:none;margin:0;padding:0;break-after:page;font-size:10pt;line-height:1.3}
 .sets-page h2{font-size:16pt}.sets-page figure>img{max-height:175mm}.sets-page figcaption{font-size:9pt}
 .sets-page .sets-nav,.sets-actions{display:none!important}.sets-page figure{break-inside:avoid}.sets-page table{font-size:8pt}
 .sets-eq img{max-height:26mm}.sets-source{font-size:7.7pt}.sets-page:last-child{break-after:auto}
 body[data-print="main"] .sets-article,body[data-print="methods"] .sets-article,body[data-print="single"] .sets-article{display:none!important}
 body[data-print="figures"] .sets-page:not(.sets-figure-page){display:none!important}
 body[data-print="sets"] .sheet,body[data-print="sets"] .review-supplement{display:none!important}
}
'''


def table(headers,records,label):
    return '<details><summary>'+esc(label)+'</summary><div class="sets-table"><table><thead><tr>'+''.join('<th>'+esc(v)+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in r)+'</tr>' for r in records)+'</tbody></table></div></details>'


def render(ledger,figures):
    text=['# '+TITLE,'','12 ноября 2026 года.',''];chunks=['<style>'+CSS+'</style><article class="sets-article" id="calculation-sets">']
    def page(key,title,paragraphs,extra=''):
        chunks.append('<section class="sets-page" id="sets-'+key+'"><h2>'+esc(title)+'</h2>')
        for p in paragraphs:chunks.append('<p>'+esc(p)+'</p>')
        chunks.append(extra+'</section>');text.extend(['## '+title,'']+sum(([p,''] for p in paragraphs),[]))
    nav='<nav class="sets-nav"><a href="#sets-from60">Лёгкие из каждой пары с 60 мм</a><a href="#sets-physiology">Физиологические ориентиры</a><a href="#sets-results">Четыре способа и численные результаты</a><a href="#sets-apparent">Почему кажущиеся величины похожи</a><a href="#sets-cross">Глубины под крестами</a><a href="#sets-M11">Формулы и размерности</a></nav>'
    page('intro',TITLE,[
      'Здесь отдельно показаны четыре запрошенных способа: совместная индивидуальная FEM; совместная двуслойная модель; принятие кажущегося ρ₆₀ за первый параметр с определением лёгких по двуслойной модели; та же гипотеза с пересчётом через FEM. Для каждого результата указан набор записей, число неизвестных и смысл первого параметра.',
      'В прежних 40 вариантах использовались все отобранные размеры. Решения по двум сборкам в том сравнении не было. Добавлен контроль по 60 и 140 мм: 20 вариантов для четырёх сочетаний прибора и участника. Это одна заранее обозначенная пара, не результат поиска оптимальной пары.',
      'Дополнительно гипотеза 60 мм проверена отдельно для каждого большего размера: 84 сочетания участника, серии, размера и способа расчёта. Получены базовые ρ лёгких, локальные пульсовые кривые и их размахи. Часть расчётов 140 мм использует уже проверенные значения контрольной пары; это не независимое повторение эксперимента.',
      'Исходные окна и все прежние оценки сохранены. Проверка Scorpion выявила плохую повторяемость пульсовых сигналов 60 мм у обоих участников и окончание перехода в начале окна G003, 140 мм. Новое сравнение показывает зависимость расчёта от состава данных; оно не снимает эти ограничения и не подтверждает физиологическую точность ρ или Δρ.'
    ],nav)
    sequential=rows(HERE/'lung_from60_by_size.csv')
    count_boundary=sum(boolval(r['boundary']) for r in sequential)
    count_reference=sum(boolval(r['in_RFBR_baseline_envelope']) and not boolval(r['boundary']) for r in sequential)
    seqsummary=[]
    for series,subject in GROUPS:
        rr=[r for r in sequential if r['series']==series and r['subject']==subject]
        seqsummary.append([PEOPLE[subject],SERIES[series],len(rr),sum(boolval(r['boundary']) for r in rr),
            sum(boolval(r['in_RFBR_baseline_envelope']) and not boolval(r['boundary']) for r in rr)])
    page('from60','Требуемый расчёт: ρ лёгких и Δρ из каждой пары с 60 мм',[
      'На первом шаге кажущиеся ρ₆₀ и δρ₆₀ приняты за свойства мягких тканей. На втором шаге для каждого размера L > 60 мм отдельно подбирается только ρ лёгких. Пульсовая кривая лёгких определяется после вычитания рассчитанного вклада мягких тканей из кривой сборки L и деления на её чувствительность к лёгким. Формула M11 содержит выражения, обозначения и единицы. Размеры не усредняются; совместное решение по всем наблюдениям показано далее отдельно.',
      f'Из 84 сочетаний {count_boundary} достигают технической границы 0,1 или 100 Ом·м. Только {count_reference} внутренних решений попадают в интервал 3,7–21,7 Ом·м, охватывающий приведённые литературные значения лёгких. Попадание в этот интервал не является валидацией: условия источников различаются, а индивидуального независимого измерения ρ нет.',
      'У Ника / МГТУ вариант с фиксированным жиром в FEM даёт для 110, 120, 130 и 140 мм соответственно 16,02; 4,19; 9,25 и 3,36 Ом·м при одной опоре 60 мм. Столь различающиеся оценки одного компартмента не позволяют выбрать общее тканевое ρ по одному удачному размеру. У Георгия / Scorpion все 16 вариантов достигают границы и сохраняют ненулевую невязку.',
      'В приведённых ниже Δρ показан размах локально восстановленной кривой, а не разность отдельных размахов сигналов. В Scorpion опорные формы 60 мм плохо повторяются у обоих участников. Поэтому числа Δρ служат диагностикой расчётной гипотезы; надёжные пульсовые свойства лёгких по этим опорным записям не установлены.'
    ],table(['Участник','Серия','Вариантов','На границе','Внутри литературного интервала, без границы'],seqsummary,'Число результатов и ограничений'))
    for series,subject in GROUPS:
        f=next(f for f in figures if f['key']==f'from60_{series}_{subject}')
        chunks.append(figure_page(f));text+=['## '+f['title'],'',f'![{f["title"]}](assets/{f["key"]}.svg)','',f['caption'],'']
        rr=[r for r in sequential if r['series']==series and r['subject']==subject]
        tab=[]
        for r in rr:
            status='граница; тканевое решение не получено' if boolval(r['boundary']) else (
                'в литературном интервале; не валидировано' if boolval(r['in_RFBR_baseline_envelope']) else 'вне литературного интервала')
            tab.append([r['size_mm'],METHODS[r['method']],r['rho60_source_id']+' + '+r['source_record_id'],
                fmt(r['rho_soft_from60_ohm_m']),fmt(r['delta_soft_p2p_ohm_m']),fmt(r['rho_lung_ohm_m']),
                fmt(r['delta_lung_p2p_ohm_m']),fmt(r['residual_ohm']),status])
        page('from60-table-'+series+'-'+subject,PEOPLE[subject]+' · '+SERIES[series]+': числа для каждой пары',[
          'ρ и пульсовые размахи приведены в Ом·м, невязка F − Z — в Ом. Опорные ρ₆₀ различаются между пересчётами по КТ и полупространству. При объединении с жиром первый параметр относится ко всей объединённой области. В CSV дополнительно сохранены знаковые минимумы и максимумы δρ лёгких, значения ρ + δρ, чувствительности и коэффициент переноса ошибки первого параметра.'
        ],table(['L, мм','Способ','Записи 60 + L','ρ первого','Размах Δρ первого','ρ лёгких','Размах Δρ лёгких','F − Z, Ом','Статус'],tab,'Все отдельные решения этой серии'))
    page('physiology','Физиологические ориентиры: что именно задано источником',[
      'Значения перенесены из таблиц РФФИ 2021, предоставленных автором 12.11.2026. Сохранены условия и подписи литературных источников. Полный отчёт и первичные публикации в этой проверке не исследовались; частоты измерений в предоставленных фрагментах не указаны. Поэтому значения показаны как литературные ориентиры, а не универсальные границы нормы.',
      'Для лёгких отдельно отмечены выдох 3,7 и вдох 11,2 Ом·м; значения 11,2 и 21,7 Ом·м в другой таблице приведены без уточнения дыхательной фазы. Полоса 3,7–21,7 охватывает эти точки, но не задаёт доказанный диапазон для задержки на глубоком вдохе. Для скелетной мышцы 1,9 и 13,2 Ом·м соответствуют разным направлениям волокон. Они не являются автоматически границами общего эффективного параметра мягких тканей и жира.',
      'Технический поиск 0,1–100 Ом·м сохранён для сопоставления с прежними вычислениями. Он не охватывает указанные значения жира 177 и кости 158/215 Ом·м и потому не является физиологическим диапазоном всех тканей. Здесь выполнено сопоставление с ориентирами; отдельный подбор с физиологическими ограничениями не подменяет сохранённые результаты.',
      'Таблицы задают базовое ρ, но не пульсовое Δρ. Физиологическую полосу для размаха Δρ по этим данным установить нельзя. Технический выход ρ + δρ за границы и несовпадение с базовым ориентиром сохраняются как отдельные признаки.'
    ],table(['Ткань','Условия','ρ, Ом·м','Источник, указанный в предоставленной таблице'],
        [[t,c,fmt(v),s] for t,c,v,s in REFERENCES],'Все значения РФФИ 2021 с условиями'))
    f=next(f for f in figures if f['key']=='RFBR2021_references')
    chunks.append(figure_page(f));text+=['## '+f['title'],'',f'![{f["title"]}](assets/{f["key"]}.svg)','',f['caption'],'']
    selection=[];fixed=[]
    for series,subject in GROUPS:
        p=load(PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}/plan.local.json')
        q=p['initial_rho_ohm_m']
        fixed.append([SERIES[series],PEOPLE[subject],fmt(q[2]),fmt(q[3]),fmt(q[4])])
        for size,r in zip(p['sizes_mm'],p['record_sources']):
            if size<60:continue
            selection.append([SERIES[series],PEOPLE[subject],size,r['record_id'],
              '–'.join(fmt(t) for t in r['window_s']),r['n_cycles'],'да' if size in [60,140] else 'нет'])
    page('records','Что означает «по всем сборкам»',[
      'МГТУ / реокардиомонитор: у Ника использованы 60, 70, 80, 90, 110, 120, 130, 140 мм — 8 наблюдений; у Георгия 60–140 мм с шагом 10 мм — 9 наблюдений. У Ника 100 мм исключены как дубликат 90 мм. 50 мм не входят в это сравнение.',
      'Scorpion: у Ника использованы 60, 100, 140 мм — 3 наблюдения; у Георгия 60, 80, 100, 120, 140 мм — 5 наблюдений. Повторные варианты одного размера, крестовые направления и измеренные каналы ТТРКГ в тканевую целевую функцию не включены. Физически присутствующие контакты учитываются сохранённой CEM-моделью.',
      'Кардиоциклы внутри одной записи не увеличивают число независимых базовых уравнений. В последовательном варианте 60 мм отдельно задаёт первый параметр, поэтому на втором шаге остаётся 7, 8, 2 или 4 наблюдения соответственно. В контрольной паре второй шаг содержит одно наблюдение — 140 мм.'
    ],table(['Серия','Участник','L, мм','Запись','Окно, с','Циклов','В паре 60/140'],selection,'Все использованные записи и окна')+
      table(['Серия','Участник','ρ кости, Ом·м','ρ сердца, Ом·м','ρ жира, если фиксирован, Ом·м'],fixed,'Заданные опорные свойства из сохранённых планов; не индивидуальные измерения'))
    descriptions=[
      ['а','FEM, жир отдельно','Мягкие ткани, лёгкие, жир','3','Все размеры','По двум наблюдениям не определяется независимо'],
      ['а','FEM, жир объединён','Общая область мягких тканей и жира, лёгкие','2','Все размеры и 60/140','Первый параметр эффективный'],
      ['б','Двуслойная','Верхний слой, нижнее полупространство','2','Все размеры и 60/140','h задано по прежней геометрической оценке'],
      ['в.1','ρ₆₀ → двуслойная','Первый параметр из 60 мм; лёгкие подбираются','1 на втором шаге','Все >60 мм либо только 140 мм','Гипотеза тканевой избирательности 60 мм'],
      ['в.2','ρ₆₀ → FEM','Первый параметр из 60 мм; лёгкие подбираются','1 на втором шаге','Все >60 мм либо только 140 мм','Жир задан отдельно или объединён с мягкими тканями']]
    page('results','Четыре способа: что именно восстановлено',[
      'Результаты ρ мягких тканей нельзя читать как один и тот же параметр во всех строках. Раздельная FEM оценивает мягкие ткани без отдельно выделенного жира. Объединённая FEM даёт эффективный параметр общей области; плоская модель — эффективный параметр верхнего слоя. В последовательном способе первый параметр вообще не подбирается совместно: он принят равным кажущемуся ρ₆₀.',
      'Точное совпадение по двум сборкам может сопровождаться большой ошибкой на остальных размерах. Поэтому рядом с ошибкой подбора приведена ошибка предсказания полного набора. Совпадение значений лёгочного ρ = 100 Ом·м у разных методов означает достижение общего ограничения, а не согласованное измерение сопротивления лёгких.'
    ],table(['Пункт','Метод','Свободные величины','Число','Набор','Смысл / ограничение'],descriptions,'Соответствие пунктам а, б, в.1, в.2'))
    for series,subject in GROUPS:
        rr=[r for r in ledger if r['series']==series and r['subject']==subject]
        main=[r for method in MAIN for r in rr if r['method']==method]
        tab=[]
        for r in main:
            tab.append([METHODS[r['method']],('все' if r['set']=='all_available' else '60 + 140'),
              r['fitted_sizes_mm'],r['free_parameters'],fmt(r['rho_first_ohm_m']),fmt(r['rho_lung_ohm_m']),
              fmt(r['delta_first_p2p_ohm_m']),fmt(r['delta_lung_p2p_ohm_m']),fmt(r['RMSE_fit_ohm']),fmt(r['RMSE_all_ohm']),flags(r)])
        extra=table(['Метод','Набор','Подбор: L, мм','Свободных','ρ первого','ρ лёгких','Размах Δρ первого','Размах Δρ лёгких','RMSE подбора','RMSE всех','Статус'],tab,
          'Числа: ρ и Δρ в Ом·м, ошибки Z в Ом; первый параметр определён выше')
        diagnostics=[]
        for r in rr:
            diagnostics.append([METHODS[r['method']],'все' if r['set']=='all_available' else '60 + 140',r['fitted_record_ids'],
              r['rho60_source'] or '—',r['independent_Z_count'],r['free_parameters'],r['rank'],fmt(r['condition']),flags(r)])
        extra+=table(['Метод','Набор','Записи в целевой функции','Источник первого параметра','Z в подборе','Параметров','Ранг','κ','Статус'],diagnostics,
          'Все 15 вариантов: происхождение, число наблюдений и обусловленность')
        page('table-'+series+'-'+subject,PEOPLE[subject]+' · '+SERIES[series]+': значения и состав измерений',[
          'В таблице «Подбор» указаны размеры, включённые непосредственно в целевую функцию. У последовательных методов 60 мм используется дополнительно на первом шаге. Число κ вычислено по столбцам чувствительности, нормированным на их евклидову норму; доверительные интервалы для тканевых оценок не получены.'
        ],extra)
    for f in figures:
        if not f['key'].startswith('sets_'):continue
        chunks.append(figure_page(f));text+=['## '+f['title'],'',f'![{f["title"]}](assets/{f["key"]}.svg)','',f['caption'],'']
    page('numerical','Что проверено исходным FEM-решателем',[
      'В отдельном расчёте «60 мм + каждый L» 42 FEM-варианта имеют базовые сигналы и чувствительности полного оператора: 8 состояний 140 мм повторно использованы из контрольной пары, 34 состояния рассчитаны заново. Для 8 кандидатов сделано дополнительное уточнение по полным производным. Все 84 FEM- и аналитических варианта удовлетворяют принятому локальному критерию стационарности с учётом границ. Это включает граничные минимумы с ненулевой невязкой и не означает существования внутреннего решения.',
      'Для 12 новых FEM-вариантов вычислены базовые импедансы и производные исходным полным CEM-оператором на всех доступных размерах. По этим полным производным рассчитаны новые пульсовые кривые. Три парных решения Ника / МГТУ дополнительно уточнены шагом Ньютона по полному оператору и повторно проверены. Во всех 20 новых вариантах выполнен критерий локальной стационарности с учётом технических ограничений; глобальная единственность не доказана.',
      'Ускоренный проекционный оператор сам по себе не прошёл прежний допуск в пяти FEM-точках. Три точки Ника уточнены полным оператором; у Георгия два последовательных варианта с заданным жиром остались на нижней границе 0,1 Ом·м, и полная производная подтверждает направление ограничения. В таблицах и графиках используются полные импедансы и производные, а расхождения ускоренного оператора сохранены в численном протоколе.',
      'Для новых пар не выполнены отдельные прямые FEM-расчёты пульсовых крайних фаз. Их Δρ остаются локальными линейными оценками. Проверка полной системы и локальной стационарности не устанавливает анатомическую точность, сходимость всей индивидуальной сетки или достоверность тканевых свойств.'
    ])
    page('apparent','Почему нельзя говорить о почти идеальном совпадении у Георгия',[
      'В исходных графиках сравнивались кажущиеся сопротивления двух однородных моделей: индивидуальной КТ/CEM и полупространства с конечными дисками. Это не сравнение восстановленных свойств мягких тканей и лёгких в двуслойной обратной задаче.',
      'Для Scorpion базовое кажущееся ρ по КТ ниже результата полупространства на 10,3–22,8% у Ника и на 14,4–22,4% у Георгия. Пульсовые размахи ниже на 10,4–22,8% и 14,5–22,3% соответственно. Следовательно, в числах почти идеального совпадения у Георгия нет. Новые графики накладывают оба способа на общие оси и отдельно показывают относительную разность.',
      'В обоих пересчётах использован один и тот же исходный сигнал. Сходство зависимости от размера во многом обусловлено этим общим входом; различие задают геометрические коэффициенты моделей. В однородной КТ-модели ткани имеют одинаковое ρ, поэтому неоднородность жира или лёгких не объясняет именно эту разность. Раздельное влияние формы тела и CEM-контактов здесь не изолировано.',
      'Если сравнивать уже тканевые оценки, одинаковые 100 Ом·м у Георгия возникают из-за верхней границы поиска. По такой точке нельзя сделать вывод об эквивалентности FEM и двуслойной модели.'
    ])
    for f in figures:
        if not f['key'].startswith('apparent'):continue
        chunks.append(figure_page(f));text+=['## '+f['title'],'',f'![{f["title"]}](assets/{f["key"]}.svg)','',f['caption'],'']
    depth=rows(HERE/'cross_depth_summary.csv');depthtab=[]
    for r in depth:depthtab.append([PEOPLE[r['subject']],r['size_mm'],'вдоль' if r['axis']=='longitudinal' else 'поперёк',fmt(r['median_depth_mm']),fmt(r['min_depth_mm']),fmt(r['max_depth_mm']),r['reaching_lung']+'/'+r['rays']])
    page('cross','Глубина до лёгкого под обеими осями крестов 60 и 140 мм',[
      'По указанию автора дальнейший FEM-расчёт крестовых сборок прекращён. У Георгия для крестовой записи 60 мм нет надёжной опоры ЭКГ; для крестовой записи 140 мм циклы выделялись. Поэтому этот отказ относится к конкретной записи, а не ко всем крестовым сигналам. Готовые глубинные сечения сохранены как отдельный геометрический результат; у Ника крестовых измерений в рассматриваемой серии нет.',
      'Для каждой оси показаны собственное КТ-сечение, контакты A/M/N/B, лучи до лёгкого и график длины этих лучей вдоль дуги поверхности. Продольное сечение лежит в плоскости Y = const, поперечное — Z = const. Маски взяты из той же вычислительной КТ-конфигурации, что и текущий боковой анализ; это сохранённые автоматические маски, не итоговая ручная сегментация автора.',
      'Крест построен как явный геометрический сценарий: общий центр из существующей боковой области, две ортогональные оси, контакты на дуговых расстояниях −L/2, −L/4, L/4, L/2. Отдельные фактические координаты крестовых сборок текущими входами не заданы. Для Георгия записи крестов существуют, но новый сценарий не объявляется их подтверждённой геометрией. Для Ника крестовых записей этой серии нет; сечения приведены как модельное сравнение.',
      'У Георгия при 140 мм глубина вдоль меняется от 45 до 103,5 мм, поперёк — от 59 до 73 мм; медианы 74 и 70 мм. При 60 мм соответствующие диапазоны 63,5–88 и 67,5–72,5 мм. Более ровная поперечная геометрия является результатом этого сценария; применимость двуслойной электрической модели из неё не следует. Новые медианы не подставлены в расчёты ρ.'
    ],table(['Участник','L, мм','Ось','Медиана, мм','Минимум, мм','Максимум, мм','Лучи до лёгкого'],depthtab,'Численные глубины и охват лучей'))
    for f in figures:
        if not f['key'].startswith('cross_'):continue
        chunks.append(figure_page(f));text+=['## '+f['title'],'',f'![{f["title"]}](assets/{f["key"]}.svg)','',f['caption'],'']
    for c in CARDS:
        eq=[]
        for i,e in enumerate(c['equations'],1):
            path=ASSETS/(c['key']+f'_{i:02d}.svg')
            expression=re.sub(r'\\(mathbf|mathrm|mathcal|widehat|widetilde)\s+([A-Za-z])',r'\\\1{\2}',e)
            expression=expression.replace(r'\boldsymbol\rho',r'\boldsymbol{\rho}')
            math_to_image('$'+expression+'$',path,prop=FontProperties(size=12),format='svg')
            eq.append('<div class="sets-eq"><img src="'+uri(path)+'" alt="'+esc(e)+'"></div>')
        page(c['key'],c['key']+' · '+c['title'],[],''.join(eq)+'<p>'+esc(c['text'])+'</p>')
    chunks.append('</article>')
    (HERE/'README.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    md=['# Формулы конкретных способов и наборов измерений','']
    for c in CARDS:
        md+=['## '+c['key']+' · '+c['title'],'']
        for e in c['equations']:md+=['$$',e,'$$','']
        md+=[c['text'],'']
    (HERE/'FORMULAS.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    return '\n'.join(chunks)


def figure_page(f):
    return '<section class="sets-page sets-figure-page" id="sets-figure-'+f['key']+'"><h2>'+esc(f['title'])+'</h2><figure><img src="'+uri(ASSETS/(f['key']+'.svg'))+'" alt="'+esc(f['title'])+'"><figcaption>'+esc(f['caption'])+'</figcaption></figure><p class="sets-source">Источник: '+esc(f['source'])+'</p></section>'


def main():
    ledger=rows(HERE/'observation_sets_and_results.csv');assert len(ledger)==60
    sequential_checks=load(LOCAL/'sequential_by_size'/'checked.local.json')
    assert sequential_checks['all_cases_full_baseline_stationary']
    figures=sequential_figures()+[reference_figure()]+inverse_figures(ledger)+[prediction_figure()]+apparent_figures()
    for subject in PEOPLE:
        local=load(LOCAL/f'cross_{subject}.local.json')
        for size in [60,140]:
            figures.append(dict(key=f'cross_{subject}_{size}',title=PEOPLE[subject]+f' · крест {size} мм: вдоль и поперёк',
              caption='Сечения построены в плоскостях двух осей геометрического сценария. Красные лучи лежат в соответствующей плоскости и доходят до первого пересечения маски лёгких. На нижних графиках используется одинаковая шкала глубины для обеих осей. Медиана берётся по всей дуге A–B, а не только под четырьмя контактами. Эти профили не заменяют электрически определённое h. Мягкие ткани в легенде указаны без отдельно выделенной жировой ткани.',source='cross_depths.py; cross_depth_profiles.csv; cross_depth_summary.csv'))
    fragment=render(ledger,figures)
    (HERE/'fragment.html').write_text(fragment,encoding='utf-8')
    document='<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\';img-src data:;style-src \'unsafe-inline\';script-src \'unsafe-inline\'"><title>'+TITLE+'</title><style>body{margin:0;background:#edf0f2}.sets-actions{max-width:940px;margin:16px auto;text-align:center}</style></head><body><nav class="sets-actions"><button onclick="window.print()">Печатать</button> <button onclick="document.querySelectorAll(\'details\').forEach(x=>x.open=true)">Раскрыть таблицы</button> <button onclick="document.querySelectorAll(\'details\').forEach(x=>x.open=false)">Свернуть таблицы</button></nav>'+fragment+'</body></html>'
    (HERE/NAME).write_text(document,encoding='utf-8')
    with zipfile.ZipFile(HERE/'Графики_формулы_таблицы.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in figures:
            for suffix in ['.png','.svg']:z.write(ASSETS/(f['key']+suffix),'Графики/'+f['key']+suffix)
        for p in sorted(HERE.glob('*.csv')):z.write(p,'Таблицы/'+p.name)
        for name in ['README.md','FORMULAS.md']:z.write(HERE/name,name)
    checked=load(LOCAL/'checked.local.json')
    sources=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in sorted(SOURCES)]
    write(HERE/'contents.json',dict(figures=figures,formula_groups=len(CARDS),sources=sources,
        per_size_sequential_cases=84,control_pair_cases=20,original_all_size_cases=40))
    soup=BeautifulSoup(document,'html.parser')
    assert not soup.select('script[src],link[href],iframe')
    ids=[n['id'] for n in soup.select('[id]')];assert len(ids)==len(set(ids))
    for a in soup.select('a[href]'):assert a['href'].startswith('#') and a['href'][1:] in ids
    for t in soup.select('table'):assert t.find_parent('details') is not None and not t.find_parent('details').has_attr('open')
    for im in soup.select('img'):assert im['src'].startswith('data:image/svg+xml;base64,')
    assert not re.search('монтаж|РЕО32|мягкотканный|\\bфон\\b',soup.get_text(),re.I)
    report=dict(original_method_cases=40,new_control_pair_cases=20,full_CEM_baseline_checks=12,additional_full_Newton_checks=3,
      per_size_sequential_cases=84,per_size_full_CEM_states=42,per_size_reused_full_states=8,
      per_size_new_full_baseline_states=34,per_size_full_Newton_checks=8,
      per_size_stationarity_checks_passed=sequential_checks['all_cases_full_baseline_stationary'],
      per_size_technical_boundaries=62,per_size_inside_RFBR_reference_envelope_without_boundary=11,
      reference_values_are_individual_normal_ranges=False,cross_FEM_continuation_cancelled_by_author=True,
      figures=len(figures),formula_groups=len(CARDS),embedded_images=len(soup.select('img')),
      all_tables_collapsed=True,standalone=True,original_windows_changed=False,
      original_tissue_estimates_changed=False,pair_is_optimized=False,physiological_validation=False,
      new_pair_direct_pulse_extrema_checked=False,browser_print_render_verified=False,
      full_projection_checks_passed=all(r['projection_passed'] for r in checked['results']),
      full_stationarity_checks_passed=all(r['local_stationarity'] for r in checked['results']),
      geometry_is_assumption=True,geometric_h_used_in_inverse=False)
    write(HERE/'verification.json',report)
    paths=[p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='artifact_manifest.json']
    write(HERE/'artifact_manifest.json',dict(files=[dict(path=p.relative_to(HERE).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(paths)]))
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
