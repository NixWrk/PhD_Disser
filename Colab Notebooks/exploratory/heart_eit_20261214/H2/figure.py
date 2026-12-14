"""Рисунок по обезличенным сводным таблицам."""
from pathlib import Path
import csv
import os

here=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(here.parents[2]/'.notebook-runs/heart_eit_20261214/H2/mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def rows(name):
    with (here/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def draw():
    colors=['#14685c','#8b509a','#285bab']
    ink='#203044'
    plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,
                         'xtick.color':ink,'ytick.color':ink,'font.family':'DejaVu Sans'})
    fig=plt.figure(figsize=(11.4,7.9),facecolor='white')
    gs=fig.add_gridspec(2,2,left=.115,right=.965,bottom=.092,top=.89,hspace=.48,wspace=.31,
                        height_ratios=(1.16,1))
    main,steps,cal=fig.add_subplot(gs[0,:]),fig.add_subplot(gs[1,0]),fig.add_subplot(gs[1,1])
    for ax in (main,steps,cal):
        ax.spines[['left','right','top']].set_visible(False)
        ax.spines['bottom'].set_color('#9daabd')
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
    fig.text(.115,.948,'Плато ЭИТ и проверка расчётной калибровки',size=17,weight='bold')
    fig.text(.115,.91,'Время отсчитывается отдельно в каждом файле. Глубина вдоха во время ЭИТ неизвестна.',size=10.4)
    data=rows('records')
    for j,d in enumerate(data):
        tag=d['tag']
        main.plot([0,float(d['duration_s'])],[j,j],lw=3,color='#e1e7ef',solid_capstyle='butt')
        for r in rows('windows'):
            if r['key'].startswith(tag):
                main.plot([float(r['start_s']),float(r['end_s'])],[j,j],lw=7,color='#8da6bf',solid_capstyle='butt')
        for r in rows('selection'):
            if r['tag']==tag:
                main.plot([float(r['start_s']),float(r['end_s'])],[j,j],lw=8,color='#007962',solid_capstyle='butt')
    main.set_yticks(range(len(data)),['A01    0 см','A02    0 см','A04  +1 см','A05  +1 см','A06  −1 см','A08  −1 см',
                                      'B01','B02','B03','B04'])
    main.axhline(5.5,color='#c6d1de',lw=.8,ls='--')
    main.set(xlim=(0,80),ylim=(9.6,-.6),xlabel='Время от начала записи, с')
    main.grid(axis='x',color='#e8edf2')
    main.legend(handles=[Line2D([],[],lw=6,color=c,label=s) for c,s in
        [('#e1e7ef','Запись'),('#8da6bf','Выделенное плато'),('#007962','Устойчивый участок верхнего плато')]],
        loc='lower right',frameon=False,fontsize=9.4)
    for i,tag in enumerate(('A02','A05','A08')):
        g=[float(r['g_sum']) for r in rows('windows') if r['key'].startswith(tag)]
        steps.plot(range(1,8),[100*(x/g[0]-1) for x in g],label=tag,color=colors[i],marker='os^'[i],lw=2,ms=5)
    steps.set_title('Изменение суммы по 208 каналам',loc='left',size=12,weight='bold',pad=12)
    steps.set_ylabel('Относительно первого плато, %')
    steps.set(ylim=(-.6,18),yticks=[0,4,8,12,16])
    for k,color,marker in [('06','#aa4f27','s'),('08',colors[2],'o')]:
        v=[float(r['observed_window_'+k+'_pct']) for r in rows('calibration') if r['tag']=='A08']
        cal.plot(range(1,8),v,label='Координаты A'+k,color=color,marker=marker,lw=2,ms=5)
    cal.set_title('Невязка на плато A08',loc='left',size=12,weight='bold',pad=12)
    cal.set_ylabel('От нормы измеренного вектора, %')
    cal.set(ylim=(15.4,20.2),yticks=range(16,21))
    for ax in (steps,cal):
        ax.set(xticks=range(1,8),xlabel='Номер плато по ходу вдоха')
        ax.grid(axis='y',color='#e8edf2')
        ax.legend(loc='upper left',fontsize=9.3,frameon=False)
    fig.savefig(here/'plateaus.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    draw()
