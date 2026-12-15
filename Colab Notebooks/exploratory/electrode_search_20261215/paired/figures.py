"""Graphic checks on shared axes. Individual pulse curves remain outside version control."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from report import WORK,HERE
from transfer import folder,load_arrays,IDS,D

DARK='#152c40'
TEAL='#007869'
BLUE='#2970ad'
ORANGE='#b04f13'
GRAY='#50677c'


def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def fmt(v):
    return f"{v:.2f}".replace('.',',')


def write(fig,f):
    fig.savefig(f,dpi=130,facecolor='white')
    plt.close(fig)


def draw():
    table=rows(HERE/'prediction_diagnostic.csv')
    s=folder('forecast_v1')
    obs=load_arrays(s/'score'/'observations.npz')
    out=WORK/'forecast_comparison.png'
    fig,axes=plt.subplots(2,3,figsize=(15,8.35),sharex=True,sharey=True)
    fig.subplots_adjust(left=.067,right=.983,top=.794,bottom=.142,wspace=.10,hspace=.32)
    fig.text(.034,.952,'Как меняется точность прогноза при смене ТЕПС',fontsize=20,color=DARK,weight='bold')
    fig.text(.035,.911,'У2   /   5 октября   /   100 кГц      •      Медианные кривые на одних и тех же циклах ЭКГ      •      Одинаковый масштаб',color=GRAY,fontsize=12)
    colors=[DARK,ORANGE,TEAL]
    legend=['Измерение на груди','Общий множитель по пяти другим пробам','Отношение чувствительностей к лёгким']
    fig.legend([Line2D([0],[0],color=c,lw=2.6,ls=l) for c,l in zip(colors,['-','--','-'])],
               legend,ncol=3,loc='upper left',bbox_to_anchor=(.03,.893),fontsize=11.2,frameon=False)
    peak=0
    for ax,k,r in zip(axes.flat,IDS,table):
        truth=np.median(obs[k+'_main'],axis=0)
        base=load_arrays(s/(k+'.npz'))['main_constant_pred']
        lung=load_arrays(D/(k+'_fixed.npz'))['lung_pred']
        n=len(obs[k+'_main'])
        for signal,c,l in zip([truth,base,lung],colors,['-','--','-']):
            ax.plot(np.arange(len(signal))/2,signal,color=c,lw=2.2,ls=l)
            peak=max(peak,abs(signal).max())
        ax.axhline(0,color='#c5d0da',lw=1,zorder=0)
        ax.set_title('ТЕПС-'+str(int(k)-10)+'   ·   '+k+'   ·   '+str(n)+' циклов',loc='left',size=12,color=DARK,weight='bold')
        ax.grid(True,color='#e4eaed',lw=.8,zorder=0)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=10,colors=GRAY,pad=6)
        ax.set_xlim(0,100)
        ax.set_xticks(np.arange(0,101,20))
        ax.text(.035,.048,'RMSE, мОм',transform=ax.transAxes,color=GRAY,size=10)
        ax.text(.335,.048,fmt(float(r['constant_rmse'])),transform=ax.transAxes,color=ORANGE,size=11,weight='bold')
        ax.text(.535,.048,fmt(float(r['lung_rmse'])),transform=ax.transAxes,color=TEAL,size=11,weight='bold')
    limit=np.ceil(peak*1.25/20)*20
    axes[0,0].set_ylim(-limit,limit)
    fig.text(.017,.48,'Пульсовое изменение импеданса, мОм',ha='center',va='center',rotation=90,color=DARK,size=12)
    fig.text(.52,.077,'Время от начала интервала между комплексами QRS, %',ha='center',color=DARK,size=11)
    fig.text(.035,.025,'В пробе 016 принято пять циклов. При более строгой границе осталось четыре. При сравнении прогнозов сдвиг по времени не подбирали.',size=10.4,color=GRAY)
    write(fig,out)
    fig,ax=plt.subplots(figsize=(11.6,5.6))
    fig.subplots_adjust(left=.078,right=.98,top=.755,bottom=.185)
    colors=[GRAY,ORANGE,TEAL]
    fig.text(.036,.915,'Ошибка прогноза грудного сигнала по ТТРКГ',size=18,color=DARK,weight='bold')
    tx=np.arange(len(table))
    for j,(name,field,color) in enumerate(zip(['Нулевой прогноз','Один множитель','Коэффициент по лёгким'],
                                             ['observed_rms','constant_rmse','lung_rmse'],colors)):
        bars=ax.bar(tx+(j-1)*.25,[float(r[field]) for r in table],.225,color=color,label=name)
        ax.bar_label(bars,labels=[f'{p.get_height():.1f}'.replace('.',',') for p in bars],padding=4,size=9,color=DARK)
    ax.set_xticks(tx,['ТЕПС-'+str(i+2) for i in tx])
    ax.set_ylim(0,45)
    ax.set_ylabel('RMSE, мОм')
    ax.tick_params(length=0,pad=7,colors=DARK)
    ax.set_axisbelow(True)
    ax.yaxis.grid(color='#e4eaed')
    ax.spines[:].set_visible(False)
    ax.legend(loc='lower left',bbox_to_anchor=(-.025,1.005),frameon=False,ncol=3,fontsize=11)
    fig.text(.038,.044,'У2, шесть проб. Для ТЕПС-6 доступны только пять циклов. Коэффициент по лёгким вычислен до сопоставления с грудной кривой.',color=GRAY,size=10)
    write(fig,HERE/'prediction.png')


if __name__=='__main__':draw()
