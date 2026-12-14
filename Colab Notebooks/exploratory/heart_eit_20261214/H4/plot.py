"""Plot measured-channel validation and a numerical control separately."""
import os
from pathlib import Path
import csv

HERE=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(HERE.parents[2]/'.notebook-runs'/HERE.parent.name/'H4'/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def rows(name):
    with (HERE/name).open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


eit=rows('eit.csv')
synthetic=rows('synthetic.csv')
f,ax=plt.subplots(1,2,figsize=(11.8,4.2))
f.subplots_adjust(left=.065,right=.985,bottom=.2,top=.76,wspace=.22)
ink='#172c42'
sea='#00746d'
red='#b74225'
f.text(.04,.90,'ЭИТ  ·  Изменение ошибки при свободном Δρ жира',fontsize=16,color=ink,weight='bold')
for a in ax:
    a.spines[:].set_visible(False)
    a.tick_params(length=0,colors=ink,labelsize=10,pad=6)
    a.grid(axis='y',color='#dce6ea',linewidth=.8,zorder=0)
    a.axhline(0,color=ink,lw=1)
    a.set_axisbelow(True)
    a.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
ax[0].set_title('Б, верхняя ступень 08. Влияние базового ρ',fontsize=11,loc='left',pad=8)
for kind,c,lab,m in [('free',sea,'Без ограничений','o'),('box',red,'С ограничениями','s')]:
    a=[t for t in eit if t['test']=='base' and t['case']=='B08_step7' and t['layout'].startswith(kind)]
    ax[0].plot([float(t['rho_f']) for t in a],[float(t['gain_pp']) for t in a],color=c,label=lab,marker=m,lw=2,ms=5)
ax[0].legend(frameon=False,fontsize=9)
ax[0].set_ylabel('Снижение ошибки, п. п.')
ax[0].set_xlabel('Заданное ρ жировой ткани, Ом·м',labelpad=7)
ax[0].set_ylim(-.2,1.8)
ax[1].set_title('Расчёт с заведомо нулевым Δρ жира',fontsize=11,loc='left',pad=8)
a=[t for t in synthetic if (t['generate'],t['invert']) in [('stl','lower'),('e04','free20')]]
vals=[float(t['gain_pp']) for t in a]
rect=ax[1].bar(['А · 02','А · 04','Б · 06','Б · 08'] ,vals,color=[ink,ink,sea,sea],width=.57)
ax[1].bar_label(rect,labels=[f'{v:.2f}'.replace('.',',') for v in vals],padding=4,color=ink)
ax[1].set_ylim(0,5)
ax[1].set_ylabel('Снижение ошибки, п. п.')
ax[1].set_xlabel('Участник и запись для имитации',labelpad=7)
f.text(.04,.026,'Положительные значения соответствуют меньшей ошибке прогноза при свободном Δρ жира.',color=ink,fontsize=10)
f.savefig(HERE/'comparison.png',dpi=135,facecolor='white',metadata={'Software':'Matplotlib'})
