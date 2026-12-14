"""Plot aggregate transfer errors with deterministic exclusion ranges."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path(__file__).parent
def get(file,model,record,**kw):
    with (root/file).open(encoding='utf-8') as f:
        [row]=[r for r in csv.DictReader(f) if r['model']==model and r['record']==record
               and all(r[k]==v for k,v in kw.items())]
    return [float(row[k]) for k in ('change_pp','min_leave_pp','max_leave_pp')]

def draw():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#193042',
                         'xtick.color':'#405466','ytick.color':'#193042','svg.fonttype':'path','svg.hashsalt':'H5'})
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    fig.subplots_adjust(left=.133,right=.976,bottom=.258,top=.75,wspace=.50)
    def draw_row(a,y,row,fit):
        x,l,h=row
        c='#95613b' if fit else '#00676a'
        a.plot([l,h],[y,y],lw=2.2,color=c,solid_capstyle='round')
        a.plot(x,y,'s' if fit else 'o',ms=7,color=c,mec='white',mew=.9)
        a.text(9.25,y,('%+.2f'%x).replace('.',',').replace('-','−'),ha='right',va='center',color=c,fontsize=10)
    for a in ax:
        a.set_xlim(-8.1,9.5); a.set_xticks(range(-8,7,2))
        a.axvline(0,color='#8195a3',lw=1)
        a.grid(axis='x',color='#dce3e7',lw=.7);a.set_axisbelow(True)
        a.spines[:].set_visible(False)
        a.tick_params(length=0,pad=6)
        a.set_xlabel('Снижение невязки, п. п.',labelpad=9)
    fig.text(.028,.92,'Перенос поправки положения пояса на другую запись',weight='bold',size=16)
    fig.text(.028,.855,'Положительное значение соответствует уменьшению невязки. Приведены результаты для моделей А2 и Б.',size=11)
    ax[0].set_title('А   Сдвиг вдоль дуги на +15 мм',weight='bold',loc='left',size=12,pad=15)
    records=['A01','A04','A06','A02','A05','A08']
    for i,r in enumerate(records):
        draw_row(ax[0],i,get('transfer.csv','A2',r,factor='arc'),i in [0,3])
    ax[0].set_yticks(range(6),['Выдох  01','04','06','Вдох  02','05','08'])
    ax[0].set_ylim(5.5,-.5);ax[0].axhline(2.5,lw=.8,color='#dce3e7')
    ax[1].set_title('Б   Проверка на записи 04',weight='bold',loc='left',size=12,pad=15)
    for i,g in enumerate(['height','arc','tilt','contact']):
        draw_row(ax[1],i,get('transfer.csv','B','B04',factor=g),False)
    draw_row(ax[1],4,get('contacts.csv','B','B04',variant='mixed'),False)
    ax[1].set_yticks(range(5),['Высота −20 мм','Дуга +15 мм','Наклон +5°','Единый $z_l$¹','16 значений $z_l$'])
    ax[1].set_ylim(4.5,-.5)
    fig.legend(handles=[Line2D([],[],marker=m,lw=0,color=c,label=s,markersize=7) for m,c,s in
              [('s','#95613b','Подбор'),('o','#00676a','Проверка')]],loc='lower left',bbox_to_anchor=(.015,.058),
               ncol=2,frameon=False,handletextpad=.3,columnspacing=1.2)
    fig.text(.265,.093,'Отрезки показывают размах при поочерёдном исключении каналов одного электрода.',size=9.6)
    fig.text(.028,.028,'¹ Для всех электродов задано 0,005 Ом·м². В последней строке параметр каждого контакта подобран по записи 02.',size=9.6)
    fig.savefig(root/'transfer.png',dpi=145)
    plt.close(fig)
if __name__=='__main__': draw()
