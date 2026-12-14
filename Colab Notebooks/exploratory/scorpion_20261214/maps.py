"""Aggregate projections of signed dZ/dlnρ at the common reference. No CT slices."""
import csv
import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import SymLogNorm, LinearSegmentedColormap
from evaluate import PEOPLE, HERE, validate, LEADS, require

LABELS=("Мягкие ткани¹","Лёгкие","Кость","Сердце","Жир")
DARK="#16344b"
C = LinearSegmentedColormap.from_list("sign",["#103962","#197bbb","#72bde1",
       "#d6ebf7","#fafaf8","#faddc6","#f59655","#ca4817","#801c26"],1024)
NORM=SymLogNorm(linthresh=1e-5,vmin=-20,vmax=20,base=10)
C.set_bad("#e6eced")


def draw(data,person):
    fig,axes=plt.subplots(9,5,figsize=(15,13),facecolor="white")
    fig.subplots_adjust(left=.112,right=.981,top=.88,bottom=.117,hspace=.22,wspace=.047)
    title="У"+person[-1]+"    /    Чувствительность к удельному сопротивлению тканей"
    fig.text(.028,.958,title,fontsize=20,weight="bold",color=DARK)
    fig.text(.028,.927,"100 кГц    •    КТ и расчёт методом конечных элементов    •    Проекция вдоль оси головы и ног    •    Шаг 10 мм",fontsize=12,color=DARK)
    for j,k in enumerate(LABELS):
        axes[0,j].set_title(k,color=DARK,pad=11,weight="bold",size=12)
    for i,lead in enumerate(LEADS):
        row=data[person,lead,"reference"]
        v=np.asarray(row["projection"])
        x,y=((v[:,:2]-5)/10).astype(int).T
        require(np.all(abs(x)<51) and np.ptp(y)<38,"outside figure")
        arr=np.full((38,102,5),np.nan)
        start=(max(y)+min(y)-37)//2
        arr[y-start,x+51,:]=v[:,2:7]
        np.testing.assert_allclose(np.nansum(arr,axis=(0,1)),row["J"],atol=1.e-7,rtol=0)
        label="Руки" if lead=="arm" else ("Справа" if lead[0]=="R" else "Слева")+"\n"+lead[1:]+" мм"
        axes[i,0].text(-.07,.5,label,transform=axes[i,0].transAxes,ha="right",va="center",
                       color=DARK,fontsize=11,weight="bold")
        for j,ax in enumerate(axes[i]):
            im=ax.imshow(arr[:,:,j],norm=NORM,cmap=C,interpolation="nearest",origin="upper")
            ax.set_axis_off()
            ax.text(.015,.96,format(row["J"][j],"+.3g").replace(".",","),transform=ax.transAxes,
                    ha="left",va="top",bbox=dict(facecolor="white",edgecolor="none",alpha=.92,pad=1.5),
                    fontsize=9,color=DARK)
    cax=fig.add_axes([.244,.079,.601,.011])
    ticks=[-10,-.1,-.001,-1e-5,0,1e-5,.001,.1,10]
    bar=fig.colorbar(im,cax=cax,orientation="horizontal",ticks=ticks)
    bar.outline.set_visible(False)
    bar.set_ticklabels(["−10","−0,1","−0,001","−0,00001","0","+0,00001","+0,001","+0,1","+10"])
    bar.ax.tick_params(labelsize=9,length=2,colors=DARK)
    fig.text(.028,.079,"∂Z / ∂ln ρ, Ом на ячейку",color=DARK,fontsize=12,weight="bold")
    fig.text(.028,.037,"Сверху — передняя поверхность тела. Справа на карте — левая сторона участника. Число в углу — сумма по ткани, Ом.",fontsize=10,color=DARK)
    fig.text(.028,.016,"¹ Мягкие ткани без отдельно выделенной жировой ткани. Цвет показывает знак и величину суммы по высоте. Вблизи нуля шкала линейная, далее логарифмическая.",fontsize=10,color=DARK)
    fig.savefig(HERE/f"fields_{person}.png",dpi=135)
    plt.close(fig)


def residuals():
    with (HERE/"second_levels.csv").open(encoding="utf-8-sig") as src:
        rows=[r for r in csv.DictReader(src) if r["scenario"]=="second"]
    keys=[(u,p) for u in PEOPLE for p in ("seated","lying")]
    sizes=["R60","R100","R140","R200"]
    index={(r["person"],r["pose"],r["record"],r["lead"]):float(r["relative_pct"]) for r in rows}
    require(len(index)==32,"expected paired posterior and arm predictions")
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.7))
    fig.subplots_adjust(left=.146,right=.975,bottom=.235,top=.663,wspace=.073)
    fig.text(.028,.90,"Ошибка расчёта базового импеданса",size=19,weight="bold",color=DARK)
    fig.text(.028,.823,"19.11.2026    /    100 кГц    /    По одному набору ρ для участника и позы после уточнения",size=11,color=DARK)
    for arm,ax in enumerate(axes):
        a=np.array([[index[u,p,s,"arm" if arm else s] for s in sizes] for u,p in keys])
        ax.imshow(a,cmap=C,vmin=-53,vmax=53,aspect="auto",interpolation="nearest")
        ax.set_title(("Спина справа","ТТРКГ в тех же записях")[arm],fontsize=13,pad=11,weight="bold",color=DARK)
        ax.set_xticks(range(4),[s[1:]+" мм" for s in sizes])
        ax.set_yticks(range(4),["У1    сидя","У1    лёжа","У2    сидя","У2    лёжа"] if not arm else [""]*4)
        ax.tick_params(length=0,pad=9,labelsize=11,colors=DARK)
        for i,j in np.ndindex(a.shape):
            v=a[i,j]
            ax.text(j,i,f"{v:+.1f} %".replace(".",",").replace("-","−"),ha="center",va="center",
                    fontsize=11,weight="bold",color="white" if abs(v)>32 else "#0a192a")
        ax.set_xticks(np.arange(.5,3),minor=True)
        ax.set_yticks(np.arange(.5,3),minor=True)
        ax.grid(which="minor",color="white",linewidth=2)
        ax.tick_params(which="minor",length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.028,.092,"В обеих частях указан размер задней сборки. На руках расстояние между токовым и измерительным электродами оставалось 100 мм.",fontsize=10,color=DARK)
    fig.text(.028,.036,"Ошибка = 100 × (расчёт / измерение − 1). Синий цвет означает занижение, красный — завышение. Для всех ячеек шкала одинакова.",fontsize=10,color=DARK)
    fig.savefig(HERE/"residuals.png",dpi=135)
    plt.close(fig)


if __name__=="__main__":
    residuals()
    data=validate()
    for person in PEOPLE:
        draw(data,person)
