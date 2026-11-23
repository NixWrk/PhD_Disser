"""Однолистовый обзор только задних сигналов. Общий масштаб для обоих участников."""
from pathlib import Path
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from summarize_rho import PRIVATE

OUT = PRIVATE / HERE.name
RIGHT, LEFT = "#115b8b", "#a05014"
GROUPS = [("seated","back_arm","Сидя · справа"),("lying","back_arm","Лёжа · справа"),
          ("seated","bilateral","Сидя · обе стороны"),("lying","bilateral","Лёжа · обе стороны")]
SIZES = (60,100,140,200)


def main():
    table = pd.read_csv(HERE/"extended_cycles.csv")
    table = table[table.variant.eq("primary") & table.timing_basis.eq("ecg2_fixed")]
    records = {}
    for r in table.itertuples():
        ch=int(r.channel[-1])
        if ch==2 and r.pair!="bilateral":
            raise ValueError("ТТРКГ не входит в задний обзор")
        with np.load(OUT/r.private_npz,allow_pickle=False) as data:
            a,b=round(r.start_s*1000),round(r.stop_s*1000)
            y=1000*data[f"bei{ch}_filtered_ohm"][a:b].copy()
        records[r.participant,r.posture,r.pair,r.size_mm,ch]=(r,y)
    non60=np.concatenate([np.abs(y) for k,(_,y) in records.items() if k[3]!=60])
    zoom=10*math.ceil(np.nanpercentile(non60,99.5)/10)
    full=50*math.ceil(1.05*max(np.nanmax(np.abs(y)) for _,y in records.values())/50)
    for u,label in [("U1","Ник"),("U2","Георгий")]:
        fig,axes=plt.subplots(4,4,figsize=(15.6,9),sharex=True,sharey=True)
        fig.subplots_adjust(top=.855,bottom=.12,left=.073,right=.985,hspace=.46,wspace=.14)
        fig.text(.073,.96,label+" · Пульсовые сигналы с поверхности спины",fontsize=19,weight="bold",color="#163345")
        fig.text(.073,.922,"Окна 10–15 с от начала отмеченного участка. Размер задней сборки указан слева.",fontsize=11,color="#344c5b")
        fig.legend(handles=[Line2D([0],[0],color=RIGHT,lw=1.5,label="Справа"),
                            Line2D([0],[0],color=LEFT,lw=1.3,label="Слева")],
                   loc="upper right",bbox_to_anchor=(.98,.99),frameon=False,ncol=2)
        for j,(pose,pair,title) in enumerate(GROUPS):
            axes[0,j].text(.5,1.35,title,transform=axes[0,j].transAxes,ha="center",fontsize=12,weight="bold",color="#214253")
            for i,size in enumerate(SIZES):
                ax=axes[i,j]
                ax.spines[["top","right"]].set_visible(False)
                ax.spines[["left","bottom"]].set_color("#98a9b1")
                ax.tick_params(labelsize=8,colors="#4e626d",length=2)
                ax.set_axisbelow(True);ax.grid(alpha=.25,lw=.55)
                ax.set_xlim(0,15);ax.set_ylim(-zoom,zoom);ax.set_xticks([0,5,10,15]);ax.set_yticks([-zoom,0,zoom])
                if j==0:ax.set_ylabel(f"{size} мм\nΔZ, мОм",fontsize=10,weight="bold")
                parts=[records[u,pose,pair,size,ch] for ch in (1,2) if (u,pose,pair,size,ch) in records]
                if not parts:
                    ax.text(.5,.5,"Пробу не проводили",transform=ax.transAxes,ha="center",fontsize=9,color="#788998")
                    continue
                r=parts[0][0]
                uncertain=r.respiratory_status=="respiratory_ambiguous"
                ax.set_title(f"{r.start_s:g}–{r.stop_s:g} с"+("  *" if uncertain else ""),loc="left",fontsize=9,pad=3)
                for rec,y in parts:
                    color=RIGHT if rec.channel=="BEI1" else LEFT
                    t=np.arange(len(y))/1000
                    ax.plot(t,y,color=color,lw=.68)
                    for direction in (1,-1):
                        exceeds=direction*y>zoom
                        on=np.flatnonzero(exceeds & ~np.r_[False,exceeds[:-1]])
                        if len(on):
                            ax.scatter(t[on],np.full(len(on),direction*.96*zoom),s=7,marker="^" if direction==1 else "v",
                                       color=color,linewidths=0)
        fig.text(.53,.073,"Время от начала участка, с",ha="center",fontsize=11)
        fig.text(.073,.037,f"Шкала всех панелей ±{zoom} мОм. Треугольники — выход за шкалу. Полный размах виден на страницах подробного графика.   * Дыхательное состояние неоднозначно.",fontsize=10,color="#344c5b")
        path=OUT/"figures"/u.replace("U","У")
        path.mkdir(parents=True,exist_ok=True)
        fig.savefig(path/(u.replace("U","У")+"_обзор_со_спины.png"),dpi=135,facecolor="white")
        plt.close(fig)
    print(f"34 задних отведения, 25 записей, общий масштаб обзора ±{zoom} мОм. Все отсчёты помещаются в ±{full} мОм.")


if __name__=="__main__":
    main()

