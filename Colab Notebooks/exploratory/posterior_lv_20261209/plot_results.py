"""Plot signed FEM sensitivity and held-out phase errors at the 100 mm recording."""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

from posterior_profile import HERE, read_csv


def main():
    states = {r["set_id"]:r for r in read_csv(HERE/"matched_sensitivity.csv")}
    scores = {(r["set_id"],r["method"]):r for r in read_csv(HERE/"lv_error_100.csv")}
    roles = [("ref","Опорный набор"),("h3","ρ сердца 3,00"),("h1p5","ρ сердца 1,50"),
             ("q6","ρ жира / ρ мягких тканей = 6"),("r0","ρ лёгких 9,32"),("alt","ρ лёгких 12,00")]
    colors = {"arm_only":"#215591","X1":"#a74822","X2":"#257261"}
    labels = {"arm_only":"Только объём сердца","X1":"Объём и ткани стенки","X2":"Объём и лёгкие"}
    methods = tuple(colors)
    if {n.split("_",1)[1] for n in states} != {r for r,_ in roles}:
        raise ValueError("Figure labels must cover every calculated material state")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.axisbelow":True})
    fig, grid = plt.subplots(2,2,figsize=(11.7,8.2),sharex="col",
                             gridspec_kw={"width_ratios":[1.,1.4]})
    fig.subplots_adjust(left=.245,right=.965,bottom=.18,top=.835,wspace=.10,hspace=.29)
    for (posture,name), axes in zip((("seated","Сидя"),("lying","Лёжа")),grid):
        ax, er = axes
        control = scores[posture+"_ref","arm_only"]
        ax.set_title(f"{name}, {control['n_electrical_cycles']} циклов ТТРКГ",loc="left",fontweight="bold")
        for axis in (ax,er):
            axis.set_ylim(len(roles)-.5,-.5)
            axis.set_yticks(range(len(roles)))
            axis.grid(axis="x",color="#dce1e5",lw=.7)
            axis.axhline(3.5,color="#cbd2d7",lw=.8,zorder=0)
            axis.tick_params(axis="y",length=0)
        ax.set_yticklabels([label for _,label in roles])
        er.set_yticklabels([])
        ax.axvline(0,color="#505963",lw=.9)
        er.set_xscale("log")
        er.axvline(float(control["fixed_ct_rmse_ml"]),color="#535e67",lw=1,ls="--")
        er.axvline(float(control["known_whole_ct_rmse_ml"]),color="#828e98",lw=1,ls=":")
        for i,(tag,_) in enumerate(roles):
            key=posture+"_"+tag
            row=states[key]
            checks=[float(row[k]) for k in ("kv_mohm_per_ml","kv_5pct_mohm_per_ml","kv_q1024_mohm_per_ml")]
            ax.hlines(i,min(checks),max(checks),color="#465561",linewidth=2)
            ax.plot(checks[0],i,"o",color="#273d55",ms=6)
            for offset,method in zip((-.20,0,.20),methods):
                result=scores[key,method]
                all_in_range = int(result["n_bounded_unique"])==3
                er.plot(float(result["rmse_ml"]),i+offset,"o",ms=5.8,
                        mec=colors[method],mew=1.35,mfc=colors[method] if all_in_range else "white")
    positive = [float(r["rmse_ml"]) for r in scores.values() if r["rmse_ml"]]
    control = scores["seated_ref","arm_only"]
    lo=min([float(control["known_whole_ct_rmse_ml"]),*positive])*.82
    hi=max([float(control["fixed_ct_rmse_ml"]),*positive])*1.15
    ticks=[base*10**k for k in range(math.floor(math.log10(lo)),math.ceil(math.log10(hi))+1)
           for base in (1,2,5) if lo<=base*10**k<=hi]
    grid[1,1].set_xlim(lo,hi)
    grid[1,1].xaxis.set_major_locator(FixedLocator(ticks))
    grid[1,1].xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}".replace(".",",")))
    grid[1,0].xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}".replace(".",",")))
    grid[1,0].set_xlabel("Чувствительность ТТРКГ, мОм/мл")
    grid[1,1].set_xlabel("Среднеквадратичная ошибка ЛЖ, мл\nлогарифмическая шкала")
    fig.suptitle("Чувствительность ТТРКГ и ошибка изменения объёма ЛЖ при разных ρ",fontsize=15,y=.973)
    fig.text(.5,.912,"Слева — два шага по объёму и две квадратуры. Удельные сопротивления указаны в Ом·м.\n"
             "Справа — ошибки на трёх фазах КТ. Пустая точка — часть фаз не дала единственного объёма в диапазоне ±5 %.",
             ha="center",va="center",fontsize=9.4,color="#3c4650")
    handles=[Line2D([],[],marker="o",ls="none",color=c,label=labels[m]) for m,c in colors.items()]
    handles += [Line2D([],[],ls="--",color="#535e67",label="Постоянная КТ-опора"),
                Line2D([],[],ls=":",color="#828e98",label="Объём целого сердца известен по КТ")]
    fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.50,.022),fontsize=9.4)
    fig.savefig(HERE/"sensitivity_and_lv.png",dpi=165,facecolor="white",metadata={"Title":"Чувствительность ТТРКГ и ошибка ЛЖ"})
    plt.close(fig)


if __name__=="__main__":
    main()
