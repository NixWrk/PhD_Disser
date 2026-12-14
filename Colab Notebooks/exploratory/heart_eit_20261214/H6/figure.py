"""Plot signed residuals and analytic lower bounds from the checked summaries."""
import os
import csv
import numpy as np
from transfer import HERE, RUN
RUN.mkdir(parents=True,exist_ok=True)
os.environ["MPLCONFIGDIR"]=str(RUN/"mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def rows(name):
    with (HERE/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def draw():
    fig,axes = plt.subplots(2,2,figsize=(11.5,6.6), sharex=True, sharey="row")
    fig.subplots_adjust(left=.085, right=.97, top=.79, bottom=.12, hspace=.22, wspace=.10)
    navy = "#173555"
    colors = ("#006d77","#c3620a","#8e539f","#2467ae","#bb3540")
    fig.text(.085,.94,"Что остаётся после вычитания бокового сигнала",weight="bold",size=17,color=navy)
    fig.text(.085,.89,"Боковая сборка 140 мм, отведение между руками 2×2. За единицу принят отклик между руками до вычитания.",
             size=10,color=navy)
    k = np.linspace(0,3.2,1000)
    for col,uid in enumerate(("У1","У3")):
        ax, low = axes[:,col]
        ref = {r["method"]:r for r in rows("model") if r["uid"]==uid and r["lead"]=="140"}
        t,l = [np.array([float(r[j+"_ohm"]) for j in "SLFH"]) for r in rows("leads")
               if r["uid"]==uid and r["lead"]=="140"]
        r = 1 - np.outer(l/t,k)
        ks,km = [float(ref[name]["k1"]) for name in ("soft","minimax")]
        bound = float(ref["minimax"]["worst_fraction"])
        v = 1 - k*(1-float(ref["soft"]["V_4096_fraction"]))/ks
        for a in ax,low:
            a.spines[:].set_visible(False)
            a.tick_params(length=0,pad=6,colors=navy,labelsize=9)
            a.grid(axis="y",color="#d9e3ea",lw=.8)
            a.set_xlim(0,3.2)
            a.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}".replace(".",",")))
            a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}".replace(".",",")))
            a.axvline(ks,ls=":",color=colors[0],lw=1.5)
            a.axvline(km,ls="--",color=navy,lw=1)
        ax.set_title(uid,loc="left",weight="bold",color=navy,fontsize=12)
        ax.set_ylim(-2.27,1.14)
        ax.set_yticks([-2,-1,0,1])
        ax.axhline(0,color=navy,lw=.9)
        for i,(values,name) in enumerate(zip([*r,v],["Мягкие ткани","Лёгкие","Жировая ткань","ρ сердца","Объём сферы"])):
            ax.plot(k,values,label=name,color=colors[i],lw=2,ls="--" if i>=3 else "-")
        low.plot(k, np.max(abs(r[:3]),axis=0),color=navy,lw=2.3)
        low.scatter([km],[bound],s=40,color=navy,zorder=3)
        low.annotate(f"Минимум {bound*100:.1f} %".replace(".",","),(km,bound),
                     xytext=(-12,41),textcoords="offset points",ha="right" if col else "center",color=navy,
                     bbox=dict(facecolor="white",edgecolor="none",alpha=.85),fontsize=10)
        low.set_ylim(0,2.25)
        low.set_yticks([0,.5,1,1.5,2])
        low.set_xlabel("Коэффициент вычитания k",color=navy,labelpad=9)
    axes[0,0].set_ylabel("Доля со знаком",color=navy)
    axes[1,0].set_ylabel("Наибольший модуль\nдоли по трём тканям",color=navy)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.56,.876),
               ncol=5,frameon=False,fontsize=9.5)
    fig.savefig(HERE/"residuals.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    draw()
