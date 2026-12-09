"""Plot the measured CT and November electrical changes on their own time axes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase_direction import HERE, phase, reference


def main():
    train,test = phase.load_ct()
    chamber = phase.fit_map(train)
    signals = {s.posture:s for s in phase.november_signals() if s.size==100}
    elapsed = phase.table(HERE/"clock_wave_early.local.csv")
    contrasts = phase.table(HERE/"clock_contrasts.csv")
    colors = {"lying":"#bc512b","seated":"#256183"}
    names = {"lying":"Лёжа","seated":"Сидя"}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.2,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True})
    fig,(ct,pct,ms)=plt.subplots(1,3,figsize=(13.25,5.05),gridspec_kw={"width_ratios":[.85,1.12,1.14]})
    fig.subplots_adjust(left=.06,right=.986,bottom=.24,top=.75,wspace=.31)
    fig.suptitle("Один участок сердечного цикла на КТ и на ТТРКГ Ника",fontsize=17,y=.965)
    fig.text(.5,.856,"Три фазы второго КТ-цикла. Сидя — 10 электрических циклов, лёжа — 6. Руки и спина записаны одновременно, КТ — в другом сеансе.",
             ha="center",fontsize=10,color="#495563")
    for ax in (ct,pct,ms):
        ax.axhline(0,color="#7a8591",lw=.8)
        ax.grid(axis="y",color="#e2e6e9",linewidth=.7)
    ticks = np.array(phase.TEST)
    ct.plot(ticks,reference(test,"whole_heart_volume_mL")-chamber.whole0,"D--",label="Целое сердце",
            color="#707986",lw=1.6,ms=5)
    ct.plot(ticks,reference(test,"LV_volume_mL")-chamber.lv0,"o-",label="Левый желудочек",
            color="#243b51",lw=2,ms=6)
    ct.set(title="Объёмы по КТ",xlabel="Доля R–R, %",ylabel="Изменение объёма, мл",xticks=ticks,
           xlim=(-.5,23),ylim=(-22,52))
    handles, labels = ct.get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,loc="lower left",bbox_to_anchor=(.058,.032),ncol=1,fontsize=9)
    for pose in ("seated","lying"):
        signal = signals[pose]
        wave = signal.arm-signal.arm[28]
        pct.plot(phase.GRID*100,wave,label=names[pose],lw=2,color=colors[pose])
        pct.scatter(ticks,wave[ticks*2],color=colors[pose],s=24,zorder=3)
        data = [r for r in elapsed if r["posture"]==pose]
        tx,median,q25,q75 = (reference(data,k) for k in ("ms_from_qrs","median_mohm","q25_mohm","q75_mohm"))
        ms.fill_between(tx,q25,q75,color=colors[pose],alpha=.14,lw=0)
        ms.plot(tx,median,lw=2,color=colors[pose])
        pts = [r for r in contrasts if r["channel"]=="arm" and r["clock"]=="ms_from_qrs"
               and r["posture"]==pose and r["from_cycle"]=="0"]
        ms.scatter(reference(pts,"to_ms_median"),reference(pts,"delta_mohm"),color=colors[pose],s=24,zorder=3)
    pct.axvline(14,color="#7a8591",lw=.8,ls=":")
    ms.axvline(train[0]["rr_interval_ms"]*.14,color="#7a8591",lw=.8,ls=":")
    pct.set(title="ТТРКГ по доле каждого R–R",xlabel="Доля электрического R–R, %",ylabel="Изменение импеданса, мОм",
            xlim=(0,42),xticks=[1,11,21,30,40])
    ms.set(title="ТТРКГ по времени от QRS",xlabel="Время от электрической метки, мс",ylabel="Изменение импеданса, мОм",
           xlim=(0,380),xticks=[0,80,160,240,320])
    limits=[min(pct.get_ylim()[0],ms.get_ylim()[0]),max(pct.get_ylim()[1],ms.get_ylim()[1])]
    pct.set_ylim(limits)
    ms.set_ylim(limits)
    handles, labels = pct.get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,loc="lower left",bbox_to_anchor=(.35,.055),ncol=2,fontsize=9)
    fig.text(.635,.073,"Точки соответствуют трём фазам КТ. Заливка охватывает\n"
             "средние 50 % циклов. Опора для двух шкал ТТРКГ —\n"
             "14 % собственного R–R и 115,08 мс от QRS соответственно.",
             fontsize=9,ha="left",va="center",color="#495563")
    fig.savefig(HERE/"direction_by_phase.png",dpi=165,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
