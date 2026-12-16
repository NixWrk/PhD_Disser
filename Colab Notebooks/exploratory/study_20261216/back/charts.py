"""Русские графики для показа. Сохранение изображений и чисел только в private/."""
from signals import OUT, SUBJECTS, POSITIONS, table, write, dump, check, sha, np
from pathlib import Path
from functools import lru_cache
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter
import fitz

plt.rcParams.update({"font.family":"Segoe UI","font.size":13.6,"pdf.fonttype":42,"axes.unicode_minus":True,
                     "axes.spines.right":False,"axes.spines.top":False,"axes.spines.left":False,
                     "axes.spines.bottom":False,"path.simplify":False,"savefig.transparent":False,
                     "xtick.color":"#435968","ytick.color":"#435968","text.color":"#122E42"})
PAPER="#FAFCFC"
INK="#122E42"
SUB="#496173"
TEAL="#00796E"
ARMS="#B55020"
BLUE="#355EA0"
GOLD="#A0660B"
RED="#A23839"
GRID="#DAE4E6"
RULE="#C9D8DD"
GREY="#748590"
PURPLE="#744C93"
BAND="#E5F3F0"
PALE="#F0F5F6"
POSE={"seated":"сидя","lying":"лёжа"}
FIGS=OUT/"figures"
SIZE=(1600,900)
FS=1000


def fmt(value,n=2,signed=False):
    if value in ("",None):
        return "—"
    text = format(float(value),("+" if signed else "")+"."+str(n)+"f")
    return text.replace(".",",").replace("-","−")


def text(fig,x,y,s,px=21,c=INK,bold=False,align="left"):
    return fig.text(x/1600,1-y/900,s,color=c,size=px*.72,weight="bold" if bold else "normal",
                    ha=align,va="center",parse_math=False)


def rule(fig,x,y,w,c=RULE,thick=1):
    fig.add_artist(Line2D([x/1600,(x+w)/1600],[1-y/900]*2,transform=fig.transFigure,
                          color=c,linewidth=thick*.72,solid_capstyle="butt",zorder=-1))


def square(fig,x,y,w,h,c):
    fig.add_artist(Rectangle((x/1600,1-(y+h)/900),w/1600,h/900,
                   transform=fig.transFigure,color=c,linewidth=0,zorder=-2))


def start(num,section,title,subtitle):
    fig=plt.figure(figsize=(16,9),dpi=100,facecolor=PAPER)
    square(fig,50,31,34,6,TEAL)
    text(fig,98,33,"«СКОРПИОН»    /    100 кГц     ·     19.11.2026",18,TEAL,True)
    text(fig,1549,33,section.upper()+"     /     "+str(num).zfill(2),18,SUB,True,"right")
    text(fig,48,88,title,43,INK,True)
    text(fig,50,140,subtitle,22,SUB)
    rule(fig,50,171,1500,INK,1.3)
    return fig


def bottom(fig,main,note,warning=False):
    rule(fig,50,790,1500)
    text(fig,50,823,main,22,RED if warning else INK,True)
    text(fig,50,862,note,19,SUB)


def axes(fig,x,y,w,h):
    return fig.add_axes((x/1600,1-(y+h)/900,w/1600,h/900),facecolor="none")


def frame(ax,ylim,xticks=range(9),labels=True,decimals=0,xlim=(0,8),yticks=None):
    ax.set_xlim(*xlim)
    ax.set_ylim(-ylim,ylim)
    ax.set_xticks(list(xticks))
    ax.set_yticks(yticks if yticks is not None else [-ylim,0,ylim])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,i:fmt(v,decimals)))
    ax.tick_params(length=0,pad=6,labelsize=12.8,labelbottom=labels)
    ax.set_axisbelow(True)
    ax.grid(which="major",axis="both",color=GRID,linewidth=.7)
    ax.axhline(0,color="#A9BDC4",linewidth=.9)


def wave(ax,t,y,c,w=1.1,marker=None):
    a,b=ax.get_ylim()
    check(np.isfinite(y).all() and np.min(y)>a and np.max(y)<b,"clipped trace")
    ax.plot(t,y,color=c,lw=w,solid_joinstyle="round",solid_capstyle="round",
            marker=marker,ms=3.0)


def load():
    items = table(OUT/"signals.csv")
    match = {(r["trial"],int(r["channel"])):r for r in table(OUT/"paired.csv")}
    return {(r["subject"],r["posture"],int(r["mm"]),int(r["channel"]),r["pair"]):
            match.get((r["trial"],int(r["channel"])),r) for r in items}


@lru_cache(maxsize=32)
def samples(trial):
    return np.genfromtxt(OUT/"curves"/(trial+".csv"),delimiter=",",names=True)


def get(data,s,pos,size,ch=1,pair="back_arm"):
    return data[s,pos,size,ch,pair]


def interval(r):
    return str(int(float(r["start_s"])))+"–"+str(int(float(r["end_s"])))+" с"


def subject(s):
    return "У"+s[1]


def raw_view(data,pos,num):
    seated=pos=="seated"
    fig=start(num,"Исходный сигнал","Правое заднее отведение "+POSE[pos],
              "Отклонение от медианы окна, мОм    ·    Без фильтрации    ·    8 с предполагаемой задержки на вдохе    ·    1 000 отсчётов/с")
    for j,s in enumerate(SUBJECTS):
        for k,size in enumerate((100,200)):
            l,y=50+j*769,204+k*287
            r=get(data,s,pos,size)
            q=samples(r["trial"])
            bad=int(r["common"])<5
            text(fig,l,y,subject(s)+"   /   "+str(size)+" мм",26,INK,True)
            text(fig,l+224,y,interval(r),20,SUB)
            text(fig,l+731,y,"Медиана   "+fmt(r["median_ohm"],3)+" Ом",22,TEAL,True,"right")
            ax=axes(fig,l+62,y+39,661,174)
            limit=60 if seated else 250 if bad else 100
            frame(ax,limit,yticks=[-limit,-limit/2,0,limit/2,limit] if not bad else None)
            wave(ax,q["elapsed_s"],q["bei1_centred_mohm"],TEAL,.88)
            if bad:
                text(fig,l+423,y,"Шкала ±250",18,RED,True,"center")
    text(fig,800,762,"Время от начала окна, с",20,SUB,False,"center")
    if seated:
        bottom(fig,"Каждая кривая взята из отдельной пробы. Масштаб одинаков во всех четырёх окнах.",
               "На спине записывали канал BEI1, одновременно на руках — BEI2. Над каждой осью указан интервал от начала своего файла.")
    else:
        bottom(fig,"У2, 100 мм. При большом дрейфе уровня пригодны только 3 общих цикла. Пульсовой оценки нет.",
               "Для этого окна пределы расширены до ±250 мОм. В остальных окнах ±100 мОм. Медианы приведены по всем 8 000 отсчётам.",True)
    return fig


def paired_view(data,pos,num):
    fig=start(num,"Синхронные каналы","Спина и руки в одной пробе "+POSE[pos],
              "Пульсовая составляющая, мОм    ·    Полоса 0,7–12 Гц    ·    Сверху — правая сторона спины, снизу — руки    ·    Время от начала окна, с")
    for j,s in enumerate(SUBJECTS):
        for k,size in enumerate((100,200)):
            l,y=50+j*769,203+k*300
            r=get(data,s,pos,size)
            q=samples(r["trial"])
            n=int(r["common"])
            bad=n<5
            text(fig,l,y,subject(s)+"  /  "+str(size)+" мм",24,INK,True)
            text(fig,l+189,y,interval(r),19,SUB)
            text(fig,l+727,y,("3 общих цикла   ·   без оценки" if bad else
                                f"{n} общих циклов" if n>=5 else ""),20,RED if bad else SUB,True,"right")
            for c,color in ((1,TEAL),(2,ARMS)):
                rec=get(data,s,pos,size,c)
                top=y+32+(c-1)*105
                ax=axes(fig,l+187,top,537,82)
                frame(ax,100 if bad and c==1 else 35 if c==1 else 90,labels=c==2)
                if not bad:
                    for m in range(1,n+1):
                        keep=np.flatnonzero(q["paired_cycle"]==m)
                        check(len(keep)>0,"absent accepted interval")
                        ax.axvspan(keep[0]/FS,(keep[-1]+1)/FS,color=BAND,zorder=-1,lw=0)
                        ax.axvline(keep[0]/FS,color="#A4CFC9",lw=.72)
                wave(ax,q["elapsed_s"],q[f"bei{c}_pulse_mohm"],GREY if bad else color,1.3)
                text(fig,l,top+24,"Спина" if c==1 else "Руки",20,GREY if bad else color,True)
                text(fig,l,top+57,fmt(rec["median_ptp_mohm"],1)+(" мОм" if not bad else ""),18,INK)
    bottom(fig,"Подсветка показывает принятые в обоих каналах циклы. Слева — медиана их размахов.",
           "Шкалы различаются. Для спины ±35 мОм, для рук ±90 мОм."+
           (" В сером окне У2 на спине ±100 мОм. Требуется от 5 циклов." if pos=="lying" else
            " Записи 100 и 200 мм получены в разное время."))
    return fig


def summaries(data,num):
    fig=start(num,"Разброс по циклам","Размах сигнала справа на спине",
              "Медиана и межквартильный интервал размахов, мОм    ·    Для каждого цикла взята разность максимума и минимума")
    order=[(s,p,n) for s in SUBJECTS for p in POSITIONS for n in (100,200)]
    for x,head in [(50,"Проба"),(360,"Размах, мОм"),(886,"Медиана [Q1–Q3]"),(1205,"Циклы"),(1355,"Смена полосы")]:
        text(fig,x,203,head,20,SUB,True)
    for i in [0,2,4,6]:
        if i%4==0:square(fig,47,238+60*i,1506,116,PALE)
    ax=axes(fig,360,235,480,480)
    ax.set(xlim=(0,60),ylim=(7.5,-.5),yticks=[],xticks=range(0,61,10))
    ax.grid(axis="x",color=GRID)
    ax.tick_params(length=0,pad=8)
    for i,(s,p,n) in enumerate(order):
        r=get(data,s,p,n)
        col=TEAL if p=="seated" else BLUE
        y=265+60*i
        text(fig,52,y,subject(s),21,INK,True)
        text(fig,119,y,POSE[p],21,col)
        text(fig,237,y,str(n)+" мм",20,INK,True)
        text(fig,1240,y,r["common"],22,INK,True,"center")
        if not r["median_ptp_mohm"]:
            text(fig,884,y,"Меньше 5 циклов",20,RED,True)
            text(fig,1430,y,"—",20,SUB,False,"center")
            ax.text(1,i,"Оценка исключена",color=RED,va="center",fontsize=14)
            continue
        a,m,b=[float(r[name]) for name in ("q25_mohm","median_ptp_mohm","q75_mohm")]
        check(0<=a<=m<=b<=60,"range")
        ax.plot([a,b],[i,i],color=col,lw=4.5,solid_capstyle="butt")
        ax.plot([a,b],[i,i],"|",color=col,ms=13,mew=1.5)
        ax.plot([m],[i],"o",color=col,ms=8.5,mec=PAPER,mew=1.)
        text(fig,886,y,fmt(m,1)+"   ["+fmt(a,1)+"–"+fmt(b,1)+"]",21,INK,True)
        diff=float(r["filter_change_pct"])
        text(fig,1430,y,fmt(diff,1)+" %",21,RED if diff>20 else SUB,diff>20,"center")
    bottom(fig,"При 200 мм размах больше во всех трёх сопоставимых парах. В каждой позе и при каждом размере проведена одна проба.",
           "Справа — максимальное изменение медианы при смене полосы на тех же циклах. Красным выделено изменение свыше 20 %.")
    return fig


def extra140(data,num):
    fig=start(num,"Дополнительные пробы","Задняя сборка 140 мм в паре с ТТРКГ",
              "Справа на спине, мОм    ·    Полоса 0,7–12 Гц    ·    Одинаковые пределы осей    ·    Число циклов относится к обоим каналам")
    for j,s in enumerate(SUBJECTS):
        for k,pos in enumerate(POSITIONS):
            l,y=50+j*769,205+k*286
            r=get(data,s,pos,140)
            q=samples(r["trial"])
            text(fig,l,y,subject(s)+"   /   "+POSE[pos],24,INK,True)
            text(fig,l+195,y,interval(r)+"   ·   "+r["common"]+" цикл.",19,SUB)
            text(fig,l+725,y,"Размах   "+fmt(r["median_ptp_mohm"],1)+" мОм",21,TEAL,True,"right")
            ax=axes(fig,l+62,y+38,661,177)
            frame(ax,25)
            wave(ax,q["elapsed_s"],q["bei1_pulse_mohm"],TEAL,1.35)
    text(fig,800,765,"Время от начала окна, с",20,SUB,False,"center")
    bottom(fig,"В четырёх окнах пригодны от 5 до 10 общих циклов. У У2 лёжа оценка зависит от полосы фильтра.",
           "Сборка 140 мм не входит в набор сопоставлений серии III. К этим сигналам не подставляли расчёты для других размеров.")
    return fig


def bilateral(data,num):
    fig=start(num,"Двусторонние пробы","Два задних отведения одновременно, сидя",
              "Пульсовая составляющая, мОм    ·    Полоса 0,7–12 Гц    ·    В каждом окне одновременно записаны правая и левая стороны спины.")
    for j,s in enumerate(SUBJECTS):
        for k,size in enumerate((100,140,200)):
            l,y=50+j*769,201+k*191
            r=get(data,s,"seated",size,1,"bilateral")
            a=get(data,s,"seated",size,2,"bilateral")
            q=samples(r["trial"])
            text(fig,l,y,subject(s)+"  /  "+str(size)+" мм",22,INK,True)
            text(fig,l+176,y,interval(r)+"  ·  "+r["common"]+" цикл.",18,SUB)
            text(fig,l+541,y,"Справа  "+fmt(r["median_ptp_mohm"],1),19,TEAL,True,"right")
            text(fig,l+726,y,"Слева  "+fmt(a["median_ptp_mohm"],1),19,BLUE,True,"right")
            ax=axes(fig,l+55,y+28,669,112)
            frame(ax,25,labels=k==2)
            wave(ax,q["elapsed_s"],q["bei1_pulse_mohm"],TEAL,1.3)
            wave(ax,q["elapsed_s"],q["bei2_pulse_mohm"],BLUE,1.05)
    text(fig,800,763,"Время от начала окна, с",20,SUB,False,"center")
    bottom(fig,"Числа над графиками — медианы размахов, мОм. Канал BEI2 здесь соответствует левой стороне спины.",
           "Эти пробы проводили отдельно от ТТРКГ. У У2 лёжа для 100 мм не удалось выделить сопоставимое окно задержки.")
    return fig


def artifact(data,num):
    fig=start(num,"Контроль качества","Почему исключена задняя сборка 60 мм",
              "BEI1 в паре с ТТРКГ    ·    Первые 40 мс каждого окна    ·    Вычтена медиана за 8 с    ·    Точки — отдельные отсчёты, Ом")
    for j,s in enumerate(SUBJECTS):
        for k,pos in enumerate(POSITIONS):
            l,y=50+j*769,203+k*288
            r=get(data,s,pos,60)
            q=samples(r["trial"])
            text(fig,l,y,subject(s)+"   /   "+POSE[pos],23,INK,True)
            text(fig,l+205,y,interval(r),19,SUB)
            text(fig,l+725,y,"Чередование   "+fmt(float(r["even_odd_half_mohm"])/1000,3)+" Ом",21,RED,True,"right")
            ax=axes(fig,l+62,y+37,661,174)
            frame(ax,2,range(0,41,5),xlim=(0,40),yticks=(-2,-1,0,1,2))
            wave(ax,np.arange(40),q["bei1_centred_mohm"][:40]/1000,RED,1.05,"o")
    text(fig,800,757,"Время от начала окна, мс",20,SUB,False,"center")
    bottom(fig,"Сидя у каждого участника принят один общий цикл, лёжа ни одного. Размах пульса не оценивали.",
           "Чередование — половина модуля разности медиан чётных и нечётных отсчётов за 8 с. Источник помехи не установлен.",True)
    return fig


def rows8():
    return [(s,p,n) for s in SUBJECTS for n in (100,200) for p in POSITIONS]


def model_plot(data,num):
    fig=start(num,"Уровень импеданса","Расчёт и запись в одной и той же паре отведений",
              "Медиана записи за 8 с и расчёт на сетке L2, Ом    ·    Разность = расчёт − запись    ·    Одна КТ на участника для обеих поз")
    for x,label in ((50,"Проба"),(339,"Правая сторона спины, Ом"),(987,"ТТРКГ на руках, Ом")):
        text(fig,x,203,label,23,INK,True)
    for i,(s,p,n) in enumerate(rows8()):
        y=301+55*i
        if i%4==0:square(fig,48,y-27,1502,108,PALE)
        text(fig,53,y,subject(s),21,INK,True)
        text(fig,118,y,str(n)+" мм",20,INK,True)
        text(fig,226,y,POSE[p],20,SUB)
    for k,(x,col) in enumerate(((337,TEAL),(986,ARMS)),1):
        for xx,name,c in [(x+342,"Запись",col),(x+445,"Расчёт",INK),(x+562,"Разность",SUB)]:
            text(fig,xx,249,name,18,c,True,"right")
        ax=axes(fig,x,273.5,238,440)
        ax.set(xlim=(0,80) if k==1 else (0,120),ylim=(7.5,-.5),yticks=[],xticks=range(0,81,20) if k==1 else range(0,121,30))
        ax.grid(axis="x",color=GRID)
        ax.tick_params(length=0,pad=7)
        for i,(s,p,n) in enumerate(rows8()):
            r=get(data,s,p,n,k)
            a,b=float(r["median_ohm"]),float(r["z_ohm"])
            ax.plot([a,b],[i,i],color="#93A9B2",lw=2.3,zorder=3)
            ax.plot(a,i,"o",ms=9,mec=PAPER,mew=.7,color=col,zorder=4)
            ax.plot(b,i,"|",ms=16,mew=2.4,color=INK,zorder=5)
            y=301+55*i
            for xx,v,c in [(x+342,fmt(a),col),(x+445,fmt(b),INK),(x+562,fmt(b-a,2,True),INK)]:
                text(fig,xx,y,v,20,c,True,"right")
    bottom(fig,"У2, 200 мм сидя. Расчёт ниже записи на спине на 0,66 Ом и выше на руках на 60,35 Ом.",
           "Цветная точка — запись, тёмная черта — расчёт. Свойства тканей заданы. Физическая калибровка и совпадение позы с КТ не установлены.")
    return fig


def grid_plot(data,num):
    fig=start(num,"Контроль погрешностей","Расхождения в правом заднем отведении",
              "Восемь проб    ·    В каждом столбце своя шкала    ·    Положительная разность означает увеличение величины")
    for x,h in ((50,"Проба"),(310,"Расчёт − запись"),(664,"Сгущение сетки"),(958,"Доли тканей"),(1253,"Сдвиг окна")):
        text(fig,x,209,h,22,INK,True)
    for x,h in ((310,"L2, Ом"),(664,"L1 → L2, мОм"),(958,"Уточнение долей, мОм"),(1253,"±1 с, модуль, мОм")):
        text(fig,x,246,h,18,SUB)
    for i,(s,p,n) in enumerate(rows8()):
        y=304+53*i
        if i%4==0:square(fig,48,y-26,1503,104,PALE)
        text(fig,53,y,subject(s),20,INK,True)
        text(fig,110,y,str(n)+" мм",19,INK,True)
        text(fig,209,y,POSE[p],19,SUB)
    for x,w,end,field,limits,ticks,col,digits,mult in [
        (310,224,621,"residual_ohm",(-2,15),[-2,0,5,10,15],TEAL,2,1),
        (664,189,926,"mesh_ohm",(-50,50),[-50,0,50],BLUE,1,1000),
        (958,187,1218,"remap_ohm",(0,250),[0,125,250],PURPLE,1,1000),
        (1253,198,1548,"shift_abs_ohm",(0,100),[0,50,100],GOLD,1,1000)]:
        ax=axes(fig,x,277.5,w,424)
        ax.set(xlim=limits,ylim=(7.5,-.5),yticks=[],xticks=ticks)
        ax.grid(axis="x",color=GRID)
        ax.axvline(0,color="#8FA7B0",lw=1)
        ax.tick_params(length=0,pad=7)
        for i,(s,p,n) in enumerate(rows8()):
            r=get(data,s,p,n)
            v=float(r[field])*mult
            check(limits[0]<=v<=limits[1],"scale")
            ax.plot([0,v],[i,i],color=col,lw=3)
            ax.plot(v,i,"o",ms=6,color=col)
            text(fig,end,304+53*i,fmt(v,digits,field!="shift_abs_ohm"),20,col,True,"right")
    text(fig,50,760,"Сначала доли тканей наследовали с L1, затем на той же сетке L2 заново определили по КТ. Изменения приведены раздельно.",19,SUB)
    bottom(fig,"Сдвиг окна характеризует выбор участка записи. Абсолютная погрешность прибора неизвестна.",
           "На расхождение могут влиять поза, дыхание, геометрия, свойства тканей и измерительный тракт. Складывать значения четырёх столбцов нельзя.")
    return fig


def sensitivities(data,num):
    fig=start(num,"Расчётная чувствительность","Как меняется отклик при изменении свойств ткани",
              "Линейное изменение Z, мОм, при увеличении ln ρ одной области на 0,001    ·    Форма сердца и остальных тканей фиксирована")
    order=[(s,n,c) for s in SUBJECTS for n in (100,200) for c in (1,2)]
    for i,(s,n,c) in enumerate(order):
        y=303+53*i
        if i%4==0:square(fig,48,y-26,1502,104,PALE)
        text(fig,53,y,subject(s),20,INK,True)
        text(fig,109,y,str(n)+" мм",19,SUB)
        text(fig,206,y,"Спина" if c==1 else "Руки",20,TEAL if c==1 else ARMS,True)
    text(fig,51,209,"Пара и канал",22,INK,True)
    for i,(part,name,high,dec) in enumerate([
        ("soft","Мягкие ткани",80,2),("fat","Жир",30,2),("lung","Лёгкие",7,2),
        ("bone","Кость",2,3),("heart","Сердце",.4,3)]):
        x=310+i*251
        text(fig,x,209,name,22,INK,True)
        text(fig,x,246,"0–"+fmt(high,int(high<1))+" мОм",18,SUB)
        ax=axes(fig,x,276.5,138,424)
        ax.set(xlim=(0,high),ylim=(7.5,-.5),xticks=[0,high/2,high],yticks=[])
        ax.tick_params(labelbottom=False,length=0)
        ax.grid(axis="x",color=GRID)
        for j,(s,n,c) in enumerate(order):
            v=float(get(data,s,"seated",n,c)["J_"+part+"_ohm"])
            check(0<v<high,"sensitivity scale")
            col=TEAL if c==1 else ARMS
            ax.barh([j],[v],height=.29,color=col,zorder=2)
            text(fig,x+222,303+53*j,fmt(v,dec),20,INK,True,"right")
    text(fig,50,752,"У каждого столбца своя шкала. Мягкие ткани без отдельно выделенной жировой ткани включают продолжения рук.",20,SUB)
    ratios = [float(get(data,s,"seated",200)["J_heart_ohm"])/float(get(data,s,"seated",100)["J_heart_ohm"]) for s in SUBJECTS]
    bottom(fig,"На спине чувствительность к ρ сердца при 200 мм выше, чем при 100 мм, в "+fmt(ratios[0])+" раза у У1 и в "+fmt(ratios[1])+" раза у У2.",
           "Локальные производные серии III на сетке L2. Относительные изменения ρ в живых тканях неизвестны. Долю ткани в пульсе по этим числам определить нельзя.")
    return fig


def median_pulses(data,num):
    fig=start(num,"Форма пульсовой волны","Временной профиль сигнала на спине",
              "Изменение от начала цикла, мОм    ·    Медиана и полоса от 25-го до 75-го процентиля    ·    Время выражено в процентах длительности цикла")
    for j,s in enumerate(SUBJECTS):
        for k,size in enumerate((100,200)):
            l,y=50+j*769,204+k*285
            text(fig,l,y,subject(s)+"   /   "+str(size)+" мм",24,INK,True)
            ax=axes(fig,l+62,y+35,661,174)
            ax.set(ylim=(-55,20),xlim=(0,100),yticks=(-50,-25,0,20),xticks=[0,20,40,60,80,100])
            ax.set_axisbelow(True)
            ax.tick_params(length=0,pad=6,labelsize=12.8)
            ax.grid(color=GRID,linewidth=.7)
            ax.axhline(0,color="#9CAFB8",lw=.8)
            for h,(pos,col) in enumerate(zip(POSITIONS,(TEAL,BLUE))):
                r=get(data,s,pos,size)
                ok=bool(r["median_ptp_mohm"])
                note=POSE[pos].capitalize()+"   ·   "+(r["common"]+" цикл." if ok else "нет оценки")
                text(fig,l+475+h*252,y,note,20,col if ok else RED,True,"right")
                if not ok:
                    continue
                p=np.genfromtxt(OUT/"curves"/(r["trial"]+"_phase.csv"),delimiter=",",names=True)
                low,mid,high=[p["bei1_"+v+"_mohm"] for v in ("p25","median","p75")]
                check(low.min()>-55 and high.max()<20,"phase scale")
                ax.fill_between(p["phase_pct"],low,high,color=col,alpha=.16,lw=0)
                wave(ax,p["phase_pct"],mid,col,2)
    text(fig,800,762,"От одного комплекса QRS до следующего, %",20,SUB,False,"center")
    bottom(fig,"У2, 100 мм сидя. Автоматические метки ЭКГ двух каналов расходятся. Лёжа при 100 мм общих циклов недостаточно.",
           "Начало и конец цикла определены по ЭКГ. В каждой пробе своя шкала времени. По совпадению кривых нельзя установить источник пульса.")
    return fig


def render():
    FIGS.mkdir(exist_ok=True)
    data=load()
    pages=[
        ("seated_raw",lambda i:raw_view(data,"seated",i)),
        ("lying_raw",lambda i:raw_view(data,"lying",i)),
        ("seated_pulse",lambda i:paired_view(data,"seated",i)),
        ("lying_pulse",lambda i:paired_view(data,"lying",i)),
        ("phase",lambda i:median_pulses(data,i)),
        ("pulse_spread",lambda i:summaries(data,i)),
        ("model_observed",lambda i:model_plot(data,i)),
        ("grid_window",lambda i:grid_plot(data,i)),
        ("sensitivity",lambda i:sensitivities(data,i)),
        ("bilateral",lambda i:bilateral(data,i)),
        ("size140",lambda i:extra140(data,i)),
        ("size60",lambda i:artifact(data,i))]
    items=[]
    doc=OUT/"back_19_11.pdf"
    with PdfPages(doc,metadata={"Title":"Записи со спины и проверка модели. 19.11.2026",
                                "Author":"","CreationDate":None,"ModDate":None}) as pdf:
        for i,(key,fn) in enumerate(pages,1):
            fig=fn(i)
            fig.canvas.draw()
            renderer=fig.canvas.get_renderer()
            ranges=[t.get_window_extent(renderer) for t in fig.texts]
            for j,box in enumerate(ranges):
                check(box.x0>12 and box.x1<1588 and box.y0>12 and box.y1<888,
                      (key,"outside",fig.texts[j].get_text(),box.x1))
                for k,prev in enumerate(ranges[:j]):
                    if box.overlaps(prev):
                        raise ValueError((key,fig.texts[k].get_text(),fig.texts[j].get_text(),"overlap"))
            file=FIGS/f"{i:02d}_{key}.png"
            fig.savefig(file,dpi=150,facecolor=PAPER)
            pdf.savefig(fig,facecolor=PAPER)
            items.append(dict(page=i,figure=file.name,sha256=sha(file)))
            plt.close(fig)
    with fitz.open(doc) as saved:
        check(len(saved)==len(items),"PDF length")
        for i,page in enumerate(saved):
            check(page.rect.width/page.rect.height==16/9 and "СКОРПИОН" in page.get_text(),"PDF size or text")
    dump(OUT/"figures.json",dict(images=items,pdf_sha=sha(doc)))
    print("verified",len(items),"pages",len(items),"PNG",sha(doc))


if __name__=="__main__":
    render()
