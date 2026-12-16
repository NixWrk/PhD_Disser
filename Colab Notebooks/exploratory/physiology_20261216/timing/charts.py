"""Частные листы 16:9. Общая ось времени для двух сеансов, без растяжения циклов."""
from recordings import OUT, HERE, check, sha, dump, table
from precision import verify_inputs, TEST
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.lines import Line2D
import numpy as np
from pathlib import Path

NAVY = "#122e48"
TEAL = "#006c68"
BLUE = "#2357a0"
OCHRE = "#a5440b"
SLATE = "#455e70"
GRID = "#d5dfe6"
BG = "#fbfcfd"
FIGS = OUT/"figures"
mpl.rcParams.update({"font.family":"Segoe UI", "pdf.fonttype":42, "axes.unicode_minus":True,
                     "axes.labelcolor":NAVY, "xtick.color":SLATE, "ytick.color":SLATE,
                     "font.size":13, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.spines.left":False, "axes.spines.bottom":False,
                     "xtick.major.size":0,"ytick.major.size":0})
FIRST = ["U1_lying_back_arm_100","U1_lying_back_arm_200","U2_014","U2_013",
         "U2_seated_back_arm_100","U2_seated_back_arm_200"]


def num(x,prec=1):
    return f"{float(x):.{prec}f}".replace(".",",").replace("-","−")


def text(fig,x,y,s,size=16,c=NAVY,bold=False,anchor="left",limit=1540):
    t = fig.text(x/1600,1-y/900,s,va="center",ha=anchor,color=c,
                 weight="bold" if bold else "normal",fontsize=size)
    bounds = t.get_window_extent(fig.canvas.get_renderer())
    check(bounds.x1<=limit+1 and bounds.x0>=20 and bounds.y0>=5 and bounds.y1<=895, f"label: {s}")


def line(fig, y, x=60, end=1540):
    fig.add_artist(Line2D([x/1600,end/1600],[1-y/900]*2,transform=fig.transFigure,
                          color=GRID,lw=1))


def base(title,tag,description):
    fig = plt.figure(figsize=(16,9),dpi=100,facecolor=BG)
    text(fig,60,44,tag,15,TEAL,True)
    text(fig,1540,44,"«СКОРПИОН»    /    100 кГц",15,SLATE,True,"right")
    text(fig,58,100,title,28,NAVY,True)
    text(fig,60,152,description,16,SLATE)
    line(fig,187)
    return fig


def lead(v):
    if v=="arms":
        return "ТТРКГ с рук"
    if v.startswith("teps"):
        return "ТЕПС-"+v[4:]
    return ("Спина справа, " + v[5:] if v.startswith("right") else "Спина слева, " +v[4:])+" мм"


def span(r,key,p=1):
    return num(r[key+"_med"],p)+"   ["+num(r[key+"_q25"],p)+"–"+num(r[key+"_q75"],p)+"]"


def ribbon(fig,top,h,ms,ys,color,label,ticks=False,marks=False):
    ax = fig.add_axes([128/1600,(900-top-h)/900,895/1600,h/900],facecolor=BG)
    q25,m,q75 = np.percentile(ys,[25,50,75],axis=0)
    ax.set_xlim(-100,650)
    dy = np.ptp(ys)
    ax.set_ylim(np.min(ys)-.08*dy,np.max(ys)+.08*dy)
    ax.set_xticks(np.arange(-100,651,100))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5 if marks else 3,steps=[1,2,2.5,5,10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}".replace(".",",").replace("-","−")))
    ax.tick_params(axis="both",labelsize=13,pad=6)
    ax.tick_params(axis="x",labelbottom=ticks)
    ax.grid(which="major",color=GRID,linewidth=.7)
    ax.axhline(0,color="#8ca2b0",lw=.9)
    ax.axvline(0,color=OCHRE,ls="--",lw=1.6)
    ax.set_ylabel(label,fontsize=15,labelpad=9)
    for y in ys:
        ax.plot(ms,y,color=color,lw=.9,alpha=.21)
    ax.fill_between(ms,q25,q75,color=color,alpha=.24,lw=0)
    ax.plot(ms,m,color=color,lw=2.65)
    if marks:
        idx = np.argmin(ys[:,ms>=0],axis=1)+np.count_nonzero(ms<0)
        ax.scatter(ms[idx],ys[np.arange(len(idx)),idx],s=22,color=OCHRE,lw=.5,
                   edgecolors="white",zorder=8)
    if ticks:
        ax.set_xlabel("Время от метки R*, мс",fontsize=15,labelpad=6)


def record_sheet(c,s,p):
    trial = c["trial"]
    subject = c["subject"].replace("U","У")
    pos = {"lying":"лёжа","seated":"сидя","unspecified":"проба "+c["record"]}[c["posture"]]
    title = f'{subject}, {pos}    /    {lead(c["bei1"])} и {lead(c["bei2"])}'
    fig = base(title,c["day"]+".2026     /     ПУЛЬСОВОЕ ИЗМЕНЕНИЕ ИМПЕДАНСА",
               "Тонкие линии — отдельные циклы, полоса — 25–75-й процентили, толстая линия — медиана. Точки отмечают минимумы.")
    with np.load(OUT/(trial+".npz")) as w:
        ix = (w["ms"]<=650)
        ms = w["ms"][ix]
        check(ms[0]==-100 and ms[-1]==650, "incomplete common interval")
        ribbon(fig,210,111,ms,w["ecg"][:,ix],SLATE,"ЭКГ, мВ")
        for i,col in enumerate((TEAL,BLUE),1):
            t = 358+(i-1)*200
            r = s[i-1]
            z = w[f"bei{i}"]
            after = w["ms"]>=0
            check(np.all(np.argmin(z[:,after],axis=1)<=650) and
                  np.isclose(np.median(np.argmin(z[:,after],axis=1)),float(r["tmin_ms_med"])),
                  "minimum outside graph")
            ribbon(fig,t,161,ms,z[:,ix],col,"ΔZ, мОм",ticks=i==2,marks=True)
            text(fig,1070,t+6,lead(r["lead"]),18,col,True)
            text(fig,1070,t+43,"Время до минимума, мс",14,SLATE)
            text(fig,1070,t+75,span(r,"tmin_ms"),17,NAVY,True)
            text(fig,1070,t+113,"Размах за полный цикл, мОм",14,SLATE)
            text(fig,1070,t+145,span(r,"ptp_mohm",2),17,NAVY,True)
            line(fig,t-20,1070)
    text(fig,1070,223,f'ЭКГ {c["selected"]}    /    принято {c["used"]} из {c["full"]} циклов',16,NAVY,True)
    pol = "положительный" if c["markers"]==c["positive"] else "отрицательный"
    text(fig,1070,260,f'R* — {pol} пик QRS',14,SLATE)
    note = "Нет совпадений по второй ЭКГ" if c["second_n"]=="0" else (
        f'Две ЭКГ, расхождение до {c["abs_second_max_ms"]} мс')
    text(fig,1070,296,note,14,OCHRE if c["second_n"]=="0" else SLATE)
    line(fig,807)
    if c["record"]=="016":
        caution = "В окне 22–30 с осталось три цикла. Здесь окно шире."
    elif c["condition"]=="sloping_two_leads":
        caution = "В обоих отведениях заметен дрейф."
    elif c["day"]=="19.11" and c["record"].startswith("back_arm") and c["record"].endswith(("100","200")):
        caution = "Контур спины на КТ требует проверки."
    else:
        caution = "Уровень вдоха не подтверждён."
    text(fig,60,837,"Отсчёт ΔZ от R*. Полоса 0,7–12 Гц. Масштаб по вертикали разный.",15,SLATE,True,limit=965)
    text(fig,1540,837,caution,14,OCHRE,anchor="right")
    text(fig,60,873,"Метка R* автоматическая. Задержка тракта неизвестна. В скобках приведены квартили по циклам.",14,SLATE)
    return fig


def tolerance_sheet(rows):
    fig = base("У1 лёжа    /    Повторяемость приращений импеданса",
               "19.11.2026     /     ТТРКГ С РУК И ОТВЕДЕНИЕ СПРАВА НА СПИНЕ",
               "Для каждого цикла сравнили приращения в двух отведениях с их медианами по остальным циклам той же пробы.")
    labels = ["14–23","23–33","33–43","43–53","53–62","62–72","72–82","82–92","1–11","11–21"]
    all_rows = table(OUT/"increments.csv")
    for j,key in enumerate(FIRST[:2]):
        t = 235+j*254
        col = (TEAL,BLUE)[j]
        ax = fig.add_axes([114/1600,(900-t-190)/900,882/1600,190/900],facecolor=BG)
        r = rows[key]
        for ch,direction,c in ((1,-1,col),(2,1,NAVY)):
            y = [float(v["loo_abs_mohm"]) for v in all_rows if v["trial"]==key and int(v["bei"])==ch]
            n = int(r["n"])
            a = np.array(y).reshape(10,n)
            check(len(a)==10,"transitions")
            for h,b in enumerate(a):
                ax.scatter(h+.15*direction+np.linspace(-.08,.08,n),b,s=26,c=c,alpha=.65,lw=0)
                ax.hlines(np.median(b),h+.15*direction-.11,h+.15*direction+.11,lw=2.6,color=c)
        ax.set_yscale("symlog",linthresh=1.,base=10,linscale=.65)
        ax.set_ylim(-.12,53)
        ax.set_yticks([0,1,5,10,40],labels=["0","1","5","10","40"])
        ax.set_xlim(-.48,9.52)
        ax.set_xticks(range(10),labels)
        ax.set_ylabel("Отклонение, мОм",labelpad=9)
        ax.grid(axis="y",color=GRID,zorder=0)
        ax.axhline(1,lw=1.6,color=OCHRE,ls="--",zorder=0)
        ax.axvline(7.5,lw=1.2,color=SLATE)
        ax.tick_params(labelsize=12,pad=6)
        text(fig,1080,t+8,f'Спина, {key[-3:]} мм    /    {r["n"]} циклов',18,col,True)
        text(fig,1080,t+51,"В пределах допуска по обоим каналам",14,SLATE)
        for k,th in enumerate(TEST[:4]):
            text(fig,1080,t+87+k*32,f'±{th} мОм',15,NAVY)
            text(fig,1490,t+87+k*32,f'{r["within_"+str(th)]} из {r["comparisons"]}',16,NAVY,True,"right")
        line(fig,t-20,1080)
    text(fig,547,750,"Границы фаз, % R*–R*     /     слева от черты — первый R–R КТ, справа — второй",14,SLATE,anchor="center")
    line(fig,786)
    text(fig,60,817,"Слева в каждой паре — спина, справа — руки. Точка соответствует циклу, черта — медиане. Пунктир показывает 1 мОм.",14,SLATE)
    text(fig,60,852,"Показан модуль отклонения. Выше 1 мОм шкала логарифмическая. Переходы зависимы. Разброс включает изменения самих сигналов.",14,SLATE)
    return fig


def run():
    verify_inputs()
    FIGS.mkdir(exist_ok=True)
    records = {r["trial"]:r for r in table(HERE/"coverage.csv")}
    values = table(HERE/"summary.csv")
    pairs = {r["trial"]:r for r in table(HERE/"paired.csv")}
    rows = {r["trial"]:r for r in table(HERE/"tolerance.csv")}
    order = FIRST+[k for k in pairs if k not in FIRST]
    pdf = OUT/"timing.pdf"
    files = []
    with PdfPages(pdf,metadata={"Title":"Пульсовое изменение импеданса от метки QRS",
                               "Creator":"Matplotlib","CreationDate":None,"ModDate":None}) as doc:
        for i,key in enumerate(order+["V"],1):
            if key=="V":
                fig = tolerance_sheet(rows)
            else:
                r = [v for v in values if v["trial"]==key]
                check([v["bei"] for v in r]==["1","2"],"lead order")
                fig = record_sheet(records[key],r,pairs[key])
            name = FIGS/f"{i:02}_{key}.png"
            doc.savefig(fig)
            fig.savefig(name,dpi=150)
            files.append(name)
            plt.close(fig)
    dump(OUT/"sheets.json",dict(files={f.name:sha(f) for f in files+[pdf]},code=sha(Path(__file__))))
    print(f"{len(files)} sheets")


if __name__=="__main__":
    run()
