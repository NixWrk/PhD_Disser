"""Assemble the private meeting handout from accepted tables and de-identified curves."""
from pathlib import Path
import csv
import os
import sys
import io
import hashlib
import json
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from PIL import Image
import fitz

ROOT=Path(__file__).resolve().parent
EXP=ROOT.parent
IV=EXP/"hidden_ct_20261215/motion_series/electric"
KR=EXP/"critical_review_20261216"
OUT=ROOT/"private/output/pdf"
OUT.mkdir(exist_ok=True,parents=True)
FONTS=Path(os.environ["WINDIR"])/"Fonts"
for k,f in [("r","segoeui.ttf"),("b","segoeuib.ttf"),("m","seguisb.ttf")]:
    pm.registerFont(TTFont(k,str(FONTS/f)))
paper="#FAFCFC"
ink="#122E42"
muted="#496173"
teal="#00796E"
blue="#355EA0"
rust="#B55020"
red="#A23839"
pale="#E5F3F0"
grid="#DAE4E6"
grey="#F0F5F6"
P=fitz.open()
source=fitz.open(ROOT/"back/private/back_19_11.pdf")
assert len(source)==12
used=[]
def rows(f):
    used.append(f)
    return list(csv.DictReader(f.read_text(encoding="utf-8-sig").splitlines()))
def one(data,**values):
    x,=[r for r in data if all(r[k]==str(v) for k,v in values.items())]
    return x
def n(x,d=2,sign=False):
    return format(float(x),("+" if sign else "")+"."+str(d)+"f").replace(".",",").replace("-","−")
def tx(x,y,s,fs=24,col=ink,w="r",align="l",maxw=None):
    s=str(s)
    width=pm.stringWidth(s,w,fs)
    if maxw is not None and width>maxw:
        fs=fs*maxw/width
        width=maxw
    start={"l":x,"r":x-width,"c":x-width/2}[align]
    assert start>=15 and start+width<=1585 and fs>=15.8,(len(P)+1,s,fs,start,width)
    c.setFillColor(HexColor(col));c.setFont(w,fs);c.drawString(start,900-y-fs*.33,s)
def rect(x,y,width,height,col=grid):
    c.setFillColor(HexColor(col));c.rect(x,900-y-height,width,height,stroke=0,fill=1)
def line(x,y,x2,y2,col=grid,thick=1):
    c.setStrokeColor(HexColor(col));c.setLineWidth(thick);c.line(x,900-y,x2,900-y2)
def dot(x,y,r=5,col=teal):
    c.setFillColor(HexColor(col));c.circle(x,900-y,r,fill=1,stroke=0)
def start(section,title="",subtitle="",date="16.12.2026"):
    global c,buf
    buf=io.BytesIO()
    c=canvas.Canvas(buf,pagesize=(1600,900),invariant=True)
    rect(0,0,1600,900,paper)
    rect(50,30,34,6,teal)
    tx(98,33,"«СКОРПИОН»    /    100 кГц     ·     "+date,18,teal,"b")
    tx(1550,33,section.upper()+"     /     "+str(len(P)+1).zfill(2),18,muted,"b","r")
    if title:
        tx(48,88,title,43,ink,"b",maxw=1500)
        tx(50,140,subtitle,22,muted,maxw=1500)
        line(50,171,1550,171,ink,1.3)
def finish(a=None,b=None,src=None):
    if a:
        line(50,790,1550,790)
        tx(50,823,a,22,ink,"b",maxw=1495)
        tx(50,862,b,19,muted,maxw=1495)
    c.showPage();c.save()
    with fitz.open(stream=buf.getvalue(),filetype="pdf") as text:
        P.insert_pdf(text)
    if src is not None:
        p=source[src-1]
        r=p.rect
        P[-1].show_pdf_page(fitz.Rect(0,55,1600,900),source,src-1,clip=fitz.Rect(0,r.height*55/900,r.width,r.height))
def label(x,y,s):
    tx(x,y,s,19,muted,"b")
def key(x,y,s,color):
    rect(x,y-6,29,12,color)
    tx(x+41,y,s,21,ink,"m")
def hbar(x,y,val,mult,color=teal,height=15):
    rect(min(x,x+val*mult),y-height/2,abs(val*mult),height,color)

iv=rows(IV/"isolated.csv")
first=rows(IV/"first_pair.csv")
signed=rows(ROOT/"leads/signed.csv")
angles=rows(ROOT/"leads/angles.csv")
near=rows(ROOT/"leads/proximity.csv")
arms=rows(KR/"channels.csv")
pulse=rows(ROOT/"leads/pulse.csv")
vol=rows(ROOT/"volunteers/transitions.csv")
def entry(rr,k,lead="T4",policy="nearest"):
    return float(one(iv,rr=rr,case=k,lead=lead,policy=policy)["change_mohm"])
def initial(rr):
    return next(v for v in vol if v["subject"]=="U1" and int(v["rr"])==rr)
FULL="native_V1D1TxyzR1"
SIZE="native_V1D0TfixedR0"
start("Проверка модели   /   У1","При уменьшении сердца сигнал может меняться в обе стороны",
      "ТЕПС‑4 и правая задняя сборка 100 мм. Два фрагмента R–R. На графике показан расчёт только для канала ТЕПС‑4.")
key(50,215,"Изменение только объёма",blue)
key(455,215,"Полная смена контура по КТ",teal)
tx(1488,215,"Изменение импеданса, мОм",22,muted,"m","r")
origin=1190
for v in (-60,-40,-20,0,20):
    x=origin+v*12
    line(x,265,x,684,ink if not v else grid,1.7 if not v else 1)
    tx(x,715,n(v,0),20,muted,"r","c")
for i in range(2):
    a=initial(i+1);y=350+220*i
    tx(50,y-44,f'R–R {i+1}     /     {a["initial_pct"]} → {a["final_pct"]} %',24,muted,"m")
    tx(50,y+7,n(a["dH_ml"],2,True)+" мл",43,ink,"b")
    tx(50,y+59,"Наружный объём сердца",20,muted)
    for k,color,yy in ((SIZE,blue,y-35),(FULL,teal,y+32)):
        z=entry(i+1,k)
        hbar(origin,yy,z,12,color,38)
        tx(origin+12*z+(14 if z>0 else -14),yy,n(z,2,True),29,color,"b","l" if z>0 else "r")
line(50,462,1550,462)
tx(50,754,"Удельные сопротивления постоянны. Освободившуюся часть исходного сердца занимает ближайшая известная ткань.",21,muted)
finish("В первом переходе упрощение меняет знак отклика. Во втором оно уменьшает его модуль почти в пять раз.",
       "Серия IV, два контрольных перехода У1. Сетка L2, по 4 096 точек в элементе. Реальные записи и КТ получены в разное время.")

for num,tag in [(3,"Сигналы при регистрации сидя"),(4,"Сигналы при регистрации лёжа"),
                (7,"Уровень импеданса"),(8,"Проверка расхождений"),(9,"Чувствительность со спины")]:
    start(tag,date="19.11.2026")
    finish(src=num)

start("Чувствительность   /   серия III","Близость к сердцу не определяет величину отклика",
      "Слева — изменение Z при увеличении ln ρ только одной ткани на 0,001. Справа — расстояния до контура сердца на КТ.")
label(50,211,"ОТКЛИК ТЕПС‑4, мОм")
key(520,211,"У1",teal);key(646,211,"У2",blue)
for i,(field,title) in enumerate([("S_ohm","Мягкие ткани"),("F_ohm","Жир"),("L_ohm","Лёгкие"),("H_ohm","Сердце")]):
    y=300+i*116
    tx(50,y,title,25,ink,"m")
    for j,col in enumerate((teal,blue)):
        v=float(one(signed,series="III",subject="U"+str(j+1),leads="T4+R100",channel="T4")[field])
        yy=y-17+34*j
        hbar(247,yy,v,12.2,col,19)
        tx(247+12.2*v+12,yy,n(v),21,col,"b")
    line(50,y+57,758,y+57)
line(802,213,802,745)
label(851,211,"У2   /   БЛИЖАЙШИЙ КОНТАКТ И ОТКЛИК СЕРДЦА")
for i,(a,x) in enumerate([("Схема",852),("До сердца, мм",1177),("Отклик, мОм",1510)]):
    tx(x,268,a,20,muted,"m","r" if i else "l")
for k in range(2,8):
    r=one(near,subject="U2",channel=f"T{k}")
    y=321+(k-2)*56
    line(851,y-28,1549,y-28)
    tx(852,y,"ТЕПС‑"+str(k),22,ink,"b" if k in (4,5) else "r")
    tx(1177,y,n(r["near_mm"],1),22,ink,"r","r")
    v=float(r["H_ohm"])
    hbar(1223,y,v,122,teal if k in (4,5) else blue,13)
    tx(1510,y,n(v,3),22,ink,"b","r")
tx(852,679,"У ТЕПС‑4 и ТЕПС‑7 расстояния близки.",25,teal,"b")
tx(852,717,"Отклик различается в 9,93 раза.",25,teal,"b")
finish("Важны два поля в сердце. Первое создаёт токовая пара. Второе рассчитывают для пробного тока через измерительную пару.",
       "Слева ТЕПС‑4 со спиной 100 мм. Мягкие ткани без отдельно выделенной жировой ткани. Справа отдельная серия ТЕПС с руками. ")

start("Продолжения рук   /   серия III","Форма рук и слой жира влияют на отведения по-разному",
      "В паре ТТРКГ с ТЕПС‑4 меняли одно свойство продолжения за границей КТ. Центры контактов оставляли на месте.")
label(50,215,"ИЗМЕНЕНИЕ МОДЕЛИ РУК")
label(540,215,"ТТРКГ, Ом")
label(1110,215,"ТЕПС‑4, мОм")
key(763,215,"У1",teal); key(889,215,"У2",blue)
for i,(field,t) in enumerate([("radius","Изменённый радиус"),("layer","Слой жира"),("core","Костная часть"),("both","Слой жира и кость")]):
    y=305+102*i
    tx(50,y,t,24,ink,"m")
    for j,color in enumerate((teal,blue)):
        for cut,x,scale,txend in (("A",541,160,997),("T4",1112,129,1538)):
            v=float(one(arms,setup=f"U{j+1}_A_T4",lead=cut)[field])*(1 if cut=="A" else 1000)
            yy=y-17+34*j
            hbar(x,yy,v,scale,color,19)
            tx(txend,yy,n(v,3,True),22,color,"b","r")
    line(50,y+50,1548,y+50)
for x in (541,1112):line(x,255,x,660,muted)
tx(50,707,"Модельное добавление жирового слоя меняет уровень на руках примерно на 1 Ом, а на груди — менее чем на 2 мОм.",23,ink,"m")
tx(50,751,"Строение продолжений за пределами томограммы задано предположительно. Сравнение не измеряет толщину жира у участника.",21,muted)
finish("Даже самый выгодный из 30 вариантов в десяти пробах устранил лишь 0,36–0,46 % исходного расхождения ТТРКГ.",
       "Обратите внимание на единицы. В левом столбце 1 Ом соответствует 1 000 мОм. Сетка L2, исходный цилиндр из мягких тканей.")

start("Базовый импеданс   /   Z03","Почему общего поправочного коэффициента недостаточно",
      "У2, шесть последовательных проб 05.10. ТЕПС‑2…7 подключались ко второму входу. На руках сохранялась номинальная схема 1×1.")
residuals=rows(ROOT/"base/residuals.csv")
label(50,216,"ГРУДЬ   /   РАСЧЁТ МИНУС ЗАПИСЬ, Ом")
label(978,216,"РУКИ   /   ВСЕ ОСНОВНЫЕ ПРОБЫ")
rrr=[r for r in residuals if r["lead"]=="A"]
assert len(rrr)==22 and all(float(v["e"])>0 for v in rrr)
tx(976,306,"22 из 22",60,teal,"b")
tx(976,382,"Во всех пробах расчёт дал",24,ink,"m")
tx(976,421,"большее значение импеданса.",24,ink,"m")
ee=[float(v["e"]) for v in rrr]
tx(976,478,"От +"+n(min(ee))+" до +"+n(max(ee))+" Ом",33,teal,"b")
tx(976,570,"Проверены исходные пакеты,",22,muted)
tx(976,606,"пересчёт в омы, окна записи",22,muted)
tx(976,642,"и трактовка электрической фазы.",22,muted)
for k in range(2,8):
    r=one(residuals,lead=f"T{k}")
    v=float(r["e"])
    y=300+(k-2)*69
    col=rust if v>0 else blue
    tx(50,y,"ТЕПС‑"+str(k),23,ink,"m")
    hbar(272,y,v,4.35,col,22)
    tx(895,y,n(v,2,True),22,col,"b","r")
    line(50,y+35,900,y+35)
line(272,265,272,680,ink)
line(936,214,936,713)
tx(50,741,"У ТЕПС‑5 два соседних контакта разделены примерно на 13 мм. Влияние конкретной ошибки размещения ещё предстоит проверить.",21,muted)
finish("Первая проверка — известная нагрузка на обоих входах. Вторая — смена входов при неподвижных контактах.",
       "У1 и У2, 05.10 и 19.11. ТЕПС‑3 и ТЕПС‑4 рассчитаны в серии III, остальные схемы — в парных расчётах ЭС1.5. Абсолютная точность прибора неизвестна.")

start("Требования к отведениям","Какие изменения можно различить по двум каналам",
      "Каждая ткань задаёт два отклика. Чем меньше угол между такими парами чисел, тем труднее отличить изменения свойств двух тканей.")
label(50,213,"УГОЛ МЕЖДУ ОТКЛИКАМИ СЕРДЦА И ЖИРА")
label(858,213,"ОТКЛИК НА СПИНЕ / ОТКЛИК НА ГРУДИ")
tx(858,256,"ТЕПС‑4 с задней сборкой 100 мм",22,muted)
for i,(k,t) in enumerate([("T4+R100","ТЕПС‑4 + 100 мм"),("T4+R200","ТЕПС‑4 + 200 мм"),("A+T4","Руки + ТЕПС‑4"),("A+T3","Руки + ТЕПС‑3")]):
    y=320+i*95
    tx(50,y,t,23,ink,"m")
    for j,color in enumerate((teal,blue)):
        yy=y-17+34*j
        if not j and i==3:
            tx(288,yy,"У1 исключён по границе КТ",18,muted)
            continue
        r=one(angles,series="III",subject="U"+str(j+1),leads=k,unit="mOhm")
        u=float(r["FH_deg"])
        hbar(287,yy,u,10,color,18)
        tx(286+u*10+12,yy,n(u,1)+"°",21,color,"b")
    line(50,y+48,773,y+48)
key(290,248,"У1",teal);key(437,248,"У2",blue)
line(806,206,806,728)
for j,color in enumerate((teal,blue)):
    tx(1290+184*j,315,"У"+str(j+1),23,color,"b","r")
for i,(field,title) in enumerate([("H_ohm","Сердце"),("L_ohm","Лёгкие"),("F_ohm","Жир"),("S_ohm","Мягкие ткани")]):
    y=373+i*69
    line(858,y-34,1549,y-34)
    tx(858,y,title,24,ink,"m")
    for j,color in enumerate((teal,blue)):
        def v(chan):return float(one(signed,series="III",subject="U"+str(j+1),leads="T4+R100",channel=chan)[field])
        tx(1290+j*184,y,n(v("R100")/v("T4"),3),26,color,"b","r")
tx(858,674,"У У1 с задней сборкой 200 мм изменения",22,ink,"m")
tx(858,709,"свойств жира и сердца почти неразличимы.",22,ink,"m")
tx(50,743,"Для расчёта углов использованы отклики в мОм с равным весом каналов. Для учёта шума нужны независимые повторные измерения.",20,muted)
finish("Для первой совместной пробы подходят ТЕПС‑4 и задняя сборка 100 мм. Вариант 200 мм нужен для сравнения.",
       "Серия III. По двум каналам нельзя независимо оценить четыре свободных изменения. Важны и амплитуда отклика, и его отличие от остальных.")

start("Проверка по записи   /   У2","Как проверить гипотезу о пульсовом сигнале",
      "05.10, руки и ТЕПС‑4 одновременно. Проба 014, 17 общих циклов. Предсказывали всю грудную кривую по кривой с рук.")
label(50,215,"ОШИБКА ПРОГНОЗА ГРУДНОЙ КРИВОЙ, мОм")
label(883,215,"ЕСЛИ ИЗМЕНЯЕТСЯ ТОЛЬКО ρ СЕРДЦА")
a=[r for r in pulse if r["trial"]=="014"]
for i,(name,desc) in enumerate([("heart","Только ρ сердца"),("zero","Нулевой прогноз"),("fat","Только ρ жира"),("soft","Только ρ мягких тканей"),("lung","Только ρ лёгких")]):
    v=float(a[0]["zero_RMSE_mOhm"] if name=="zero" else one(a,model=name)["RMSE_mOhm"])
    y=298+77*i
    color=rust if not i else muted if i==1 else teal
    tx(50,y,desc,22,ink,"m")
    hbar(334,y,v,3.04,color,24)
    tx(815,y,n(v),23,color,"b","r")
    line(50,y+39,821,y+39)
tx(50,701,"Среднеквадратичная ошибка по времени. В каждом опыте",21,muted)
tx(50,735,"коэффициент задан отношением чувствительностей.",21,muted)
line(850,212,850,740)
hearts=[r for r in pulse if r["model"]=="heart"]
assert sum(float(r["over_zero"])>1 for r in hearts)==5
tx(883,301,"5 из 6",60,rust,"b")
tx(883,374,"В пяти схемах ТЕПС ошибка выше,",26,ink,"m")
tx(883,415,"чем у прогноза нулевой кривой.",26,ink,"m")
tx(883,487,"Исключение — ТЕПС‑3 на плечах и груди.",23,ink,"b")
h3=one(hearts,lead="T3")
tx(883,531,"Ошибка "+n(h3["RMSE_mOhm"])+" мОм против "+n(h3["zero_RMSE_mOhm"])+" мОм.",23,ink)
tx(883,631,"Проверена одна причина при фиксированной",22,muted)
tx(883,669,"форме. Вклад движения и изменения объёма",22,muted)
tx(883,707,"сердца в этот прогноз не входит.",22,muted)
finish("Несовпадение кривых исключает простое объяснение всей пульсации изменением ρ сердца в этой модели.",
       "Расчётное соотношение взято из серии ТЕПС с руками. Минимальная ошибка среди отдельных тканей не устанавливает источник сигнала.")

# Private anatomic illustration. Only a central coronal section of two binary masks is rendered.
sys.path.insert(0,str(IV))
from domain4 import Domain,m,packet
d=Domain()
def section(rr):
    a=initial(rr)
    names=[packet(rr,int(a[key]),FULL) for key in ("initial_pct","final_pct")]
    pivot=np.array(d.items[names[0]][2]["center_mm"])
    X,Z=np.meshgrid(np.linspace(-85,85,850),np.linspace(70,-70,700))
    xyz=np.c_[X.ravel(),np.zeros(X.size),Z.ravel()]+pivot
    fields=[]
    for s in names:
        item=d.items[s][2]
        fields.append(m.inside(item,xyz,d.mask(item["source"]),np.asarray(d.cycles[rr]["cropped_affine"])).reshape(X.shape))
    code=fields[0].astype(int)+2*fields[1]
    cols=np.array([list(bytes.fromhex(t[1:])) for t in (paper,rust,teal,"#D3DFE4")],np.uint8)
    return ImageReader(Image.fromarray(cols[code]))
start("Граница сердца   /   У1","Какие участки сердца меняют положение",
      "Фронтальное сечение через центр опорной маски каждого R–R. Слева на рисунке правая сторона участника. Масштаб одинаковый.")
key(50,218,"Освободилось",rust);key(338,218,"Занято вновь",teal);key(602,218,"Общая часть","#D3DFE4")
for i in range(2):
    x=50+i*506;a=initial(i+1)
    tx(x+220,283,"R–R "+str(i+1)+"    /    "+a["initial_pct"]+" → "+a["final_pct"]+" %",23,ink,"b","c")
    c.drawImage(section(i+1),x,900-697,width=456,height=456*14/17)
    tx(x+218,739,"ΔH = "+n(a["dH_ml"],2,True)+" мл",25,ink,"m","c")
line(1042,248,1042,748)
label(1080,281,"ВЕСЬ ОБЪЁМ   /   ВТОРОЙ R–R")
for i,(s,val,col) in enumerate([("Освободилось","45,87 мл",rust),("Занято вновь","21,38 мл",teal),("Разность","−24,49 мл",ink)]):
    y=352+i*78
    tx(1080,y,s,22,ink,"m")
    tx(1541,y,val,26,col,"b","r")
    line(1080,y+39,1541,y+39)
tx(1080,601,"Сигнал зависит от того,",24,ink,"b")
tx(1080,644,"где изменяется граница",24,ink,"b")
tx(1080,687,"и какая ткань её замещает.",24,ink,"b")
finish("Объёмы рассчитаны по трёхмерным маскам. На сечениях показана только часть изменения формы.",
       "Глубокий вдох, автоматическая разметка. У У1 верхняя граница наружной маски достигает края тома. ΔH относится к видимому объёму.")

start("Первый полный набор фаз   /   У1","Упрощение меняет знак в шести переходах из десяти",
      "Канал ТЕПС‑4 в паре с задней сборкой 100 мм. Показаны все соседние переходы двух фрагментов без объединения циклов.")
key(50,213,"Полный контур",teal);key(320,213,"Только размер",blue)
tx(1550,213,"Изменение импеданса, мОм",21,muted,"m","r")
series=[v for v in first if v["policy"]=="nearest" and v["lead"]=="T4" and v["model"]==SIZE]
assert len(series)==10 and all(r["A_pass"]==r["B_pass"]=="1" for r in series)
for u in (-60,-30,0,30,60):
    y=463-3.1*u
    line(110,y,1538,y,ink if not u else grid,1.5 if not u else 1)
    tx(86,y,n(u,0),20,muted,"r","r")
marks=[]
for i,row in enumerate(series):
    x=180+135*i+(68 if i>=8 else 0)
    for k,color,x0 in (("A_mohm",teal,x-22),("B_mohm",blue,x+22)):
        v=float(row[k]);h=v*3.1
        rect(x0-17,463-max(h,0),34,abs(h),color)
        tx(x0,463-h+(-16 if h>0 else 16),n(v,0,True),17,color,"m","c")
    flip=float(row["A_mohm"])*float(row["B_mohm"])<0
    if flip:
        marks.append(i)
        rect(x-52,673,104,35,"#FCEADB")
    tx(x,690,row["start"]+"→"+row["stop"],20,rust if flip else ink,"b" if flip else "m","c")
assert len(marks)==6
line(122,733,1182,733,muted)
line(1267,733,1530,733,muted)
tx(656,757,"Первый R–R, %",20,muted,"m","c")
tx(1394,757,"Второй R–R, %",20,muted,"m","c")
finish("Выделены переходы с противоположными знаками. При втором правиле замещения тканей выделяются те же шесть.",
       "Числа над столбцами округлены до 1 мОм. Верхняя граница маски обрезана. Переходы зависимы. Это проверка двух способов расчёта на одной КТ.")

extra="--compare-sizes" in sys.argv
if extra:
    start("Два размера на спине   /   У1","При 100 мм отклик на форму меньше похож на отклик жира",
          "Серия IV. ТЕПС‑4 с задней сборкой 100 или 200 мм. Показаны те же десять переходов с замещением ближайшей тканью.")
    values=rows(IV/"posterior.csv")
    samples=[r for r in values if r["policy"]=="nearest"]
    assert len(samples)==10 and all(v["larger_angle"]=="100" for v in values)
    assert sum(v["larger_abs_back"]=="200" for v in values)==19
    label(50,213,"ФАЗЫ, %")
    label(275,213,"МОДУЛЬ ИЗМЕНЕНИЯ Z НА СПИНЕ, мОм")
    label(946,213,"УГОЛ МЕЖДУ ОТКЛИКАМИ ФОРМЫ И ЖИРА, °")
    for x,dx,ticks in ((273,97,[0,1,2,3,4,5]),(945,15,[0,10,20,30,40])):
        for k in ticks:
            line(x+dx*k,277,x+dx*k,686)
            tx(x+dx*k,255,str(k),18,muted,"m","c")
    for i,r in enumerate(samples):
        y=294+38*i+(19 if i>=8 else 0)
        tx(50,y,"R–R "+r["rr"],18,muted)
        tx(201,y,r["start"]+"→"+r["stop"],19,ink,"m","r")
        if i==8:line(50,y-29,1550,y-29)
        for k,x,dx in (("back_mohm",273,97),("angle_deg",945,15)):
            x1,x2=[x+dx*abs(float(r[k+n])) for n in ("100","200")]
            line(x1,y,x2,y,muted,2)
            line(x1,y,x1,y-5,teal,2);dot(x1,y-5,6.1,teal)
            line(x2,y,x2,y+5,blue,2);rect(x2-5.7,y-.7,11.4,11.4,blue)
    dot(67,730,6.2,teal);tx(85,730,"100 мм",21,teal,"b")
    rect(223,724,12,12,blue);tx(247,730,"200 мм",21,blue,"b")
    tx(447,730,"Чем больше угол, тем слабее сходство с откликом на изменение ρ жира.",22,muted,"m")
    finish("При 200 мм модуль больше в 10 переходах из 10 на графике и в 9 из 10 при замещении мягкими тканями. Угол больше при 100 мм.",
           "Для расчёта угла использован отклик жира на статической КТ. Разница между правилами видна на 43→53 % первого R–R. Шум прибора не учтён.")

start("Кровообмен   /   У1","Одинаковые маски допускают разные изменения доли крови",
      "Второй R–R, переход 1 → 11 %. Вторая версия разметки. Исходная доля крови в этих трёх расчётных примерах задана равной 71,03 %.")
label(50,219,"ПРЕДПОЛОЖЕНИЕ О СОСТАВЕ СЕРДЦА")
label(874,219,"ИЗМЕНЕНИЕ ДОЛИ КРОВИ, П. П.")
for j,(a,b,v) in enumerate([("Объём части без крови постоянен","Изменение крови равно изменению наружного объёма.",-1.098),
                         ("Доля крови постоянна","К крови отнесены дополнительно 7,095 мл остатка.",0),
                         ("Весь остаток второй фазы отнесён к крови","Предельное распределение по маскам.",7.868)]):
    y=309+j*119
    line(50,y+60,1540,y+60)
    tx(50,y-13,a,24,ink,"b")
    tx(50,y+26,b,21,muted)
    hbar(1000,y,v,54,rust if v<0 else teal,24)
    if not v:dot(1000,y,6,muted)
    tx(1000+v*54+(-18 if v<0 else 18),y,n(v,2,bool(v)),24,ink,"b","r" if v<0 else "l")
line(1000,250,1000,608,muted)
tx(50,653,"Что меняет дополнительное условие",24,teal,"b")
tx(50,696,"В отдельной модели с заданными путями притока и оттока и ограничениями на обе крайние фазы для второй разметки",22,ink)
tx(50,738,"допустимо от −2,72 до −1,21 п. п. Для первой разметки при тех же условиях решения нет. Разрыв составляет 1,65 мл.",22,ink)
finish("Пока не определены состав остатка и потоки крови, нельзя обосновать одну поправку к сопротивлению сердца.",
       "Остаток — часть внутри наружного контура без метки камеры или миокарда. Отдельно нужны свойства крови и ткани и правило расчёта смеси.")

start("Три добровольца   /   27 фаз КТ","Что дают все доступные фазы сердечного цикла",
      "Изменение объёма от первой доступной фазы своего R–R, мл. Линии соединяют соседние измеренные фазы для чтения графика.")
key(50,210,"Наружный объём сердца",teal)
key(467,210,"Левый желудочек, разметка 2",blue)
tx(1550,210,"Фаза, % R–R",20,muted,"m","r")
for i in range(4):
    a=1+i//2;b=1+i%2
    data=[v for v in vol if v["subject"]==f"U{a}" and v["rr"]==str(b)]
    x0=116+i*373
    xx=np.array([float(data[0]["initial_pct"])]+[float(v["final_pct"]) for v in data])
    x=x0+(xx-xx.min())/(xx.max()-xx.min())*268
    tx(x0+131,279,f"У{a}    /    R–R {b}",25,ink,"b","c")
    for u in (-80,-40,0,40,80):
        y=475-1.7*u
        line(x0-8,y,x0+276,y,grid if u else muted)
        tx(x0-16,y,n(u,0),16,muted,"r","r")
    for f,col in (("dH_ml",teal),("dLV_v2_ml",blue)):
        v=np.cumsum([0]+[float(r[f]) for r in data])
        assert min(v)>-100 and max(v)<104,(a,b,v)
        z=475-1.7*v
        for j in range(len(x)):
            if j:line(x[j-1],z[j-1],x[j],z[j],col,3)
            dot(x[j],z[j],4.7,col)
    for j in range(len(x)):tx(x[j],654,n(xx[j],0),17,muted,"m","c")
    tx(x0+134,701,str(len(x))+" фаз",20,ink,"b","c")
tx(50,751,"У3 имеет статическую КТ и синхронные записи с рук и сбоку. Индивидуальной последовательности фаз для проверки объёма нет.",21,muted,maxw=1494)
finish("У У1 и У2 времена соседних фаз различаются на 49–127 мс при временном разрешении 140 мс.",
       "Для всех трёх не установлена синхронность КТ с записью «Скорпиона». Обе границы систолы одного сокращения не подтверждены.")

start("Следующий опыт","Как проверить, достаточно ли одной КТ и двух каналов",
      "Сначала проверяем электрические измерения. Затем сравниваем прогнозы на скрытом канале и на фазах, не участвовавших в настройке.")
for i,(head,txt,sub) in enumerate([
 ("Разделить прибор и установку","Проверить масштаб, фазу, полярность и задержку на известной нагрузке.","Поменять входы при тех же контактах и вернуть их. После этого повторить размещение."),
 ("Записать грудь и спину вместе","ТЕПС‑4 с задней 100 мм и отдельно с 200 мм. ЭКГ, поза и дыхание фиксируются.","Повторить каждую установку. Для тройки требуются три синхронных канала."),
 ("Сопоставить весь цикл","Оценить медленный уровень, дрейф и шум. Сравнить каждую принятую кривую.","Считать ошибку в мОм на скрытом канале и в отдельных циклах. Оставить отказы в отчёте."),
 ("Скрыть дополнительные фазы","Дать алгоритму один снимок. Сравнить с расчётом, где все фазы заданы.","Проверять попадание ΔV в интервал и его ширину. Перенос с У1 на У2 проверить отдельно.")]):
    y=250+i*125
    tx(50,y,str(i+1).zfill(2),31,teal,"b")
    tx(128,y,head,24,ink,"b",maxw=405)
    tx(570,y-17,txt,23,ink,"m",maxw=969)
    tx(570,y+26,sub,21,muted,maxw=969)
    line(50,y+67,1550,y+67)
tx(50,750,"УО — ударный объём. ФВ — фракция выброса. Для их проверки нужна независимая оценка того же сокращения.",21,muted)
finish("Показано, что движение и изменение контура важны для расчёта. Обязательность 4D-КТ для каждого обследования не установлена.",
       "16.12.2026    /    СКТ2, Z03, ЭС2.5    /    Промежуточные результаты на время работы серии IV. Для внутреннего обсуждения.")

P.set_metadata({"title":"Отведения со спины и вклад формы сердца","subject":"Внутреннее обсуждение. У1–У3. 16.12.2026."})
pdf=OUT/("scorpion_meeting_iv.pdf" if extra else "scorpion_meeting.pdf")
P.save(pdf,garbage=4,deflate=True,no_new_id=True)
P.close()
with fitz.open(pdf) as f:
    assert len(f)==16+int(extra)
    for i,page in enumerate(f):
        assert "СКОРПИОН" in page.get_text() and page.rect.width==1600
        assert all(0<=a[0]<a[2]<=1600 and 0<=a[1]<a[3]<=900 for a in page.get_text("blocks"))
used.extend([ROOT/"back/private/back_19_11.pdf",Path(__file__),pdf])
proof={p.relative_to(EXP).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in used}
(OUT/("meeting_iv_inputs.json" if extra else "meeting_inputs.json")).write_text(json.dumps(proof,indent=2),encoding="utf-8")
print("Checked",pdf.name,pdf.stat().st_size,proof[pdf.relative_to(EXP).as_posix()])
