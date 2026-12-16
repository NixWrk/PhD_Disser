"""Standalone diagrams from aggregate numerical tables only."""
from html import escape

INK="#14334b"
GREY="#496176"
TEAL="#00766c"
RED="#b64836"


def num(x,prec=1):
    return f"{x:.{prec}f}".replace(".",",")


class Chart:
    def __init__(self,w,h,title):
        self.body=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
                   '<title>'+escape(title)+'</title>',
                   f'<rect width="{w}" height="{h}" fill="white"/>',
                   '<g font-family="Arial, sans-serif">']
        self.text(28,40,title,26,INK,700)

    def text(self,x,y,label,size=16,color=INK,bold=400,anchor="start"):
        self.body.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{bold}" '
                         f'font-size="{size}" fill="{color}">{escape(str(label))}</text>')

    def box(self,x,y,w,h,fill):
        self.body.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" fill="{fill}" rx="2"/>')

    def finish(self):
        return ("\n".join(self.body)+"\n</g></svg>\n").encode()


def proximity_chart(rows):
    c=Chart(1160,640,"Ближайший контакт и чувствительность к ρ сердца")
    c.text(28,71,"Длина полосы пропорциональна значению. Масштаб одинаков для обеих КТ.",17,GREY)
    leads=("T2","T3","T4","T5","T6","T7","A","R60","R100","R140","R200")
    for x,p in ((28,"U1"),(597,"U2")):
        data={v["channel"]:v for v in rows if v["subject"]==p}
        c.text(x,112,"У"+p[1],20,INK,700)
        c.text(x+70,112,"Расстояние, мм",17,TEAL,700)
        c.text(x+290,112,"J сердца, Ом",17,RED,700)
        for i,k in enumerate(leads):
            y=144+36*i
            if k in ("T4","T7"):
                c.box(x-5,y-23,544,32,"#f0f5f8")
            c.text(x,y,k,17,INK,700 if k in ("T4","T7") else 400)
            if k not in data:
                c.text(x+70,y,"Исключена на срезе КТ",16,GREY)
                continue
            d=data[k]
            for dx,w,key,color,maximum,prec in ((70,142,"near_mm",TEAL,230,1),
                                               (290,167,"H_ohm",RED,2.5,3)):
                c.box(x+dx,y-13,w,12,"#e1e9ed")
                c.box(x+dx,y-13,w*d[key]/maximum,12,color)
                c.text(x+dx+w+58,y,num(d[key],prec),16,INK,400,"end")
    c.text(28,551,"Расстояние от центра площадки до центра ближайшего вокселя маски сердца. Площадки взяты на L0.",16,GREY)
    c.text(28,580,"T2–T7 рассчитаны с ТТРКГ на L2. A и правые задние R показаны для отдельных четырёхконтактных моделей.",16,GREY)
    c.text(28,609,"J = ∂Z / ∂ln ρ. Профиль 100 кГц, фиксированная форма сердца. Данные разных строк не образуют одну запись.",16,GREY)
    return c.finish()


def angle_chart(rows):
    c=Chart(1120,636,"Какие ткани дают близкие направления в двух каналах")
    c.text(28,72,"Угол между столбцами J, градусы. Чем меньше угол, тем труднее различить два источника по направлению.",17,GREY)
    keys=("SF","SL","FL","SH","FH","LH")
    setups=("T4+R100","T4+R200","A+T4")
    for x,unit,title in ((28,"mOhm","Одинаковая абсолютная ошибка"),(579,"ppm","Одинаковая относительная ошибка")):
        c.text(x,114,title,20,INK,700)
        for col,k in enumerate(keys):
            c.text(x+165+64*col,151,k[0]+"–"+k[1],16,GREY,700,"middle")
        for i,setup in enumerate(setups):
            for j,sub in enumerate(("U1","U2")):
                y=188+110*i+46*j
                root,=[q for q in rows if q["series"]=="III" and q["subject"]==sub
                       and q["leads"]==setup and q["unit"]==unit]
                c.text(x,y,"У"+sub[1]+"  "+setup,16,INK,700 if i==0 else 400)
                for col,k in enumerate(keys):
                    a=root[k+"_deg"]
                    t=min(1.,a/65)
                    rgb=[int(round(p+(q-p)*t)) for p,q in zip((251,239,222),(39,127,134))]
                    c.box(x+135+64*col,y-25,60,39,"#%02x%02x%02x"%tuple(rgb))
                    c.text(x+165+64*col,y,num(a,2),16,"white" if t>.72 else INK,700,"middle")
    c.text(28,518,"S — мягкие ткани без отдельно выделенной жировой ткани, F — жир, L — лёгкие, H — сердце.",17,GREY)
    c.text(28,552,"Слева использованы исходные J. Справа каждая строка разделена на собственный расчётный Z.",17,GREY)
    c.text(28,586,"Исходная форма продолжений рук. Серия III, L2, заново определённые доли. У У2 задний контур требует проверки.",16,GREY)
    c.text(28,615,"Цвет соответствует углу от 0 до 65°. Величина отклика и численная погрешность проверяются отдельно.",16,GREY)
    return c.finish()
