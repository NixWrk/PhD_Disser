"""Индивидуальные листы ЭС3.1–2. Все изображения создаются только в private."""
import json
from html import escape

import cv2
import numpy as np
from PIL import Image, ImageDraw

from sources12 import OUT, PREV, ES, PEOPLE, read, require, view
from sheets import AMBER, BLUE, INK, PINK, PAPER, SUB, LUNG, label, legend, tile
from plates import tt_slice
from build import local_patch

DARK, VIOLET = "#08111a", "#cfbaf8"
WORDS = {"prior":"прежняя геометрия", "review":"требуется проверка",
         "proposal":"предложение", "missing":"нет привязки"}
TITLES = {"A":"ТТРКГ 1×1", "A22":"ТТРКГ 2×2", "A14":"ТТРКГ 1×4",
          "A_rev":"Контроль взаимности 1×1", "T3_alt":"ТЕПС‑3 · отдельный вариант переноса",
          "AE5_R":"АЕПС‑5 · эскиз справа", "AE5_L":"АЕПС‑5 · эскиз слева"}


def title(code):
    if code in TITLES:
        return TITLES[code]
    if code.startswith("T"):
        return "ТЕПС‑"+code[1:]
    if code.startswith("BV"):
        return "Правый бок поперёк · "+code[2:]+" мм"
    return {"B":"Правый бок вдоль тела","R":"Спина справа","L":"Спина слева"}[code[0]]+" · "+code[1:]+" мм"


def tag(q):
    return q["pole"].replace("-", "−")


def color(q):
    return AMBER if q["pole"][0]=="I" else BLUE


def line(d, x, y, text, size, width, tone=SUB, bold=False):
    while size > 17 and d.textlength(text,font=view.font(size,bold))>width:
        size -= 1
    require(d.textlength(text,font=view.font(size,bold)) <= width, "Длина подписи")
    label(d,(x,y),text,size,tone,bold)


def head(who, text, note, h):
    img = Image.new("RGB",(1960,h),PAPER)
    d = ImageDraw.Draw(img)
    line(d,34,48,"У"+who[1]+"   /   "+text,39,1060,INK,True)
    legend(d,1130,48)
    line(d,35,107,note,26,1882)
    return img,d


def annotate(image, points, tags, colors, horizontal=False):
    """Метки без смещения. Линии к подписям расходятся даже при наложении проекций."""
    d = ImageDraw.Draw(image)
    points = np.rint(points).astype(int)
    width,height = image.size
    if horizontal:
        order = np.argsort(points[:,0],kind="stable")
        # Два крайних направления выносок повторяются на разных высотах.
        left = np.clip(int(points[:,0].mean()),165,width-165)
        for j,k in enumerate(order):
            x,y = points[k]
            u = left+(-132,-44,44,132)[j]
            v = y+(-81,81,-81,81)[j]
            mark(d,x,y,u,v,tags[k],colors[k])
    else:
        for i in range(len(points)):
            x,y = points[i]
            offset = 1 if x<100 else -1
            u = x+offset*(72 if i%2==0 else 156)
            v = int(np.clip(y+(12 if i<2 else -12),25,height-25))
            mark(d,x,y,u,v,tags[i],colors[i])
    for (x,y),tone in zip(points,colors):
        require(0<=x<width and 0<=y<height,"Центр за полем листа")
        d.ellipse((x-8,y-8,x+8,y+8),fill=tone,outline=DARK,width=2)
        d.ellipse((x-2,y-2,x+2,y+2),fill=DARK)


def mark(d,x,y,u,v,text,tone):
    d.line((x,y,u,v),fill=tone,width=2)
    d.rounded_rectangle((u-30,v-18,u+30,v+18),9,fill=DARK,outline=tone,width=2)
    label(d,(u,v-1),text,23,tone,True,"mm")


def lateral(r, code, items, side):
    plane = r["side"] if side else r["planes"][0]
    canvas = Image.new("RGB",(944,730),DARK)
    dx,dy = (944-plane.width)//2,(730-plane.height)//2
    canvas.paste(plane,(dx,dy))
    lo,hi = r["lo"],r["hi"]
    pts = np.array([q["raw"] for q in items])
    u = (hi[1]-pts[:,1])/(hi[1]-lo[1]) if side else (pts[:,0]-lo[0])/(hi[0]-lo[0])
    v = (hi[2]-pts[:,2])/(hi[2]-lo[2])
    annotate(canvas,np.c_[dx+plane.width*u,dy+plane.height*v],
             list(map(tag,items)),list(map(color,items)),code.startswith("BV"))
    d = ImageDraw.Draw(canvas)
    for x,s in zip((28,916),("Спина","Грудь") if side else ("П","Л")):
        label(d,(x,32),s,24,SUB,True,"lm" if x==28 else "rm")
    d.line((37,700,137,700),INK,3)
    label(d,(152,699),"50 мм",21)
    return canvas


def context(rows):
    if not rows:
        return "Без записи"
    parts = {}
    for q in rows:
        key = (q["date"][8:10]+"."+q["date"][5:7], q["slot"])
        code = q["record"] + ("?" if q["tentative"] else "")
        if code not in parts.setdefault(key,[]):
            parts[key].append(code)
    return "    /    ".join(date+" · "+slot+" · "+", ".join(codes) for (date,slot),codes in parts.items())


def side_sheet(r, code, items, state, sessions):
    who = r["who"]
    img,d = head(who, title(code)+"   ·   "+WORDS[state],
        "КТ на глубоком вдохе   ·   метки до проекции   ·   П и Л обозначают стороны участника   ·   одна сборка в двух ракурсах",1126)
    for k,name in enumerate(("Спереди","Со стороны правого бока")):
        x = 26+964*k
        label(d,(x+7,168),name,27,INK,True)
        img.paste(lateral(r,code,items,k==1),(x,198))
    line(d,34,969,code+"    /    "+context(sessions),26,1888,INK,True)
    msg = ("Поперечная дуга. Полюса I+ и V+ спереди заданы условно. В прямой проекции метки могут совпадать."
           if code.startswith("BV") else "Продольная дуга. В модели I+ и V+ ближе к ногам. Сторону и знак проводов требуется сверить отдельно.")
    if state=="review":
        msg="Заблокировано. У V− край КТ выступает наружу на 0,263 мм, граница L0 проходит глубже на 0,606 мм. Проверить прилегание."
    line(d,34,1024,msg,25,1888,AMBER if state!="prior" else SUB)
    line(d,34,1076,"Номинал задан вдоль кожной дуги. Координаты на теле не измерены. Знаки полюсов показаны по правилам модели.",24,1888)
    img.save(OUT/(who+"_"+code+".png"))


def arm_plane(r):
    img = Image.new("RGB",(1700,800),DARK)
    plane = r["planes"][0]
    left = round(850+2*r["lo"][0])
    top = (800-plane.height)//2
    img.paste(plane,(left,top))
    upper = top+2*r["hi"][2]
    def screen(pts):
        return np.rint(np.c_[850+2*pts[:,0],upper-2*pts[:,2]]).astype(np.int32)
    boundary = r["boundary"]
    tri = screen(boundary.points)[boundary.faces.reshape(-1,4)[:,1:]]
    right = left+plane.width
    mask = np.zeros((800,1700),dtype=np.uint8)
    for t in tri[(tri[:,:,0].min(axis=1)<left)|(tri[:,:,0].max(axis=1)>=right)]:
        cv2.fillConvexPoly(mask,t,255)
    mask[:,left:right]=0
    img.paste("#655482",(0,0,img.width,img.height),Image.fromarray(mask))
    d=ImageDraw.Draw(img)
    for x in (left,right):
        for y in range(10,799,22):
            d.line((x,y,x,y+12),SUB,2)
    for x,s in [(35,"П"),(1665,"Л")]:
        label(d,(x,35),s,33,INK,True,"mm")
    d.line((38,753,138,753),INK,3)
    label(d,(155,753),"50 мм",23)
    return img,screen


def arm_sheet(r,code,items,state,sessions):
    who = r["who"]
    sketch = code.startswith("AE5")
    img,d = head(who,title(code)+"   ·   "+("заблокировано" if sketch else WORDS[state]),
       "Спереди   ·   П и Л обозначают стороны участника. Пунктиром показан край КТ на глубоком вдохе. Фиолетовым выделены искусственные продолжения рук.",1510)
    base,screen = r["front_arm"]
    plane = base.copy()
    pts = screen(np.array([q["raw"] for q in items]))
    if sketch:
        annotate(plane,pts,list(map(tag,items)),list(map(color,items)),True)
    else:
        # В проекции «спереди» наложенные передний и задний V имеют одну и ту же роль.
        drawn = {}
        for q,p in zip(items,pts):
            drawn.setdefault(tuple(p),[]).append(q)
        g = ImageDraw.Draw(plane)
        for (x,y),qs in drawn.items():
            q=qs[0]
            text=tag(q) if len(qs)==1 else tag(q)+"×2"
            u=x+(-57 if q["side"]=="R" else 57)
            v=y+(-32 if q["angle"]==90 else 32)
            g.line((x,y,u,v),color(q),3)
            g.rounded_rectangle((u-39,v-19,u+39,v+19),9,fill=DARK,outline=color(q),width=2)
            label(g,(u,v-1),text,23,color(q),True,"mm")
            g.ellipse((x-10,y-10,x+10,y+10),fill=color(q),outline=DARK,width=3)
    img.paste(plane,(130,148))
    line(d,35,987,code+"   /   "+context(sessions),25,1880,INK,True)
    if sketch:
        lines = ["Схема на одной руке служит только проверкой конфликта площадок. Сторона, расстояния и знак проводов не установлены.",
                 "Условные координаты вдоль оси от края КТ составляют 30, 60, 120 и 150 мм. Все четыре точки лежат сверху.",
                 "V− на 120 мм совпадает с токовым контактом ТТРКГ 1×1 на той же руке. Одновременная установка независимых дисков здесь невозможна.",
                 "Схема не входит в таблицу физических контактов. Индивидуальная разметка и координаты установки отсутствуют."]
        for i,text in enumerate(lines):
            line(d,36,1080+i*100,text,25,1880,AMBER if i==2 else SUB)
    else:
        line(d,35,1040,"Сечения модели рук   ·   вид вдоль оси   ·   грудь слева, спина справа на каждом круге   ·   цифры обозначают расстояние от края КТ вдоль руки",24,1880)
        for col,(s,xpos) in enumerate([("R",120),("R",20),("L",20),("L",120)]):
            cx,cy=251+col*485,1262
            rad=100
            d.ellipse((cx-rad,cy-rad,cx+rad,cy+rad),fill="#504269",outline=VIOLET,width=2)
            label(d,(cx,cy-9),"П" if s=="R" else "Л",25,INK,True,"mm")
            label(d,(cx,cy+22),str(xpos)+" мм",23,SUB,True,"mm")
            for q in items:
                if q["side"]!=s or q["distance"]!=xpos:
                    continue
                a = np.deg2rad(q["angle"])
                x,y = round(cx+rad*np.cos(a)),round(cy-rad*np.sin(a))
                d.ellipse((x-10,y-10,x+10,y+10),fill=color(q),outline=DARK,width=2)
                label(d,(cx+round(137*np.cos(a)),cy-round(137*np.sin(a))),tag(q),25,color(q),True,"mm")
        note = {"A22":"Сверху и снизу каждой руки по одному I и V. Одноимённые контакты на одной руке соединены.",
                "A14":"По одному I сверху и четыре V через 90° на каждой руке. В прямой проекции два V совпадают."+
                      (" Для 005 вариант рук требует уточнения." if who=="U2" else " На теле У1 эта схема не проверена."),
                "A_rev":"На тех же верхних площадках пары I и V поменяны местами. Расстояние вдоль каждой руки 100 мм."}[code]
        line(d,35,1461,note,25,1880,VIOLET)
    img.save(OUT/(who+"_"+code+".png"))


def t3(r, leads):
    img,d=head("U1","ТЕПС‑3   /   проверка переноса","Оба варианта заблокированы. Кольцами слева отмечены два токовых центра у края КТ.",1140)
    for i,code in enumerate(("T3","T3_alt")):
        label(d,(38+960*i,161),("Исходные центры","Предложение на передней поверхности")[i],27,INK,True)
        img.paste(tile(r,code,False),(40+960*i,195))
    dist = [np.linalg.norm(q["initial"]-q["raw"]) for q in leads["T3_alt"]]
    line(d,36,963,"Вариант справа сохраняет X обоих токовых центров. Уровень задан на 10 мм ниже верхней границы КТ. Измерительные центры сохранены.",25,1870)
    delta = f"Смещение I+ {dist[0]:.1f} мм, I− {dist[3]:.1f} мм".replace(".",",")
    line(d,36,1021,delta+". Большой перенос требует новой авторской разметки.",26,1870,AMBER,True)
    line(d,36,1081,"Метки справа не заменяют исходные центры. Проба нужна для оценки величины переноса. Положение на коже не установлено.",24,1870)
    img.save(OUT/"U1_T3_alt.png")


def draw(r, leads, links):
    from build12 import status
    who=r["who"]
    ct,mask,step = r["ct_data"],r["mask"],r["step"]
    r["planes"]=[view.front(ct,mask,step)]
    def orient(a):
        return a.transpose(1,0,2)[::-1]
    r["side"]=view.front(orient(ct),lambda k:orient(mask(k)),step[[1,0,2]])
    r["front_arm"]=arm_plane(r)
    r["points"]={code:np.array([q["raw"] for q in items]) for code,items in leads.items()}
    for code,items in leads.items():
        state = "review" if "_" in code and code!="A_rev" else status(who,code,items)[0]
        sessions=links.get((who,"AE5" if code.startswith("AE") else code),[])
        if code.startswith("B"):
            side_sheet(r,code,items,state,sessions)
        if code.startswith("A") and code!="A":
            arm_sheet(r,code,items,state,sessions)
    if who=="U1":
        t3(r, leads)
        fold_sheet(r, leads["BV60"][2])
    for side in ("R","L"):
        txt="справа" if side=="R" else "слева"
        img,d=head(who,"Спина "+txt+"   /   вид спереди","Метки на задней поверхности показаны сквозь тело. Альтернативные размеры, по одному в каждой панели.",1790)
        for j,n in enumerate((60,100,140,200)):
            x,y = 40+960*(j%2),135+798*(j//2)
            warn = who=="U2" and side=="R" and n in (100,200)
            label(d,(x+5,y+29),f"{n} мм   ·   19.11   ·   BEI"+("1" if side=="R" else "2")+("   ·   проверить контур" if warn else ""),26,AMBER if warn else INK,True)
            img.paste(tile(r,side+str(n),False),(x,y+58))
        label(d,(36,1741),"П и Л обозначают стороны участника. Для проверки используйте также вид сзади. Размеры заданы по дуге.",24,SUB)
        img.save(OUT/(who+"_"+side+"_front.png"))
    gallery(r,leads,links)


STYLE = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VI · Проверка контактов</title><style>
html{color-scheme:dark;background:#0c1722;color:#edf5fa;font:17px/1.5 'Segoe UI',sans-serif}
body{max-width:1530px;margin:auto;padding:20px 3%}h1{font-size:30px}
h1,h2,p{margin:8px 0}h2{font-size:21px}p{color:#c4dae7}a{color:#59dffa}
a,button,select{margin-right:12px}button,select{padding:7px 12px;border:1px solid #3c617a;
border-radius:8px;color:#edf5fa;background:#132b3b;font:inherit;max-width:100%}
button{cursor:pointer}article{background:#132433;border-radius:12px;padding:16px;margin:12px 0}
.grid{display:grid;grid-template-columns:1.55fr 1fr;gap:14px}img{width:100%;object-fit:contain}
#slice{height:365px}#patch{height:185px}#viewer{height:560px}#note,strong{color:#ffca62}
td,th{padding:7px 12px;text-align:left;border-bottom:1px solid #274658}table{width:100%;border-collapse:collapse}
@media(max-width:980px){.grid{grid-template-columns:1fr}#viewer{height:400px}article{overflow:auto}}
</style><body>"""


def pages(who, code):
    if code.startswith("T") and code != "T3_alt":
        files = [("TEPS","Все ТЕПС"),("TEPS_patches","Площадки")]
        if who=="U1" and code=="T3":
            files.append(("T3_alt","Отдельная проба переноса"))
    elif code[0] in "LR":
        files = [(code[0]+"_front","Спереди"),("right" if code[0]=="R" else "left","Сзади")]
        if who=="U2" and code in ("R100","R200"):
            files.append(("posterior_CT","Уточнение контура"))
    elif code=="A":
        files = [("arms","Спереди и сверху"),("arm_transfer","Перенос")]
    elif code=="AE5":
        files = [("AE5_R","Эскиз справа"),("AE5_L","Эскиз слева")]
    else:
        files = [(code,"Лист КТ")]
    if who=="U1" and code=="BV60":
        files.append(("BV60_fold","Перегиб"))
    return "".join(f'<a href="{who}_{suffix}.png">{text}</a>' for suffix,text in files)


def index(status):
    text = STYLE + """<h1>VI · Одиночные отведения на индивидуальных КТ</h1>
<p>«Скорпион» 100 кГц · глубокий вдох. Каждая строка представляет отдельный вариант. Одновременность установки не предполагается.</p>
<p>В трёхмерном виде выберите отведение, затем площадку. Знак проводов и положение на коже не проверены.</p>"""
    for who in PEOPLE:
        text += '<article><h2>У'+who[1]+'　<a href="'+who+'.html">Трёхмерный вид, срезы и площадки</a></h2>'
        for state in ("prior","proposal","review","missing"):
            text += "<h2>"+WORDS[state].capitalize()+"</h2><table>"
            for u,code,st,reason,origin in status:
                if u==who and st==state:
                    k = "AE5_R" if code=="AE5" else code
                    text += (f'<tr><td><a href="{u}.html#{k}">{code}</a></td><td>'
                             +("АЕПС‑5" if code=="AE5" else title(code))+"</td><td>"+pages(u,code)
                             +"</td><td>"+escape(reason)+"</td></tr>")
            text += "</table>"
        text += "</article>"
    (OUT/"index.html").write_text(text+"</body></html>", encoding="utf-8")


BODY = """
<p><a href="index.html">Все листы</a> Глубокий вдох · одна сборка · исходные центры и перенос · размеры меток условные</p>
<select id="lead" aria-label="Отведение"></select><span id="links"></span>
<p id="note"></p>
<div class="grid"><article>
<button id="front">Спереди</button><button id="back">Сзади</button><button id="side">Правый бок</button>
<button id="top">Сверху</button>
<p><select id="layer" aria-label="Этап"><option value="raw">До проекции</option>
<option value="skin">Поверхность КТ</option><option value="model">Проекция на L0</option>
<option value="centre">Центры и границы площадок</option></select>
<label><input id="arms" type="checkbox" checked> Продолжения рук</label></p>
<div id="viewer"></div><p><strong>I ток</strong>　<span style="color:#52dcff">V напряжение</span>　
<span style="color:#ff878b">сердце</span>　<span style="color:#66cbbf">лёгкие</span>　
<span style="color:#cfbaf8">за пределами КТ</span></p>
<p id="guide"></p></article>
<article><select id="contact" aria-label="Площадка"></select><img id="slice" alt="Ближайший срез">
<img id="patch" alt="Площадка в собственной плоскости"><p>Крест показывает проекцию на L0, точка обозначает центр площади. П и Л — стороны участника.</p></article></div>
<article><h2>Перенос · LPS, мм</h2><p>X растёт влево, Y к спине, Z к голове. Координаты на теле и полярность проводов не проверены.</p>
<table><thead><tr><th>Полюс</th><th>До проекции</th><th>На L0</th><th>Центр площади</th><th>До КТ, мм</th><th>До L0, мм</th><th>Площадь, мм²</th></tr></thead><tbody id="matrix"></tbody></table>
<p id="detail"></p></article>
"""

SCRIPT = """
const el=id=>document.getElementById(id), scene=el('viewer');
let drawn=false;
function item(){return data[el("lead").value]}
function num(n){return n==null?"—":n.toFixed(3).replace(".",",")}
function xyz(a){return a?a.map(num).join("　"):"—"}
function detail(){
 const c=item().contacts[+el("contact").value];
 el("slice").src=c.slice;el("patch").src=c.patch;
 el("detail").textContent="Ближайшая точка КТ · "+xyz(c.skin)+
    (c.initial?"　До реконструкции или переноса · "+xyz(c.initial):"")+
    "　От метки до центра площади, мм · "+num(c.transfer);
}
function display(){
 const typ=el("layer").value, obj=item(), group=obj.contacts.filter(q=>q[typ]&&!(typ==="skin"&&q.side));
 const points=group.map(q=>q[typ]), lines={x:[],y:[],z:[]};
 if(typ==="centre")for(const q of group)for(const poly of q.polygons)
   for(const [k,t] of ["x","y","z"].entries())lines[t].push(...poly.map(p=>p[k]),poly[0][k],null);
 const traces=[mesh(g.body,"#b3c9df",.17,true),mesh(g.arms,"#b897eb",.52,el('arms').checked),
  mesh(g.heart,"#fa777f",.88,true),mesh(g.lung,"#49cdb7",.36,true),
  dots(points,group.map(q=>q.role),typ==="centre"?3:7,group.map(q=>q.color),!!points.length,anchor(points)),
  {type:"scatter3d",mode:"lines",...lines,line:{width:2,color:"#fff"},hoverinfo:"skip"}];
 const layout={scene:{xaxis:axis([-420,420]),yaxis:axis([-213,213]),zaxis:axis([-400,64]),aspectmode:"manual",
    aspectratio:drawn?{...scene.layout.scene.aspectratio}:scale(),
    camera:drawn?structuredClone(scene.layout.scene.camera):cam(),dragmode:"orbit",uirevision:"fixed"},
    paper_bgcolor:"#08111a",margin:{l:0,r:0,b:0,t:0},showlegend:false,uirevision:"fixed"};
 el("guide").textContent=points.length?"Спереди правая сторона участника слева. Для вращения перетащите модель мышью.":"Нет площадок или контакты за пределами КТ.";
 const options={displayModeBar:false,responsive:true,scrollZoom:true,showLink:false};
 window.ready=drawn?Plotly.react(scene,traces,layout,options):Plotly.newPlot(scene,traces,layout,options);
 drawn=true;
}
function choose(){
 const x=item();
 el("links").innerHTML=x.links;el("note").textContent=x.note;
 el("contact").replaceChildren(...x.contacts.map((q,i)=>new Option(q.label,i)));
 el("matrix").innerHTML=x.contacts.map(q=>"<tr><td style='color:"+q.color+"'>"+q.label+"</td><td>"+
 [xyz(q.raw),xyz(q.model),xyz(q.centre),num(q.ds),num(q.dm),num(q.area)].join("</td><td>")+"</td></tr>").join("");
 detail();display();
}
el("lead").replaceChildren(...Object.entries(data).map(([k,x])=>new Option(k+" · "+x.title,k)));
function openLead(){el("lead").value=Object.hasOwn(data,location.hash.slice(1))?location.hash.slice(1):"A";choose()}
el("lead").onchange=()=>{location.hash=el("lead").value}; window.onhashchange=openLead;
el("contact").onchange=detail;el("layer").onchange=display;el("arms").onchange=display;
for(const name of ["front","back","top","side"])el(name).onclick=()=>{
 const camera=cam();
 if(name==="back")camera.eye.y=1.16;
 if(name==="side")camera.eye={x:-1.16,y:0,z:0};
 if(name==="top"){camera.eye={x:0,y:0,z:1.16};camera.up={x:0,y:1,z:0}}
 window.ready=Plotly.relayout(scene,{"scene.camera":camera,"scene.aspectratio":scale()})
};
openLead();
"""


def gallery(r, leads, links):
    from build12 import status
    who=r["who"]
    prior=read(PREV/(who+"_view.json"))
    data={}
    for code,items in leads.items():
        if code.startswith("AE5"):
            note="Только эскиз. Конфликт V− с токовым контактом ТТРКГ. Положение, размер и сторона не подтверждены."
        elif code=="T3_alt":
            note="Перенос I+ и I− примерно на 69,6 мм. Применение заблокировано."
        else:
            state,reason,_=status(who,code,items)
            note=WORDS[state].capitalize()+" · "+reason
        info=links.get((who,"AE5" if code.startswith("AE5") else code),[])
        if code[0] not in "LR" and code!="A":
            note+=" · "+context(info)
        elif code=="A":
            note+=" · пробы по каждому сеансу перечислены в sessions.csv"
        else:
            note+=" · 19.11, "+("BEI1" if code.startswith("R") else "BEI2")
        group=[]
        for i,q in enumerate(items):
            v={k:q[k] for k in ("raw","model","centre","initial","skin","side","area","transfer","ds","dm","polygons") if k in q}
            v.update(role=tag(q),label=tag(q)+"  "+q.get("position",""),color=color(q))
            if code in prior["leads"]:
                earlier=prior["leads"][code][i]
                require(np.array_equal(earlier["raw"],q["raw"]),"Чужой срез")
                v.update(slice=earlier["slice"],patch=earlier["patch"])
            else:
                sl = tt_slice(r,v) if "side" in q else view.axial(r["ct_data"],r["step"],r["origin"],q["raw"],tag(q),color(q))
                v.update(slice=view.encode(sl,"JPEG"),patch=view.encode(local_patch(v,color(q))))
            group.append(v)
        data[code]=dict(title=title(code),note=note,links=pages(who,code),contacts=group)
    helpers=(ES/"geometry/viewer.html").read_text(encoding="utf-8")
    helpers=helpers[helpers.index("function mesh("):helpers.index("function make(")]
    def js(obj):
        return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":"),default=lambda a:a.tolist())
    html=(STYLE+"<h1>У"+who[1]+" · Размещение электродных сборок</h1>"+BODY+
          "<script>"+view.get_plotlyjs()+"</script><script>const g="+js(prior["components"])+",data="+
          js(data)+";"+helpers+SCRIPT+"</script></body></html>")
    (OUT/(who+".html")).write_text(html,encoding="utf-8",newline="\n")


def fold_sheet(r,q):
    """Проверка спорной линии У1 в плоскости Y = const через V−."""
    from surface_check import section, upper
    from sources12 import close
    img,d=head("U1","Правый бок   /   BV60   ·   V−",
               "Сечение при постоянном Y через исходную метку. Ось вправо направлена наружу (−X), вверх — к голове (+Z).",1220)
    nearest=np.array(q["raw"])
    shifts=np.array([-1.,-.01,-.001,0.,.001,.01,1.])
    queries=nearest+shifts[:,None]*[0,0,1]
    flip=np.array([-1.,1.,1.])
    def local(value):
        return np.asarray(value)[...,[1,0,2]]*[1,-1,1]
    for j,key in enumerate(("native","boundary")):
        body=r[key]
        tri=body.points[body.faces.reshape(-1,4)[:,1:]].astype(float)
        tri=tri[(np.abs(tri-nearest).min(axis=1)<8).all(axis=1)]
        coords=section(local(tri),local(nearest))
        gap=np.array(list(upper(tri*flip,queries*flip,0)))
        close(gap[3],q["ct_ray"] if j==0 else q["model_ray"])
        # Независимое пересечение отрезков прямой Z = 0 с учётом плоского участка.
        hits=[]
        for a,b in coords:
            if abs(a[1])<1e-8:
                hits.append(a[0])
            if abs(b[1])<1e-8:
                hits.append(b[0])
            if a[1]*b[1]<0:
                hits.append(a[0]-a[1]*(b[0]-a[0])/(b[1]-a[1]))
        close(max(hits),gap[3],1e-6)
        tile_img=Image.new("RGB",(920,768),DARK)
        g=ImageDraw.Draw(tile_img)
        for k in range(-4,5):
            x=460+100*k
            y=384-100*k
            tone=SUB if k==0 else "#233947"
            g.line((x,0,x,768),tone,2)
            g.line((0,y,920,y),tone,2)
        for a,b in np.rint(coords*[100,-100]+[460,384]).astype(int):
            g.line((tuple(a),tuple(b)),INK,5)
        g.ellipse((450,374,470,394),fill=BLUE,outline=DARK,width=2)
        x=460+100*gap[3]
        g.ellipse((x-10,374,x+10,394),fill=AMBER,outline=DARK,width=2)
        label(g,(35,724),"1 деление = 1 мм",23,SUB,True)
        start=38+j*964
        caption=("КТ · наружная поверхность","L0 · поверхность модели")[j]
        label(d,(start,172),caption+"   "+(f"{gap[3]:+.4f} мм").replace(".",","),29,INK,True)
        img.paste(tile_img,(start,210))
        msg=f"При смещении среза на −0,01 и +0,01 мм получено {gap[1]:+.4f} и {gap[5]:+.4f} мм"
        line(d,start,1014,msg.replace(".",","),22,920)
    label(d,(40,1082),"Голубая точка — V−. Жёлтая — крайнее наружное пересечение на той же линии X. Смещения отсчитаны от V−.",25,INK)
    label(d,(40,1145),"Значение зависит от уровня среза. Прилегание не установлено. Новая геометрия требует отдельной проверки.",25,AMBER,True)
    img.save(OUT/"U1_BV60_fold.png")
