"""Original CT pixels and original A markers; only the synthetic arms can change."""
import argparse
import io
from inputs_iii import (OUT,HERE,PADS,GEOMETRY,ES,SUBJECTS,FIXED,SERIES_II,ad,series,
                        read,require,pinned,sha,np,loadmat,anatomy,load_archive,room,
                        write,encode,digest,SIDES)
from refined import original_plan,read_grid,read_shape
from landmarks import nib
from sheets import legend
from prepare_view import label, INK, AMBER, BLUE, LUNG, PAPER, CARD, SUB, SCALE
from PIL import Image,ImageDraw
import cv2

cv2.setNumThreads(1)
W,H = 3740,6600
PAD = 64
PW = 1700+2*PAD
BASE = (8,17,26)
PURPLE = (101,84,130)
LIGHT = "#d6c6ff"
ROLES = ("I+","V+","V−","I−")
NAMES = dict(reference="Опорный цилиндр",oval="Овал между контактами",
             radius="Уменьшение радиуса между контактами",taper="Сужение к торцу",
             longer="Удлинение за токовыми контактами",junction="Изменение у стыка с плечом")
LABELS = dict(reference="Опорная форма",oval="Овал",radius="Уменьшение радиуса",
              taper="Сужение к торцу",longer="Удлинение",junction="Изменение стыка")


def decimal(number,places=3):
    return f"{number:.{places}f}".replace(".",",")


def audit_inputs():
    data = read(OUT/"audit.json")
    require(data["ok"] and data["series_ii"]==SERIES_II and data["root_manifest"]==ad.MANIFEST
            and data["surfaces"]==36 and data["contacts"]==648,"incomplete geometry audit")
    for group in ("programs","tables"):
        require(all(sha(HERE/f)==h for f,h in data[group].items()),"audit source changed")
    for key,v in data["proof"].items():
        if "npz" in v:
            tag,shape = key.rsplit("_",1)
            require(sha(GEOMETRY/tag/(shape+".npz"))==v["npz"] and
                    sha(GEOMETRY/tag/(shape+".mat"))==v["nodes"] and
                    sha(GEOMETRY/tag/(shape+".json"))==v["marker"],"geometry changed")
    return data


def source(s,archive):
    # Read the original affine and dimensions without converting the clinical CT to a new image.
    source = archive[0]["inputs"][s]["files"]["ct"]
    require(sha(source["path"])==source["sha256"],"source CT")
    ct = nib.load(source["path"])
    affine = np.diag([-1.,-1.,1.,1.])@ct.affine
    ori = nib.orientations.io_orientation(affine)
    actual = affine@nib.orientations.inv_ornt_aff(ori,ct.shape)
    shape = np.array(ct.shape)[np.argsort(ori[:,0])]
    step = actual.diagonal()[:3]
    lo = actual[:3,3]-.5*step
    hi = lo+step*shape
    require(SCALE==2 and (step>0).all(),"scale")
    a = read(PADS/f"{s}_L1_L2.json")
    path = PADS/f"{s}_L1_L2.png"
    require(a["subject"]==s and a["png"]==sha(path)==original_plan()[s+"_L2_fresh"]["sheet"]
            and a["scale_px_per_mm"]==SCALE,"original plate")
    manifest = pinned(series.DATA/"manifest_CT.json",series.ARCHIVE)
    name = f"{s}_contacts.json"
    contacts = pinned(series.DATA/name,manifest["products"][name])
    require(contacts["contacts_source"]["ct"]==source["sha256"],"wrong CT")
    arm = contacts["leads"]["A"]
    require([q["role"] for q in arm]==list(ROLES),"arm poles")
    x0 = round(850+lo[0]*2)
    x1 = x0+round(2*(hi[0]-lo[0]))
    frames = []
    with Image.open(path) as old:
        for index,(title,axis) in enumerate((("front",2),("above",1))):
            left,top = a["boxes"][title]
            require((left,top)==((110,1086),(1990,1086))[index],"view panel")
            tile = old.crop((left,top,left+1700,top+960))
            reference = np.full((960,PW,3),BASE,dtype=np.uint8)
            reference[:,PAD:PAD+1700] = np.asarray(tile)
            height = round(2*(hi[axis]-lo[axis]))
            upper = hi[axis]+(480-height/2)/2
            frame = dict(axis=axis,x0=x0+PAD,x1=x1+PAD,upper=upper,pixels=reference)
            xy = project(np.array([q["raw"] for q in arm]),frame)
            require(np.all(xy[:2,0]<x0+PAD) and np.all(xy[2:,0]>x1+PAD),"anatomical sides")
            for k,(u,v) in enumerate(xy):
                require(tuple(reference[v,u])==(11,23,32),"marker centre")
                require(tuple(reference[v+5,u])==((255,202,98) if k in (0,3) else (82,220,255)),
                        "marker polarity")
            frame["xy"] = xy
            frames.append(frame)
    return frames


def project(x,frame):
    return np.rint(np.c_[PAD+850+2*x[:,0],2*(frame["upper"]-x[:,frame["axis"]])]).astype(np.int32)


def silhouette(x,b,frame):
    x0,x1 = frame["x0"],frame["x1"]
    screen = project(x,frame)
    outside = ((screen[:,0]<x0)|(screen[:,0]>=x1))[b].any(1)
    tris = screen[b[outside]]
    require(tris[:,:,0].min()>0 and tris[:,:,0].max()<PW-1,"clipped arm")
    mask = np.zeros((960,PW),np.uint8)
    for t in tris:
        cv2.fillConvexPoly(mask,t,1)
    mask[:,x0:x1] = 0
    return mask.astype(bool)


def draw_panel(x,b,frame):
    orig = frame["pixels"]
    old = frame["reference"]
    new = silhouette(x,b,frame)
    plane = orig.copy()
    inside = (orig==PURPLE).all(2)
    blank = (orig==BASE).all(2)
    require(not (inside&~old).any() and not (old&blank).any(),"reference arm raster")
    minus,plus = old&~new,new&~old
    plane[minus&inside] = BASE
    plane[plus&blank] = PURPLE
    # Keep annotation boxes, CT pixels, dashed borders and all pole centres unchanged.
    changed = (plane!=orig).any(2)
    require(not changed[:,frame["x0"]:frame["x1"]+1].any(),"changed CT view")
    for u,v in frame["xy"]:
        require(not changed[v-11:v+12,u-11:u+12].any(),"changed contact symbol")
    return Image.fromarray(plane),dict(pixels=int(changed.sum()),added=int(plus.sum()),
                                     removed=int(minus.sum()),ct_changed=0,markers_changed=0)


def render(s,m,g,frames):
    img = Image.new("RGB",(W,H),PAPER)
    d = ImageDraw.Draw(img)
    label(d,(38,51),f"У{s[1]}   /   ТТРКГ 1×1 сверху на руках   ·   Шесть вариантов формы",48,INK,True)
    legend(d,W-810,51)
    label(d,(40,116),"КТ на глубоком вдохе   ·   П и Л — стороны участника   ·   Пунктиром отмечены границы КТ. Фиолетовым показаны искусственные продолжения рук.",30,SUB)
    label(d,(W-39,116),"Серия III   /   L0, L1, L2   ·   «Скорпион», 100 кГц",29,INK,True,"rm")
    for frame in frames:
        frame["reference"] = silhouette(m.x,m.boundary,frame)
    records = []
    for i,shape in enumerate(FIXED):
        raw,_,header = read_shape(s,2,shape,g)
        # Trace the actual outer faces on their verified parent triangles to avoid
        # 1-pixel edge rounding differences introduced solely by subdivision.
        x = raw["x"][:len(m.x)]
        require(np.array_equal(x,m.combine(shape)[0]),"original surface")
        max_shift = float(np.linalg.norm(x-m.x,axis=1).max())
        y = 161+i*1044
        d.rounded_rectangle((24,y,W-24,y+1030),16,fill=CARD)
        label(d,(43,y+34),f"{i+1:02d}   /   "+NAMES[shape],34,INK,True)
        label(d,(1860,y+34),"Спереди   ·   Правая сторона слева",26,SUB,False,"rm")
        label(d,(1885,y+34),"Сверху   ·   Спина вверху, грудь внизу",27,SUB)
        note = ("Центры заданы на модели рук" if shape=="reference" else
                "Наибольшее перемещение узла   "+decimal(max_shift)+" мм")
        label(d,(W-46,y+34),note,27,LIGHT,True,"rm")
        for j,frame in enumerate(frames):
            panel,check = draw_panel(x,m.boundary,frame)
            if shape=="reference":
                require(check["pixels"]==0,"reference changed")
            xy = (35+1842*j,y+64)
            img.paste(panel,xy)
            records.append(dict(shape=shape,view=("front","above")[j],xy=xy,npz=header["sha"],**check))
    label(d,(40,6464),"Размещение электродных сборок сохранено. Для каждой руки расстояние между метками I и V равно 100 мм. Размер символов увеличен.",30,INK)
    label(d,(W-41,6464),"Масштаб всех проекций   /   2 пикселя на мм",27,INK,True,"rm")
    history = "19.11   /   BEI2 с правой задней сборкой" + ("     ·     05.10   /   BEI1 с ТЕПС" if s=="U2" else "")
    label(d,(40,6537),"Положение на коже не измерено. Изменение стыка меньше одного пикселя. Стык и состав показаны на отдельных листах.",28,SUB)
    label(d,(W-41,6537),history,27,SUB,False,"rm")
    return img,records


def check_pixels(img,frames,records):
    require(img.size==(W,H) and len(records)==12,"sheet dimensions")
    for i,r in enumerate(records):
        left,top = r["xy"]
        f = frames[i%2]
        pixels = np.asarray(img.crop((left,top,left+PW,top+960)))
        changed = (pixels!=f["pixels"]).any(2)
        require(int(changed.sum())==r["pixels"] and
                not changed[:,f["x0"]:f["x1"]+1].any(),"CT pixels")
        for u,v in f["xy"]:
            require(not changed[v-11:v+12,u-11:u+12].any(),"pole position")
        if i<2:
            require(not changed.any(),"L0 pixels")
    return True


def save(img,name,preview=False):
    if preview:
        img.thumbnail((1800,2200))
        img.save(OUT/(name+"_preview.png"))
        return
    buf=io.BytesIO()
    img.save(buf,format="PNG",compress_level=5)
    write(OUT/(name+".png"),buf.getvalue())
    return digest(buf.getvalue())


def build(s,archive,preview=False):
    room()
    m = anatomy(s,archive)
    g = read_grid(s,2,original_plan(),m)
    frames = source(s,archive)
    img,records = render(s,m,g,frames)
    check_pixels(img,frames,records)
    stamp = save(img,s,preview)
    print(s,[(r["shape"],r["view"],r["pixels"]) for r in records],stamp,flush=True)
    if not preview:
        with Image.open(OUT/(s+".png")) as saved:
            check_pixels(saved,frames,records)
        write(OUT/(s+".json"),encode(dict(sheets=stamp,panels=records,ct_source=series.ARCHIVE,
                                         approved=sha(PADS/f"{s}_L1_L2.png"),scale_px_mm=SCALE)))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--subject",choices=SUBJECTS)
    cli.add_argument("--preview",action="store_true")
    args = cli.parse_args()
    room()
    audit_inputs()
    archive = load_archive()
    for s in ([args.subject] if args.subject else SUBJECTS):
        build(s,archive,args.preview)
