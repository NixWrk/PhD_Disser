"""Keep the original CT plate intact and append per-contact footprints to a local copy."""
import numpy as np
from scipy.io import loadmat
from PIL import Image,ImageDraw
from run import WORK,PRIVATE,read,sha,require
from prepare_view import PAPER,CARD,AMBER,BLUE,INK,SUB,label


def draw(subject,name):
    folder=WORK/f'{subject}_L0'
    info=read(folder/'pads.json')
    outlines=read(folder/'outlines.local.json')
    audit=read(PRIVATE/(name+'.local.json'))
    m=loadmat(info['path'],variable_names=['nodes_mm'])
    pad=loadmat(info['pads'])
    base=Image.open(PRIVATE/(name+'.png'))
    w,h=base.size
    img=Image.new("RGB",(w,h+845),PAPER)
    img.paste(base,(0,0))
    d=ImageDraw.Draw(img)
    label(d,(32,h+27),'Границы расчётных площадок   /   вид по местной нормали',32,INK,True)
    label(d,(32,h+72),'Диаметр равновеликого круга 5 мм. Белый крест — центр проекции на сетку. Точка — центр площади. Число — расстояние от исходного центра, мм.',23,SUB)
    for row in info['contacts']:
        s=row['tepc'];k=['I+','V+','V-','I-'].index(row['role'])
        x=25+357*(s-2); y=h+126+137*k
        col=AMBER if k in (0,3) else BLUE
        if k==0:label(d,(x,y-14),f'ТЕПС-{s}',22,INK,True)
        d.rounded_rectangle((x,y+5,x+342,y+133),10,fill=CARD)
        v=np.asarray(outlines[f'{s}_{k+1}'][0])
        orig=np.array(audit['reference_closest_mm'][4*(s-2)+k])
        polygons=[np.asarray(z) for z in outlines[f'{s}_{k+1}']]
        q=np.vstack(polygons)-orig
        _,_,axes=np.linalg.svd(q,full_matrices=False)
        basis=axes[:2].T
        n=pad[f'nodes{s}_{k+1}'].ravel()-1
        weights=pad[f'mass{s}_{k+1}'].sum(axis=1)
        mid=np.average(m['nodes_mm'][n],axis=0,weights=weights)
        require(abs(np.linalg.norm(mid-orig)-row['offset_mm'])<1e-6,'centre')
        screen=lambda pts:((pts-orig)@basis*19+[x+69,y+69]).round().astype(int)
        for pol in polygons:d.polygon([tuple(z) for z in screen(pol)],fill=col,outline='#40748b')
        cx,cy=screen(mid)
        d.ellipse((cx-5,cy-5,cx+5,cy+5),fill='#0a1a22')
        d.line((x+57,y+69,x+81,y+69),fill='white',width=2)
        d.line((x+69,y+57,x+69,y+81),fill='white',width=2)
        label(d,(x+145,y+37),row['role'].replace('-','−'),26,col,True)
        label(d,(x+205,y+37),f"{row['area_mm2']:.3f} мм²".replace('.',','),20,INK)
        label(d,(x+145,y+86),f"{row['raw_to_patch_mm']:.3f} мм".replace('.',','),23,SUB)
    if subject=='U1':
        label(d,(392,h+260),'Исключена из решения',22,AMBER)
        label(d,(392,h+302),'Два центра на обрезе КТ',22,SUB)
    label(d,(33,h+745),'ТТРКГ   /   1×1 сверху на руках, 100 мм между токовым и измерительным электродами. Исходные площадки сохранены.',23,INK)
    label(d,(33,h+799),'Каждая площадка показана в собственной плоскости. Ориентацию электродов на теле см. на верхнем листе. Величина переноса не равна ошибке установки.',22,SUB)
    img.save(WORK/f'{subject}_contacts.png')


if __name__=='__main__':
    for s,n in [('U1','nik'),('U2','georg')]:draw(s,n)
