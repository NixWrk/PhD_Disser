"""Экспорт одиночных размещений и геометрии площадок. Решателей нет."""
import argparse
import csv
import hashlib
import json
import platform
import shutil
from collections import Counter
from importlib.metadata import version
from itertools import combinations

import numpy as np

from sources12 import (HERE, OUT, PREV, PEOPLE, ROOT, PROJECT, ES, PINS, QC, MANIFEST,
                       catalogue, previous, load, read, require, sha, rows)
from geometry12 import assemble, verify, POLES, N

CONTACT = "person,lead,pole,x_mm,y_mm,z_mm,source,status"
STATUS = "person,lead,status,reason,origin"
PAD = ("person,lead,source,pole,status,index,kind,nominal_diameter_mm,area_mm2,extent_mm,offset_mm,"
       "transfer_mm,raw_to_ct_mm,raw_to_L0_mm,margin_mm,model_x_mm,model_y_mm,model_z_mm,"
       "centre_x_mm,centre_y_mm,centre_z_mm,clip_radius_mm,faces_count,angle_deg,axial_mm,"
       "arc_mm,position,side,patch_qc,flag,wire_polarity,max_chord_mm,equivalent_diameter_mm,"
       "ct_ray_mm,L0_ray_mm,L0_projected_ray_mm")
MISSING = "нет индивидуальной привязки, стороны и полярности АЕПС‑5"


def status(who, code, items):
    if code == "AE5":
        return "missing", ("018, BEI2, " if who == "U2" else "нет пробы, ")+MISSING, "protocol"
    if who == "U1" and code == "T3":
        return "review", "оба токовых центра на обрезе КТ, площадки исключены", "placements"
    if who == "U1" and code == "BV60":
        require(items[2].get("flag")=="lateral_fold","Контроль поперечной дуги У1")
        return "review", "нет пробы, V− на перегибе контура КТ, проверить прилегание", "own_arc"
    if who == "U2" and code in ("R100","R200"):
        return "review", ("I−" if code == "R100" else "V−")+" на перегибе L0, проверить контур", "placements"
    if not items or any(q["qc"]!="pass" for q in items):
        return "review", "отказ геометрической проверки", "geometry"
    if code == "A_rev":
        return "proposal", ("008, контроль взаимности" if who=="U1" else "нет пробы") + ", обмен I и V без смены сторон", "swap_A"
    if code == "A14" and who == "U1":
        return "proposal", "нет пробы, четыре V через 90° на каждой модели руки", "own_cylinder"
    if code.startswith("BV"):
        return "proposal", ("нет пробы" if who=="U1" else "проверить знак и пассивные площадки") + ", поперечная дуга", "own_arc"
    if code.startswith("B") and items[0]["kind"] == "clipped_disk":
        return "proposal", "нет пробы, свой продольный контур и общий центр", "own_arc"
    if code == "A":
        return "prior", "сверено с ЭС2.2, продолжения рук искусственные", "placements"
    if code in ("A22","A14"):
        return "prior", ("004, для 005 вариант рук не установлен" if code == "A14" else "верх и низ на обеих моделях рук"), "catalog_L0"
    if code.startswith("B"):
        return "prior", "продольная дуга справа, координаты заданы на модели", "catalog_L0"
    if code.startswith("T"):
        return "prior", "исходная разметка, " + ("без записи" if who=="U1" else f"проба {int(code[1:])+10:03d}"), "placements"
    return "prior", "контур спины, " + ("нет пригодной пульсовой пары" if code[1:]=="60" else "измерение положения отсутствует"), "placements"


def write_table(path, header, data):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(header.split(","))
        for row in data:
            require(len(row)==len(header.split(",")), "Схема "+path.name)
            writer.writerow(row)


def dump(path, values):
    def plain(x):
        if isinstance(x,np.ndarray):
            return x.tolist()
        if isinstance(x,np.generic):
            return x.item()
        raise TypeError(type(x))
    data = (json.dumps(values,default=plain,ensure_ascii=False,allow_nan=False,indent=1)+"\n").encode()
    if path.name=="patches.json":
        require(hashlib.sha256(data).hexdigest()==
                "777474c4bd3091bf32f5b7c6a322bbed891525e6731674224da51cf3188ae957",
                "Изменился вход сгущения. Проверить новую версию до передачи.")
    if not path.exists() or path.read_bytes()!=data:
        path.write_bytes(data)


def packet(q, *, review=False):
    require(q["qc"] == "pass" and not q["cut"] and
            (not q.get("flag") or (review and q["flag"]=="lateral_fold")), "Отказ площадки")
    row = dict(pole=q["pole"], xyz=q["model"], area=q["area"], centre=q["centre"],
               qc="review" if review else "pass")
    if q["kind"] == "saved_faces":
        row["faces"] = q["faces"]
    else:
        row["radius"] = q["radius"]
    return row


def export(who, leads, links, tables, packets):
    for (u,code),sessions in links.items():
        if who != u:
            continue
        items = leads.get(code,[])
        value,reason,origin = status(u,code,items)
        tables["status"].append([u,code,value,reason,origin])
        # У1 BV60 сохраняет центры первой версии исключительно для сгущения сетки.
        retained = (u,code)==("U1","BV60")
        if value in ("proposal","prior") or retained:
            packets[u][code] = [packet(q,review=retained) for q in items]
        for j,q in enumerate(items,1):
            area = f"{q['area']:.8f}" if "area" in q else "NA"
            ref = f"{q['source']}|{q['kind']}|d_nom_mm=5|area_mm2={area}"
            for table,field in (("contacts","model"),("raw_contacts","raw")):
                tables[table].append([u,code,q["pole"],*q[field],ref,value])
            tables["pads"].append([u,code,ref,q["pole"],value,j,q["kind"],5,
                q.get("area"),q.get("extent"),q.get("offset"),q.get("transfer"),q["ds"],q["dm"],q["margin"],
                *q["model"],*q.get("centre",[None]*3),q.get("radius"),len(q["faces"]) if "faces" in q else None,
                q.get("angle"),q.get("distance"),q.get("arc"),q.get("position"),q.get("side"),q["qc"],
                q.get("flag") or (q["qc"] if q["qc"]!="pass" else ""), "unverified", q.get("span"),
                2*np.sqrt(q["area"]/np.pi) if "area" in q else None,
                q.get("ct_ray"),q.get("model_ray"),q.get("projected_ray")])
        for (i,p),(j,q) in combinations(enumerate(items,1),2):
            def distance(key):
                return np.linalg.norm(q[key]-p[key]) if key in q and key in p else None
            tables["distance"].append([u,code,i,j,p["pole"],q["pole"],distance("raw"),distance("model"),
                   distance("centre"),abs(q["arc"]-p["arc"]) if "arc" in q else None])
        for z in sessions:
            tables["sessions"].append([u,code,z["date"],z["record"],z["posture"],z["slot"],
                                        int(z["tentative"]),z["comment"],value])
    detail = {}
    for code,items in leads.items():
        detail[code] = [{k:v for k,v in q.items() if k not in ("ref","old","nodes")} for q in items]
    dump(OUT/(who+"_detail.json"),detail)


def joint(who,leads,links,output):
    # Пробы разделены по дате, позе и идентификатору даже при одинаковых контактах.
    seen = set()
    for (u,_),entries in links.items():
        if u != who:
            continue
        for row in entries:
            key = (u,row["date"],row["record"],row["posture"])
            if key in seen:
                continue
            seen.add(key)
            a,b = row["BEI1"].rstrip("?"), row["BEI2"]
            common = gap = None
            if a in leads and b in leads:
                s,t = (set.union(*(q["nodes"] for q in leads[c])) for c in (a,b))
                common = len(s & t)
                gap = min(np.linalg.norm(i["model"]-j["model"]) for i in leads[a] for j in leads[b])
                require(not common and gap > 5, "Пересечение в паре")
            output.append([*key,row["BEI1"],row["BEI2"],common,gap,row["comment"]])


def build(images=True):
    OUT.mkdir(exist_ok=True)
    require("/private/" in (HERE/".gitignore").read_text().splitlines(), "Защита каталога")
    links = catalogue()
    products = previous()
    tables = {k:[] for k in ("status","contacts","raw_contacts","pads","distance","sessions","pairs")}
    packets = {u:{} for u in PEOPLE}
    data = {}
    if images:
        for name in products:
            if name.endswith(".png") and name.startswith(PEOPLE):
                shutil.copyfile(PREV/name,OUT/name)
    for u in PEOPLE:
        r = load(u)
        leads = assemble(r)
        print(u,dict(verify(r,leads)),flush=True)
        export(u,leads,links,tables,packets)
        joint(u,leads,links,tables["pairs"])
        data[u] = {"inputs":r["hashes"],"historical_context":r["contexts"]}
        if images:
            from sheets12 import draw
            draw(r,leads,links)
        del leads,r
    headers = {"contacts":CONTACT,"raw_contacts":CONTACT,"pads":PAD,"status":STATUS,
               "distance":"person,lead,i,j,pole_i,pole_j,raw_mm,L0_mm,centres_mm,arc_mm",
               "sessions":"person,lead,date,record,posture,channel,tentative,comment,status",
               "pairs":"person,date,record,posture,BEI1,BEI2,common_nodes,min_L0_mm,comment"}
    require(len(tables["status"])==52 and len(tables["contacts"])==220 and len(tables["pairs"])==51,
            "Неполная выдача")
    for name,rows_ in tables.items():
        write_table((HERE if name=="status" else OUT)/(name+".csv"),headers[name],rows_)
    dump(OUT/"patches.json",packets)
    summary = []
    for u,code,value,reason,origin in tables["status"]:
        group = [q for q in rows(OUT/"pads.csv") if (q["person"],q["lead"])==(u,code)]
        def bound(field, op):
            nums = [float(q[field]) for q in group if q[field]]
            return round(op(nums),6) if nums else None
        summary.append([u,code,value,len(group),*(sum(q["pole"]==p for q in group) for p in POLES),
            sum(q["patch_qc"]=="pass" for q in group),len(packets[u].get(code,[])),
            bound("area_mm2",min),bound("area_mm2",max),bound("max_chord_mm",min),bound("max_chord_mm",max),
            bound("offset_mm",max),bound("transfer_mm",max),0])
    write_table(HERE/"checks.csv","person,lead,status,contacts,I+,V+,V-,I-,geometry_pass,exported,"
                "min_area_mm2,max_area_mm2,min_span_mm,max_span_mm,max_offset_mm,max_transfer_mm,wire_verified",
                summary)
    if images:
        from sheets12 import index
        index(tables["status"])
    versions = {k:version(k) for k in ("numpy","scipy","pyvista","pillow","vtk","nibabel","trimesh","shapely")}
    files = [OUT/(k+".csv") for k in headers if k!="status"]
    files.extend([OUT/"patches.json",*(OUT/(u+"_detail.json") for u in PEOPLE)])
    if images:
        files += [OUT/"index.html",*OUT.glob("U*.html"),*OUT.glob("U*.png")]
    code = [*HERE.glob("*.py"), ROOT/"tools/ct_fem_contact_placement.py",
            ES/"placements/sheets.py",ES/"placements/contacts.py",ES/"placements/plates.py",
            ES/"placements/build.py",ES/"placements/surface_check.py",ES/"geometry/prepare_view.py",
            ES/"geometry/landmarks.py", ES/"paired/pads.py"]
    dump(OUT/"manifest.json",dict(persons=data,prior=MANIFEST,qc=QC,roster=PINS,python=platform.python_version(),
         versions=versions, frame="LPS mm", status="exploratory_hypothesis_not_validated", sheets=images,
         code={str(p.relative_to(ROOT)):sha(p) for p in code},status_csv=sha(HERE/"status.csv"),
         checks_csv=sha(HERE/"checks.csv"),products={p.name:sha(p) for p in sorted(files)}))
    print("Состояния",dict(Counter(row[2] for row in tables["status"])),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only",action="store_true")
    build(not parser.parse_args().tables_only)
