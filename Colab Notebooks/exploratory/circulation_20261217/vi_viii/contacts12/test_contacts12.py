"""Проверка выходных файлов и отказов на искусственных входах."""
import hashlib
from collections import Counter, defaultdict
from html.parser import HTMLParser
import unittest

import numpy as np
from scipy.io import loadmat

from build12 import CONTACT, STATUS, packet
from sources12 import (OUT, HERE, PEOPLE, SAVED, POLES, ROOT, catalogue, rows, read,
                       sha, previous, close, validate_frame, read_plans)
from geometry12 import groups, lateral_check, connected


def moments(polygons):
    # Другой центр триангуляции. Сумма площадей ориентированных секторов вокруг
    # среднего вершин каждого выпуклого многоугольника, без матриц решателя.
    area, first = 0., np.zeros(3)
    for polygon in polygons:
        p = np.array(polygon)
        m = p.mean(0)
        q = np.roll(p,-1,axis=0)
        da = np.linalg.norm(np.cross(p-m,q-m),axis=1)/2
        area += da.sum()
        first += da @ ((m+p+q)/3)
    return area,first/area


class Failures(unittest.TestCase):
    def test_poles(self):
        points=np.array([[0,0,i] for i in [0,20,60,80]])
        groups("B80",POLES,points)
        for key in ("A14","A22"):
            self.assertRaises(ValueError,groups,key,POLES,points)
        self.assertRaises(ValueError,groups,"B80",POLES[::-1],points)
        self.assertRaises(ValueError,groups,"B80",POLES,points[[0,0,2,3]])
        self.assertRaises(ValueError,groups,"B80",POLES,points*np.nan)

    def test_frame(self):
        valid=dict(subject_alias="a",coordinates=dict(nifti_frame="RAS",geometry_frame="LPS",units="mm"))
        validate_frame(valid,"a")
        self.assertRaises(ValueError,validate_frame,valid,"b")
        for field,value in (("units","m"),("geometry_frame","RAS")):
            wrong=dict(valid,coordinates={**valid["coordinates"],field:value})
            self.assertRaises(ValueError,validate_frame,wrong,"a")

    def test_side_and_distance(self):
        p=np.array([[-10,1,z] for z in [0,15,45,60]])
        lateral_check(p,2,60,[0,0,0])
        for bad in (p[::-1],p*[-1,1,1],p*[1,1,2]):
            self.assertRaises((ValueError,AssertionError),lateral_check,bad,2,60,[0,0,0])

    def test_disconnected(self):
        self.assertFalse(connected([[0,1,2],[2,3,4]]))
        self.assertTrue(connected([[0,1,2],[2,3,4],[1,2,3]]))
        self.assertRaises(ValueError,packet,dict(qc="pass",cut=True))
        self.assertRaises(ValueError,packet,dict(qc="pass",cut=False,flag="posterior_fold"))
        self.assertRaises(ValueError,packet,dict(qc="pass",cut=False,flag="lateral_fold"))


class Output(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.status={(t["person"],t["lead"]):t["status"] for t in rows(HERE/"status.csv")}
        cls.patches=read(OUT/"patches.json")

    def test_contract(self):
        for path,fields,count in [(HERE/"status.csv",STATUS,52),(OUT/"contacts.csv",CONTACT,220),
                                   (OUT/"raw_contacts.csv",CONTACT,220)]:
            data=rows(path)
            self.assertEqual(len(data),count)
            self.assertEqual(",".join(data[0]),fields)
        self.assertEqual(list(self.status),list(catalogue()))
        self.assertEqual(Counter(self.status.values()),dict(prior=38,proposal=8,review=4,missing=2))
        self.assertEqual(len(rows(OUT/"distance.csv")),422)
        for key in (("U1","T3"),("U1","BV60"),("U2","R100"),("U2","R200")):
            self.assertEqual(self.status[key],"review")
        for u in PEOPLE:
            self.assertEqual(self.status[u,"AE5"],"missing")
            self.assertEqual(set(self.patches[u]),{k for (person,k),v in self.status.items()
                              if person==u and (v in ("prior","proposal") or (u,k)==("U1","BV60"))})

    def test_release(self):
        data=(OUT/"patches.json").read_bytes()
        self.assertEqual(data.count(b'"qc": "review"'),4)
        self.assertEqual(data.count(b'"qc": "pass"'),204)
        self.assertEqual(sha(OUT/"patches.json"),"777474c4bd3091bf32f5b7c6a322bbed891525e6731674224da51cf3188ae957")
        self.assertEqual(hashlib.sha256(data.replace(b'"qc": "review"',b'"qc": "pass"')).hexdigest(),
                         "a20eda07bddd2813266246a087970136d706537241d0dc83ee4a2dc96b4617ad")
        for q in self.patches["U1"]["BV60"]:
            self.assertEqual(q["qc"],"review")

    def test_links_and_hashes(self):
        manifest=read(OUT/"manifest.json")
        self.assertEqual(sha(HERE/"status.csv"),manifest["status_csv"])
        self.assertEqual(sha(HERE/"checks.csv"),manifest["checks_csv"])
        for f,h in manifest["products"].items():
            self.assertEqual(sha(OUT/f),h,f)
        for f,h in manifest["code"].items():
            self.assertEqual(sha(ROOT/f),h,f)
        if not manifest["sheets"]:
            self.skipTest("Генерация только таблиц")
        for f,h in previous().items():
            if f.startswith(PEOPLE) and f.endswith(".png"):
                self.assertEqual(sha(OUT/f),h)
        links=[]
        class Links(HTMLParser):
            def handle_starttag(self,tag,attrs):
                if tag=="a":
                    links.append(dict(attrs)["href"])
        Links().feed((OUT/"index.html").read_text(encoding="utf-8"))
        self.assertGreater(len(links),100)
        for url in links:
            self.assertTrue((OUT/url.split("#")[0]).is_file(),url)

    def test_sessions(self):
        pairs=rows(OUT/"pairs.csv")
        self.assertEqual(len(pairs),51)
        self.assertEqual(len({(q["person"],q["date"],q["record"],q["posture"]) for q in pairs}),51)
        self.assertEqual(sum(q["common_nodes"]=="0" for q in pairs),48)
        self.assertEqual({q["record"] for q in pairs if q["common_nodes"]==""},{"002","003","018"})
        links=rows(OUT/"sessions.csv")
        self.assertEqual(len(links),100)
        self.assertEqual([(q["person"],q["record"],q["lead"]) for q in links if q["tentative"]=="1"],
                         [("U2","005","A14")])
        self.assertFalse(any(q["person"]=="U2" and q["record"] in ("006","011")
                             and q["lead"].startswith("A") for q in links))

    def test_physical_geometry(self):
        contacts=rows(OUT/"contacts.csv")
        initial=rows(OUT/"raw_contacts.csv")
        pads=rows(OUT/"pads.csv")
        keys=set()
        by_lead=defaultdict(list)
        for q,p,raw in zip(contacts,pads,initial,strict=True):
            for col in ("person","lead","pole","source","status"):
                self.assertEqual(q[col],p[col])
                self.assertEqual(q[col],raw[col])
            u,k=q["person"],q["lead"]
            self.assertNotIn((u,k,q["source"]),keys)
            keys.add((u,k,q["source"]))
            self.assertEqual(self.status[u,k],q["status"])
            by_lead[u,k].append((q,p,raw))
        def xyz(q):
            return np.array([float(q[k+"_mm"]) for k in "xyz"])
        self.assertEqual(len(by_lead),50)
        self.assertEqual(len(keys),220)
        for u in PEOPLE:
            subject,_,_=read_plans(u)
            mesh=loadmat(SAVED/subject/"materials/mesh.mat",variable_names=["nodes_mm","boundary"])
            x,b=mesh["nodes_mm"],mesh["boundary"].astype(int)-1
            obj=read(OUT/(u+"_detail.json"))
            for code,items in obj.items():
                group=by_lead[u,code]
                if not group:
                    self.assertIn(code,("AE5_R","AE5_L","T3_alt"))
                    continue
                groups(code,[q["pole"] for q,p,raw in group],[xyz(q) for q,p,raw in group])
                for i,(v,(q,p,raw)) in enumerate(zip(items,group,strict=True)):
                    close(v["raw"],xyz(raw))
                    close(v["model"],xyz(q))
                    if "area" not in v:
                        self.assertEqual((u,code),("U1","T3"))
                        continue
                    area,centre=moments(v["polygons"])
                    close(area,float(p["area_mm2"]))
                    close(centre,v["centre"])
                    close(float(p["transfer_mm"]),np.linalg.norm(centre-xyz(raw)))
                    if code not in self.patches[u]:
                        continue
                    a=self.patches[u][code][i]
                    self.assertEqual(a["pole"],q["pole"])
                    close(xyz(q),a["xyz"])
                    close(centre,a["centre"])
                    close(area,a["area"])
                    self.assertNotEqual("faces" in a,"radius" in a)
                    if "faces" in a:
                        fid=np.array(a["faces"])-1
                        self.assertGreaterEqual(fid.min(),0)
                        close(x[b[fid]],v["polygons"])
                    else:
                        self.assertLessEqual(np.linalg.norm(np.vstack(v["polygons"])-xyz(q),axis=1).max(),
                                             a["radius"]+1e-8)
                        close(area,np.pi*2.5**2,1e-5)
                    # У каждой части площадки вершины лежат в плоскости указанной грани.
                    faces=x[b[np.array(v["faces"])-1]]
                    for face,poly in zip(faces,v["polygons"],strict=True):
                        uv=np.linalg.lstsq((face[1:]-face[0]).T,(np.array(poly)-face[0]).T,rcond=None)[0]
                        close((uv.T@(face[1:]-face[0]))+face[0],poly)
                        self.assertGreaterEqual(uv.min(),-1e-7)
                        self.assertLessEqual(uv.sum(0).max(),1+1e-7)
            for s,i in (("R",0),("L",3)):
                close(obj["AE5_"+s][2]["raw"],obj["A"][i]["raw"])
            self.assertEqual([q["pole"] for q in obj["A_rev"]],list(POLES))
            close([q["model"] for q in obj["A_rev"]],[obj["A"][i]["model"] for i in [1,0,3,2]])


if __name__=="__main__":
    unittest.main()
