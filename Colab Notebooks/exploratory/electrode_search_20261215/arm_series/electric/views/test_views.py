"""Tests of triangle intersections, projection geometry and the two local CT sheets."""
import copy
from itertools import combinations
import unittest
from unittest.mock import patch
from PIL import Image
from inputs_iii import (SUBJECTS, FIXED, HERE, OUT, GEOMETRY, np, ad, read, sha, load_archive,
                        series, room, encode)
from check_views import independent_distance
from refined import check_partition, original_plan
import surface as sf
import sheets_iii as main
import details
import spacing
import polygon_control_iii as review
import release


class TriangleTests(unittest.TestCase):
    def setUp(self):
        self.tri = np.array([[0,0,0],[4,0,0],[0,4,0]],float)
        self.x = np.array([[0.,0.,0.],[1,0,0],[0,1,0],[0,0,1]])
        self.faces = np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])

    def test_interior_crossing(self):
        knife = np.array([[1,-1,-1],[1,4,1],[1,4,-1]],float)
        self.assertGreater(min(sf.norm(self.tri-p).min() for p in knife),1)
        with self.assertRaises(ValueError):
            sf.separated(self.tri[None],knife[None],.1)

    def test_coplanar_and_uncertain(self):
        inner = self.tri/4+np.array([.5,.5,0])
        for z in (0.,sf.EPS/2):
            with self.assertRaises(ValueError):
                sf.separated(self.tri[None],inner[None]+[0.,0.,z],.08)
        sf.separated(self.tri[None],inner[None]+[0.,0.,2*sf.EPS],.08)
        sf.separated(self.tri[None],inner[None]+[4.,4.,0.],.08)

    def test_shared_edge(self):
        b = self.tri.copy()
        match = np.diag([True,True,False])[None]
        b[2] = [1,1,0]
        with self.assertRaises(ValueError):
            sf.incident(self.tri[None],b[None],match)
        for end in ([0,-1,0],[0,0,1]):
            b[2] = end
            self.assertEqual(sf.incident(self.tri[None],b[None],match)[0],2)

    def test_shared_vertex(self):
        match = np.diag([True,False,False])[None]
        for other in (self.tri*.1,np.array([[0,0,0],[2,1,1],[1,1,-1]],float)):
            with self.assertRaises(ValueError):
                sf.incident(self.tri[None],other[None],match)
        self.assertEqual(sf.incident(self.tri[None],-self.tri[None],match)[0],1)

    def test_closed_tetrahedron(self):
        self.assertEqual(sf.topology(self.x,self.faces),dict(faces=4,vertices=4,edges=6,chi=2))
        self.assertEqual(sf.surface_test(self.x,self.faces)["common_edge"],6)
        for faces in (self.faces[:-1],self.faces[[0,1,2,0]],
                      np.vstack((self.faces[:3],self.faces[3,::-1]))):
            with self.assertRaises(ValueError):
                sf.topology(self.x,faces)

    def test_two_fans(self):
        x = np.vstack([self.x,-self.x[1:]])
        faces = np.vstack([self.faces,np.where(self.faces>0,self.faces+3,0)])
        with self.assertRaisesRegex(ValueError,"fans"):
            sf.topology(x,faces)

    def test_zero_area(self):
        x = self.x.copy()
        x[2] = [0.25,0,0]
        with self.assertRaisesRegex(ValueError,"degenerate"):
            sf.surface_test(x,self.faces)

    def test_broad_phase(self):
        rng = np.random.default_rng(815)
        lo = rng.random((65,3))
        hi = lo+rng.uniform(.01,.3,lo.shape)
        for active in (np.arange(65)%3==0,np.arange(65)==64,np.ones(65,bool)):
            target = {(i,j) for i,j in combinations(range(len(lo)),2)
                      if (active[i] or active[j]) and
                      np.all(np.maximum(lo[i]-hi[j],lo[j]-hi[i])<=.08+sf.EPS)}
            got = [tuple(sorted((a,b))) for i,j in sf.box_pairs(lo,hi,active,.08)
                   for a,b in zip(i,j)]
            self.assertEqual(target,set(got))
            self.assertEqual(len(target),len(got))

    def test_edge_edge_gap(self):
        a = np.array([[-2.,0,0],[2.,0,0],[0,2,0]])
        b = np.array([[0.,-1,.003],[0,1,.003],[0,0,1.]])
        self.assertAlmostEqual(sf.feature_distance(a[None],b[None])[0],.003,places=12)
        self.assertAlmostEqual(sf.patch_gap(a[None],b[None]),.003,places=12)
        b[2,2] = -.01
        with self.assertRaises(ValueError):
            sf.patch_gap(a[None],b[None])

    def test_random_distances(self):
        rng = np.random.default_rng(125)
        x = rng.random((30,3,3))
        y = rng.random((30,3,3))+[0.,0.,1.001]
        distance = sf.feature_distance(x,y)
        independent = [independent_distance(a,b) for a,b in zip(x,y)]
        np.testing.assert_allclose(distance,independent,atol=1e-10,rtol=0)
        self.assertTrue(np.all(sf.separated(x,y,.1)<=distance+1e-10))


class PartitionTests(unittest.TestCase):
    def test_dyadic_partition(self):
        triangles = np.array([[[0,0],[1,0],[0,1]],[[1,0],[2,0],[1,1]],
                              [[1,0],[1,1],[0,1]],[[0,1],[1,1],[0,2]]])
        self.assertEqual(check_partition(triangles,np.zeros(4,int),2),1)
        for bad in (triangles[:3],triangles[:,::-1],triangles[[0,0,2,3]],triangles*2):
            with self.assertRaises(ValueError):
                check_partition(bad,np.zeros(len(bad),int),2)

    def test_face_id(self):
        parent = {"A_1":np.array([6])}
        ids = np.array([6,6,6,0,6])
        spacing.compare_ids(parent,ids,{"A_1":np.array([4,1,2,0])},1)
        with self.assertRaises(ValueError):
            spacing.compare_ids(parent,ids,{"A_1":np.array([3,1,2,0])},1)

    def test_wrong_boundary_patch(self):
        boundary = np.array([[0,1,2],[0,1,3]])
        for t in (np.array([[0,2,3]]),np.array([[0,1,2],[1,0,2]])):
            with self.assertRaises(ValueError):
                spacing.face_membership(boundary,{"A_1":(None,np.unique(t),t,None)})

    def test_sagittal_sampling(self):
        tet = np.array([[[-1.,0,0],[1.,0,0],[0,2,0],[0,0,2]]])
        j,i = np.indices((7,7))
        y,z = i-3,3-j
        expected = (y>=0)&(z>=0)&(y+z<=2)
        actual = details.pixel_ids(tet,7,1)>=0
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(details.pixel_ids(tet[:,::-1],7,1)>=0,expected)


class LocalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        room()
        cls.archive = load_archive()
        cls.audit = main.audit_inputs()
        cls.plan = original_plan()
        cls.keys = {f"{s}_L{l}_{shape}" for s in SUBJECTS for l in (1,2) for shape in FIXED}

    def test_payloads(self):
        hashes,nodes = release.payloads(self.audit,self.plan)
        self.assertEqual(set(hashes),self.keys)
        self.assertEqual(set(nodes),self.keys)
        for key in self.keys:
            tag,shape = key.rsplit("_",1)
            marker = read(GEOMETRY/tag/(shape+".json"))
            self.assertEqual(hashes[key],marker["sha"])
            self.assertEqual(nodes[key],marker["nodes_sha"])
            self.assertEqual(len(hashes[key]),64)

    def test_stale_geometry(self):
        for field in ("npz","nodes","mesh","marker","reference"):
            audit = copy.deepcopy(self.audit)
            audit["proof"]["U1_L1_reference"][field] = "0"*64
            with self.assertRaises(ValueError):
                release.payloads(audit,self.plan)

    def test_bad_marker(self):
        actual = release.pinned
        def wrong(path,h):
            data = actual(path,h)
            if path.name=="reference.json":
                data["subject"] = "U2"
            return data
        with patch.object(release,"pinned",wrong), self.assertRaises(ValueError):
            release.payloads(self.audit,self.plan)

    def test_surfaces(self):
        rows = ad.table(HERE/"surfaces.csv")
        keys = self.keys|{f"{s}_L0_{shape}" for s in SUBJECTS for shape in FIXED}
        self.assertEqual(set(self.audit["proof"]),keys)
        self.assertEqual(len(rows),len(keys))
        for r in rows:
            key = r["subject"]+"_L"+r["level"]+"_"+r["shape"]
            proof = self.audit["proof"][key]
            keys.remove(key)
            self.assertGreater(float(r["min_nonincident_mm"]),sf.EPS)
            self.assertAlmostEqual(float(r["min_nonincident_mm"]),float(r["independent_gap_mm"]),places=9)
            self.assertEqual(int(r["pairs"]),sum(int(r[k]) for k in ("disjoint_ids","common_vertex","common_edge")))
            self.assertEqual(int(r["intersections"]),0)
            self.assertGreaterEqual(int(r["checked_faces"]),int(r["moved_faces"]))
            if r["level"]!="0":
                self.assertLess(float(r["p1_face_error_mm"]),1e-9)
                self.assertLess(float(r["child_area_error_mm2"]),1e-9)
                folder,stem = "tests",key
            else:
                folder,stem = "L0",key.replace("_L0","")
                if r["shape"]=="reference":
                    self.assertEqual(r["checked_faces"],r["faces"])
            if r["shape"]!="reference":
                self.assertGreater(float(r["min_arm_L0_mm"]),0)
                self.assertGreater(float(r["nonarm_lower_mm"]),0)
            self.assertTrue(any(sha(p)==proof["scan"] for p in (OUT/folder).glob(stem+"_*.json")))
        self.assertFalse(keys)

    def test_electrodes_and_polarity(self):
        rows = ad.table(HERE/"contacts.csv")
        desired = {(s,str(level),shape,code,role) for s in SUBJECTS for level in range(3)
                   for shape in FIXED for code in ("A","T3","T4","R100","R200")
                   if not (s=="U1" and code=="T3") for role in ("I+","V+","V−","I−")}
        self.assertEqual(len(rows),len(desired))
        for r in rows:
            desired.remove(tuple(r[k] for k in ("subject","level","shape","lead","role")))
            self.assertEqual(int(r["moved"]),0)
            self.assertGreater(int(r["nodes"]),0)
            for k in ("area_error_mm2","centre_error_mm","projection_error_mm"):
                self.assertLess(float(r[k]),1e-9)
            rear = r["lead"].startswith("R")
            self.assertEqual(r["flag"],"posterior_contour" if rear else "")
            self.assertEqual(int(r["disputed_U2"]),int(rear and r["subject"]=="U2"))
            if rear or r["lead"]=="A":
                behind = r["subject"]=="U2" and (r["lead"],r["role"]) in (("R100","I−"),("R200","V−"))
                self.assertAlmostEqual(float(r["gap_mm"]),.45580695 if behind else 0.,places=7)
        self.assertFalse(desired)

    def test_all_centres_and_node_sets(self):
        data,summary = spacing.inspect(self.archive)
        report = read(OUT/"spacing.json")
        self.assertEqual(report["subjects"],summary)
        self.assertEqual(data,(HERE/"distances.csv").read_bytes())
        self.assertEqual(summary["U1"]["pairs"],104)
        self.assertEqual(summary["U2"]["pairs"],174)
        for v in summary.values():
            self.assertLess(v["max_error_mm"],1e-9)
            self.assertGreater(v["min_distance_mm"],0)

    def test_independent_polygons(self):
        controls = review.verify(self.archive,self.audit)
        self.assertEqual(sum(v["polygon_checks"] for v in controls.values()),108)
        self.assertEqual(sum(v["local_minima_L0"] for v in controls.values()),12)
        self.assertLess(max(v["centre_mm"] for v in controls.values()),1e-9)
        area,centre = review.polygon([[[0,0,1],[2,0,1],[2,2,1],[0,2,1]]])
        self.assertEqual(area,4.)
        np.testing.assert_array_equal(centre,[1.,1.,1.])

    def test_material_balance(self):
        keys = self.keys.copy()
        for r in ad.table(HERE/"materials.csv"):
            keys.remove(r["subject"]+"_L"+r["level"]+"_"+r["shape"])
            self.assertLess(float(r["tissue_error_ml"]),1e-9)
            self.assertAlmostEqual(.1*float(r["distal_ml"]),float(r["fat_ml"]),places=7)
            for k in ("bone","fat"):
                self.assertGreater(float(r[k+"_ml"]),0)
                self.assertAlmostEqual(float(r[k+"_ml"]),float(r[k+"_inherit_ml"]),places=7)
        self.assertFalse(keys)

    def test_ct_patches(self):
        for s in SUBJECTS:
            room(1)
            frames = main.source(s,self.archive)
            data = read(OUT/(s+".json"))
            self.assertEqual(sha(OUT/(s+".png")),data["sheets"])
            self.assertEqual(data["scale_px_mm"],2)
            records = data["panels"]
            self.assertEqual([(r["shape"],r["view"]) for r in records],
                             [(shape,v) for shape in FIXED for v in ("front","above")])
            self.assertTrue(all(r["ct_changed"]==r["markers_changed"]==0 for r in records))
            with Image.open(OUT/(s+".png")) as sheet:
                self.assertTrue(main.check_pixels(sheet,frames,records))
                # Perturb one marker or CT pixel in memory only.
                u,v = frames[0]["xy"][0]
                x,y = records[0]["xy"]
                for i,j in ((u,v),(frames[0]["x0"]+30,430)):
                    xy = (int(x+i),int(y+j))
                    old = sheet.getpixel(xy)
                    sheet.putpixel(xy,(255-old[0],old[1],old[2]))
                    with self.assertRaises(ValueError):
                        main.check_pixels(sheet,frames,records)
                    sheet.putpixel(xy,old)

    def test_section_crops(self):
        for s in SUBJECTS:
            q = read(OUT/(s+"_joint.json"))
            self.assertEqual(q["ct"],sha(ad.ROOT/s/"sections.png"))
            self.assertEqual(q["approved"],sha(main.PADS/(s+"_L1_L2.png")))
            with Image.open(OUT/(s+"_joint.png")) as sheet:
                self.assertEqual(sheet.size,(details.W,details.H))
                details.paste_or_check(sheet,s,True)
            data = read(OUT/(s+"_tissues.json"))
            with Image.open(OUT/(s+"_tissues.png")) as sheet:
                details.check_sections(sheet,data)
                for r in data["sections"]:
                    self.assertLess(r["outside_mm"],r["offset"])
                    self.assertEqual(len(set(r["pixels"])),5)

    def test_delivery(self):
        report = release.collect()
        self.assertEqual(set(report["sheets"]),set(SUBJECTS))
        self.assertEqual(set(report["geometry"]),self.keys)
        self.assertEqual(len(report["approved"]),7)
        self.assertEqual(len(report["details"]),4)
        self.assertEqual(report["electric_solutions"],0)
        self.assertEqual(sum(r["pairs"] for r in report["evidence"].values()),17793732)
        self.assertNotIn(b":\\\\",encode(report))
        self.assertFalse(any("shift" in key for key in report["geometry"]))


if __name__=="__main__":
    unittest.main(verbosity=2)
