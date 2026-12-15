"""Tests for geometry and the saved interface. No MATLAB, acquisition, or electric solver."""
import csv
import tempfile
import unittest
from inputs import (ex, np, codes, caution, SAVED, OUT, HERE, MESH, read, encode, digest,
                    write, sha, loadmat, ZC, AREA, verify_mesh_header)
from geometry import (nearest, cKDTree, arm_patch, arm_ids, pullback, indices, areas,
                      check_mat, check_sets, close)
from sheets_ii import views, load_level
from PIL import Image

class Synthetic(unittest.TestCase):
    def setUp(self):
        self.x0 = np.array([[0,0,0],[2,0,0],[0,2,0]],float)
        self.x = np.vstack([self.x0, [[1,0,0],[0,1,0],[1,1,0]]])
        self.b0 = np.array([[0,1,2]])
        self.b = np.array([[0,3,4],[3,1,5],[5,2,4],[3,5,4]])
        self.fid = np.zeros(4,dtype=int)

    def test_triangle_projection(self):
        tree = cKDTree(self.x0[self.b0].mean(axis=1))
        for point,target in [([.2,.3,1],[.2,.3,0]),([2,2,0],[1,1,0]),([-1,-1,0],[0,0,0])]:
            close(nearest(self.x0,self.b0,tree,3,np.array(point),2.),target)

    def test_arm_patch(self):
        ids = arm_ids(self.b0,self.b0)
        f,n,a,c,_,_ = arm_patch(self.x,self.b,self.fid,self.x0,self.b0,ids,1)
        close(a,2.)
        close(c,[2/3,2/3,0])
        np.testing.assert_array_equal(f,self.b+1)
        np.testing.assert_array_equal(n,range(6))

    def test_reversed_face(self):
        with self.assertRaises(ValueError):
            arm_ids(self.b0,self.b0[:,::-1])

    def test_vertex_only_connection(self):
        x = np.vstack((self.x0,[[-1.,0.,0.],[0.,-1.,0.]]))
        f = np.array([[0,1,2],[0,3,4]])
        with self.assertRaisesRegex(ValueError,"arm topology"):
            arm_patch(x,f,np.arange(2),x,f,np.arange(2),0)

    def test_lost_and_duplicate_face(self):
        for ix in ([0,1,2],[0,1,2,2]):
            with self.assertRaises((ValueError, AssertionError)):
                arm_patch(self.x,self.b[ix],self.fid[ix],self.x0,self.b0,np.array([0]),1)

    def test_ancestry(self):
        p = pullback(self.x,self.b,self.fid,self.x0,self.b0,np.arange(6),np.arange(3))
        close(p[:3],np.eye(3))
        close(p[3:],[[.5,.5,0],[.5,0,.5],[0,.5,.5]])
        # Consistency for one full triangular patch, independently of paired.disk.
        g = np.zeros((6,6))
        local = (np.ones((3,3))+np.eye(3))/12
        for f in self.b:
            g[np.ix_(f,f)] += local*.5
        close(p.T@g@p,2*local)

    def test_foreign_parent(self):
        bad = self.x0.copy()
        bad[:,2] = .01
        with self.assertRaises(AssertionError):
            pullback(self.x,self.b,self.fid,bad,self.b0,np.arange(6),np.arange(3))

    def test_units_mass_and_centre(self):
        g = (np.eye(3)+np.ones((3,3)))/12*AREA*1.e-6/ZC
        check_mat(g,np.arange(3),self.x0,self.x0.mean(axis=0))
        for bad in (g*1.e6,g+np.tril(g,-1),g+np.diag([-1.,1.,0.]),g*np.nan):
            with self.assertRaises((ValueError,AssertionError)):
                check_mat(bad,np.arange(3),self.x0,self.x0.mean(axis=0))
        with self.assertRaises(AssertionError):
            check_mat(g,np.arange(3),self.x0,[0,0,0])

    def test_bad_indices(self):
        for a in ([0,1],[1,2.1],[-1],[4],[]):
            with self.assertRaises(ValueError):
                indices(np.array(a),3)

    def test_coexisting_sets(self):
        for s in SAVED:
            groups = {f"{c}_{k}":{4*i+k} for i,c in enumerate(codes(s)) for k in range(1,5)}
            groups["R200_3"] = groups["R100_4"]
            self.assertEqual(len(check_sets(s,groups)),11 if s=="U1" else 20)
            groups["T4_1"] = groups["A_1"]
            with self.assertRaisesRegex(ValueError,"common nodes"):
                check_sets(s,groups)

    def test_missing_or_excluded_lead(self):
        groups = {f"{c}_{k}":{4*i+k} for i,c in enumerate(ex.CODES) for k in range(1,5)}
        with self.assertRaisesRegex(ValueError,"lead set"):
            check_sets("U1",groups)
        del groups["T3_2"]
        with self.assertRaisesRegex(ValueError,"lead set"):
            check_sets("U2",groups)

    def test_immutable_delivery(self):
        OUT.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            path = OUT / tmp / "test.bin"
            write(path,b"1")
            with self.assertRaises(ValueError):
                write(path,b"2")
            self.assertEqual(path.read_bytes(),b"1")

    def test_polarity_and_flags(self):
        self.assertEqual(ex.ROLES,["I+","V+","V−","I−"])
        self.assertEqual([c for s in SAVED for c in codes(s) if caution(s,c)],["R100","R200"])
        self.assertEqual([s for s in SAVED if "T3" in codes(s)],["U2"])


@unittest.skipUnless((OUT/"U1_L1/ready.json").is_file(), "local release required")
class Actual(unittest.TestCase):
    def test_original_mesh_release(self):
        # The producer and the subsequent identity checker are distinct program revisions.
        proof = read(MESH/"source_verification.json")
        verifier = "6d282a22071c9b907e0930d6ed3fd761aa084bca9a63d6b7c3a239196b978ec1"
        verified = read(MESH/f"verified_{verifier}.json")
        self.assertEqual(verified["producer"],proof["code"])
        queue = MESH/"queue_mesh"/verified["queue"]
        self.assertEqual(sha(queue/"plan.json"),verified["queue"])
        for s in SAVED:
            for level in (1,2):
                tag = f"{s}_L{level}"
                raw = read(queue/tag/"accepted.json")
                header = read(MESH/tag/"ready.json")
                self.assertEqual(raw["version"], verified["queue"])
                self.assertEqual(raw["id"],tag)
                self.assertEqual(raw["payload"],header)
                self.assertEqual(raw["sha256"],digest(encode(header)))
                self.assertEqual(header["code_sha"],verified["producer"])
                self.assertEqual(verified["products"][tag],
                                 dict(mesh=sha(MESH/tag/"mesh.mat"),ready=sha(MESH/tag/"ready.json")))
                self.assertTrue(min(header["selected"].values())>0)

    def test_reject_swapped_inputs(self):
        meta = read(MESH/"U1_L1/ready.json")
        ref = read(ex.WORK/"U1_L0/pads.json")
        verify_mesh_header(meta,"U1",1,ref)
        for key,value in (("subject","U2"),("level",2),("parent_sha","x"),("placement","x"),
                          ("contacts_sha","x"),("leads",list(ex.CODES)),("flags",{"R100":"x"})):
            with self.assertRaises(ValueError):
                verify_mesh_header(dict(meta,**{key:value}),"U1",1,ref)

    def test_exact_baseline(self):
        for s in SAVED:
            d = OUT/f"{s}_L0"
            self.assertEqual(sha(d/"support.mat"),SAVED[s])
            old = loadmat(ex.WORK/f"{s}_L0/pads.mat")
            now = loadmat(d/"pads.mat")
            for key in ["zc","face1","face2","face3","face4"]:
                np.testing.assert_array_equal(old[key],now[key])

    def test_refined_mat_contents(self):
        for s in SAVED:
            original, rows, _ = load_level(s,0)
            for level in (1,2):
                tag = f"{s}_L{level}"
                local,lookup,_ = load_level(s,level)
                d = OUT/tag
                self.assertEqual(set(local),set(original))
                m = loadmat(MESH/tag/"mesh.mat",variable_names=["nodes_mm","boundary","face_id"])
                pd,extra = [loadmat(d/name) for name in ("pads.mat","support.mat")]
                x = m["nodes_mm"]
                self.assertEqual(pd["zc"].item(),.01)
                groups = {}
                for c in codes(s):
                    for k,role in enumerate(ex.ROLES,1):
                        key = f"{c}_{k}"
                        q = lookup[c,role]
                        self.assertEqual(q["flag"],caution(s,c))
                        self.assertGreater(q["nodes"],rows[c,role]["nodes"])
                        np.testing.assert_array_equal(local[key]["raw"],original[key]["raw"])
                        close(local[key]["projected"],original[key]["model"])
                        if c=="A":
                            tri = pd[f"face{k}"]-1
                            nodes = np.unique(tri)
                            ar = areas(x[tri])
                            self.assertEqual(len(tri),rows[c,role]["polygons"]*4**level)
                            centre = np.average(x[tri].mean(axis=1),weights=ar,axis=0)
                            area = ar.sum()
                        else:
                            nodes = extra["nodes"+key].ravel()-1
                            g = extra["mass"+key]
                            area = g.sum()*1.e4
                            centre = x[nodes].T@g.sum(axis=1)/g.sum()
                            self.assertLess(abs(area-AREA),1e-4)
                        close(centre,original[key]["centre"])
                        close(area, rows[c,role]["area_mm2"])
                        groups[key] = set(nodes)
                self.assertEqual(check_sets(s,groups),read(d/"geometry.json")["sets"])
                for a,b in (("R100_4","R200_3"),("R100_1","R200_2")):
                    np.testing.assert_array_equal(extra["nodes"+a],extra["nodes"+b])
                    close(extra["mass"+a],extra["mass"+b],1e-13)
                self.assertEqual([k for k,q in lookup.items() if abs(q["gap_mm"] or 0.)>1e-5],
                                 [("R100","I−"),("R200","V−")] if s=="U2" else [])

    def test_sheets_and_ct_pixels(self):
        for s in SAVED:
            for tag in (f"{s}_L1",f"{s}_L1_L2"):
                meta = read(OUT/(tag+".json"))
                path = OUT/(tag+".png")
                self.assertEqual(sha(path),meta["png"])
                self.assertEqual(meta["scale_px_per_mm"],2)
                for k,v in meta["source"].items():
                    self.assertEqual(sha(OUT/f"{s}_{k}/ready.json"),v)
                with Image.open(path) as img:
                    self.assertEqual(img.size,(3800,3470))
                    for key,tile in views(s).items():
                        x,y = meta["boxes"][key]
                        self.assertEqual(img.crop((x,y,x+tile.width,y+tile.height)).tobytes(),
                                         tile.tobytes())

    def test_summary(self):
        with (HERE/"contacts.csv").open("r",encoding="utf-8-sig") as file:
            table = list(csv.DictReader(file))
        self.assertEqual(len(table),108)
        self.assertEqual(sum(r["flag"]=="posterior_contour" for r in table),24)
        for s in SAVED:
            for level in (0,1,2):
                rows = read(OUT/f"{s}_L{level}/geometry.json")["rows"]
                actual = [r for r in table if r["subject"]==s and int(r["level"])==level]
                self.assertEqual(len(rows),len(actual))
                for a,b in zip(rows,actual):
                    self.assertEqual({k:f"{v:.12g}" if isinstance(v,float) else str(v) if v is not None
                                      else "" for k,v in a.items()}, b)

    def test_initial_arm_distances(self):
        with (HERE/"arms.csv").open("r",encoding="utf-8-sig") as file:
            table = list(csv.DictReader(file))
        self.assertEqual(len(table),24)
        for s in SAVED:
            items = read(ex.DATA/f"{s}_arm_transfer.json")["items"]
            for level in (0,1,2):
                group = [r for r in table if r["subject"]==s and int(r["level"])==level]
                self.assertEqual([r["role"] for r in group], ex.ROLES)
                self.assertEqual([r["side"] for r in group],["R","R","L","L"])
                for r,old in zip(group,items):
                    close(float(r["input_to_raw_mm"]),old["initial_to_raw_mm"])
                    close(float(r["input_to_centroid_mm"]),old["initial_to_centroid_mm"])
                    self.assertLess(abs(float(r["input_to_centroid_change_mm"])),1.e-8)


if __name__=="__main__":
    unittest.main(verbosity=2)
