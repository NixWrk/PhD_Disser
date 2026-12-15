"""Check the arm basis against direct tetrahedral assembly on explicit small meshes."""
import types
import unittest
import basis as b
from basis import np
import levels
import assemble as a
import diagonal
from recipes import weights


def direct(x, elems, w):
    # Exact P1 Gram matrix from the inverse nodal interpolation matrix.
    result = np.zeros((len(x), len(x)))
    for nodes, value in zip(elems, w, strict=True):
        t = x[nodes]*.001
        gram = np.linalg.inv(np.column_stack((np.ones(4),t)))[1:]
        vol = np.linalg.det(t[1:]-t[:1])/6
        if not vol > 0:
            raise ValueError("orientation")
        result[np.ix_(nodes,nodes)] += (gram.T @ gram) * (value*vol)
    return result


class TestFine(unittest.TestCase):
    def setUp(self):
        # Five disjoint tetrahedra, including a shoulder and unpartitioned soft tissue.
        t = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], float)
        self.x0 = np.concatenate([t + [i*3,0,0] for i in range(5)])
        self.e = np.arange(20).reshape(5,4)
        self.x = self.x0.copy()
        self.x[3,2] += .2
        self.x[13,0] -= .1
        self.x[17,0] += .3
        self.z = np.array([1,2,3,4,0], dtype=np.uint8)
        self.ids = np.arange(5)
        self.base = types.SimpleNamespace(x=self.x0, z=self.z, local=self.e, dst=self.ids < 3)
        self.core = np.array([0., .35, 0., 0., 0.])
        self.fat = np.array([.1, 0., .2, 0., 0.])
        self.v = b.volumes(self.x, self.e)
        self.old = a.soft_basis(self.x0, self.e, self.z)
        self.form = a.Form(self.base, dict(x=self.x), self.v, self.old)

    def test_all_components(self):
        for style in b.MATERIALS:
            with self.subTest(style=style):
                initial = weights(self.z, np.zeros(5), np.zeros(5))
                bone = self.core if style in ("core", "both") else np.zeros(5)
                fat = self.fat if style in ("layer10", "both") else np.zeros(5)
                if style == "mixed10":
                    fat[self.base.dst] = .1
                final = weights(self.z, bone, fat)
                d = self.form.matrices(style, self.core, self.fat)
                self.assertEqual(len(d), 11)
                for k, op in enumerate(d):
                    expected = direct(self.x, self.e, final[:,k]) - direct(self.x0, self.e, initial[:,k])
                    np.testing.assert_allclose(op.toarray(), expected, rtol=0, atol=1e-15)
                target = self.form.expected(np.zeros(11), style, self.core, self.fat)
                np.testing.assert_allclose(target, self.v @ final, rtol=1e-12, atol=1e-15)
                b.validate(self.old + [b.zero(len(self.x))]*6, d, self.x, target)

    def test_double_subtraction(self):
        d = self.form.matrices("both", self.core, self.fat)
        d[0] = d[0]-self.old[0]
        target = self.form.expected(np.zeros(11),"both", self.core, self.fat)
        with self.assertRaises(ValueError):
            b.validate(self.old + [b.zero(len(self.x))]*6, d, self.x, target)

    def test_face_area_audit(self):
        before = diagonal.nodal_energy(self.x0, self.e)
        after = diagonal.nodal_energy(self.x, self.e)
        for material in b.MATERIALS:
            d = self.form.matrices(material, self.core, self.fat)
            err = diagonal.compare(self.x, self.e, self.z, before, after, material,
                                   self.core, self.fat, d)
            self.assertLess(err, 1e-14)
        misplaced = self.fat[[2,1,0,3,4]]
        with self.assertRaises(ValueError):
            diagonal.compare(self.x, self.e, self.z, before, after, "both",
                             self.core, misplaced, d)

    def test_complete_reassembly(self):
        before = diagonal.gram_blocks(self.x0, self.e)
        after = diagonal.gram_blocks(self.x, self.e)
        for material in ("both", "mixed10"):
            d = self.form.matrices(material, self.core, self.fat)
            err = diagonal.full_error(self.x, self.e, self.z, before, after, material,
                                      self.core, self.fat, d)
            self.assertLess(err, 1e-14)
        d[0] = d[0].copy()
        d[0][0, 1] += .01
        with self.assertRaises(ValueError):
            diagonal.full_error(self.x, self.e, self.z, before, after, material,
                                self.core, self.fat, d)

    def test_core_and_layer_disjoint(self):
        with self.assertRaises(ValueError):
            b.data.check_masks(np.array([.1,0]),np.array([.1,.1]),np.array([1.,1.]))
        with self.assertRaises(ValueError):
            b.data.check_masks(np.array([.1,0]),np.array([0.,.1]),np.array([1.,1.]))

    def test_no_mixture_in_join(self):
        d = self.form.matrices("mixed10", self.core, self.fat)
        self.assertFalse(d[10][12:].nnz)
        self.assertTrue(d[3].nnz and d[4].nnz)

    def test_no_undeclared_cells(self):
        levels.verify_union(self.e, self.x, self.x0, self.ids, self.z, self.ids)
        with self.assertRaises(ValueError):
            levels.verify_union(self.e, self.x, self.x0, self.ids[:-1], self.z[:-1], self.ids[:-1])
        for bad in (np.array([0,1,1,3,4]), self.ids[::-1], self.ids+1):
            with self.assertRaises(ValueError):
                levels.verify_union(self.e,self.x,self.x0,bad,self.z,self.ids)

    def test_variant_cache(self):
        d1 = self.form.matrices("both", self.core, self.fat)
        d2 = self.form.matrices("both", self.core, self.fat[[2,1,0,3,4]])
        self.assertEqual((d1[9]-d2[9]).nnz, 0)
        self.assertGreater((d1[10]-d2[10]).nnz, 0)

    def test_parent(self):
        old = np.array([2,4,6])
        np.testing.assert_array_equal(levels.indexed(old,np.array([2,4,4,6])),[0,1,1,2])
        for new in (np.array([1,2]),np.array([4,8])):
            with self.assertRaises(ValueError):
                levels.indexed(old,new)

    def test_excluded(self):
        with self.assertRaises(ValueError):
            levels.geometry_stamp("U1",1,"shift","")
        with self.assertRaises(ValueError):
            self.form.matrices("other", self.core, self.fat)

    def test_wrong_variant(self):
        geo = dict(sha="geom", nodes_sha="nodes")
        task = dict(subject="U1", level=1, key="U1_L1", shape="reference", geometry=geo)
        inputs = {task["key"]+"_"+v:dict(operator="q",files=dict(mesh="m",parts=v))
                  for v in b.VARIANTS}
        req = a.request(task, "fresh", "soft", inputs)
        wrong = a.request(task, "inherit", "soft", inputs)
        self.assertNotEqual(req["base_sha"], wrong["base_sha"])
        with self.assertRaises(ValueError):
            b.check_marker(dict(req,ok=True),wrong,None)


if __name__ == "__main__":
    unittest.main()
