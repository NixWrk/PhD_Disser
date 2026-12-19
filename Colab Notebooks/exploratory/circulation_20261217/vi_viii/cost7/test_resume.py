"""Проверка сохранения результатов после обрыва в изолированном каталоге."""
import sys
from pathlib import Path
import tempfile,unittest,copy,json
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parent))
from fast_field import r,previous,receipt,write_once,digest,verify

from test_ports import local,data

class Resume(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home=Path(temp.name).resolve()
        for k,v in (("PRIVATE",home/"private"),("HERE",home)):
            m=patch.object(r,k,v)
            m.start()
            self.addCleanup(m.stop)
        self.root=home/"private"/"group"
        self.req=dict(batch_id="a",id="id",driver_sha="driver",ports=[[1,0]],
                      steps=[dict(key="0",volume_ml=10)])
        self.path=self.root/"try"/"0"/"response.json"
        write_once(self.path.with_name("request.json"),self.req)
        self.ans=dict(input_sha=digest(self.req),kernel_sha="fast",group_sha="driver",id="id",
                      rows=[dict(key="0",volume_ml=10,T=[[1,.5],[.5,2]],
                                 qc=dict(iterations=2,identity=0,reciprocity_ohm=0,system_relative_residual=0))])

    def commit(self):
        write_once(self.path,self.ans)
        receipt(self.path,self.req,"fast","plan","g")

    def load(self,**kw):
        return previous(self.root,{"a":self.req,"b":{}},kw.get("code","fast"),kw.get("plan","plan"),"g")

    def test_two_leads(self):
        import numpy as np
        for seed in range(10):
            for scale in (.95,-.95):
                h,d,rhs,op=data(seed,4,scale)
                t,res,u=local(h,d,rhs)
                self.assertLess(abs(t-rhs.T@np.linalg.solve(op,rhs)).max(),1.e-11)
                self.assertLess(abs(res-(op@u-rhs)).max(),1.e-11)

    def test_partial(self):
        self.commit()
        self.assertEqual(self.load(),{"a":self.path})
        self.assertEqual(self.load(code="different"),{})
        self.assertEqual(self.load(plan="other"),{})

    def test_incomplete(self):
        write_once(self.path.with_name("response.json.pending"),self.ans)
        self.assertEqual(self.load(),{})
        with self.assertRaises(ValueError):self.commit()

    def test_stale(self):
        self.commit()
        self.req["id"]="else"
        with self.assertRaises(ValueError):self.load()

    def test_damage(self):
        self.commit()
        self.ans["rows"][0]["T"][0][0]=4.
        self.path.write_bytes(r.encode(self.ans))
        with self.assertRaises(ValueError):self.load()

    def test_bad_values(self):
        for name,val in (("iterations",101),("reciprocity_ohm",1e-7),
                         ("system_relative_residual",float("nan")),("identity",1e-6)):
            obj=copy.deepcopy(self.ans)
            obj["rows"][0]["qc"][name]=val
            with self.assertRaises(ValueError):verify(self.req,obj,digest(self.req),"fast")
if __name__=="__main__":unittest.main()
