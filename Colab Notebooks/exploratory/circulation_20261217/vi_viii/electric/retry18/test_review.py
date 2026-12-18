import unittest
from review import gap,np


class TestGap(unittest.TestCase):
    def test_limit(self):
        x=np.zeros((1,3,5))
        x[:,2,:]=2
        self.assertEqual(gap(x)["free"],2)
        self.assertFalse(gap(x)["lost"])
        x[0,2,2]+=1
        self.assertTrue(gap(x)["lost"])

    def test_coupled_channels(self):
        x=np.zeros((2,3,5))
        x[:,2,:]=3
        x[0,2,0]=x[1,2,-1]=0
        self.assertTrue(gap(x)["gain"])
        self.assertEqual(gap(x)["single"],0)
        self.assertEqual(gap(x)["free"],3)

    def test_exhaustive(self):
        rng=np.random.default_rng(20261218)
        for channels in [1,2,3]:
            for _ in range(25):
                x=rng.normal(size=(channels,3,5))
                d=gap(x)
                exact=min(max(abs(p[0,i]-p[2,j]) for p in x) for i in range(5) for j in range(5))
                self.assertEqual(exact,d["free"])
                self.assertEqual(gap(x[::-1])["free"],exact)

    def test_invalid(self):
        for x in [np.zeros((1,3,4)),np.full((2,3,5),np.nan)]:
            with self.assertRaises(AssertionError):
                gap(x)


if __name__=="__main__":
    unittest.main()
