"""Narrow analytical tests; no FEM, measurements, inverse fit or written output.

Run python -B test_layers.py. The legacy comparison imports ONLY the old
analytical DiskModel class. Independent three-layer references use reflection
coefficients and adaptive Gauss-Kronrod, with an elliptic disk-pair homogeneous
term. They do not use production's tanh recurrence or cached quadrature nodes.
"""
import sys
sys.dont_write_bytecode = True
import importlib.util
from pathlib import Path
import time
import unittest
import numpy as np
from scipy.integrate import quad
from scipy.special import ellipk, j0, j1
from layers import PlanarModel, surface_resistivity


def disk_elliptic(d, a, height=0.):
    # Difference of two uniform disk positions has density equal to disk overlap
    # area/(pi*a*a)^2. Angular integration gives the complete elliptic K.
    def integrand(u):
        s=2*a*u
        denominator=np.sqrt((d+s)**2+height**2)
        overlap=np.arccos(u)-u*np.sqrt(1-u*u)
        return 32/np.pi**2*u*overlap*ellipk(4*d*s/denominator**2)/denominator
    return quad(integrand,0,1,epsabs=2e-11,epsrel=2e-13,limit=150)[0]


def reference_z(size, rhos, h_mm, diameter=5.):
    """Independent reflection-coefficient expression and adaptive integration."""
    rhos=np.asarray(rhos,float);h=np.atleast_1d(h_mm).astype(float)/1000
    keep=np.r_[np.flatnonzero(h>0),len(h)]
    rhos=rhos[keep];h=h[h>0]
    a=diameter/2000;d1=size/4000;d3=3*size/4000
    homogeneous=rhos[0]*(disk_elliptic(d1,a)-disk_elliptic(d3,a))/np.pi
    if len(rhos)==1 or np.all(rhos==rhos[0]):return homogeneous
    def integrand(k):
        if k==0:return 0.
        reflection=(rhos[1]-rhos[0])/(rhos[1]+rhos[0])
        if len(rhos)==3:
            bottom=(rhos[2]-rhos[1])/(rhos[2]+rhos[1])*np.exp(-2*k*h[1])
            reflection=(reflection+bottom)/(1+reflection*bottom)
        reflection*=np.exp(-2*k*h[0])
        correction=2*rhos[0]*reflection/(1-reflection)
        return correction/np.pi*(2*j1(a*k)/(a*k))**2*(j0(d1*k)-j0(d3*k))
    end=22/h[0]
    n=int(np.ceil(end/(2*np.pi/(d3+2*a))))
    low=np.array([1e-6,1e-4,.01,.1,1])/h.sum()
    edges=np.unique(np.r_[np.linspace(0,end,n+1),low[low<end]])
    value=sum(quad(integrand,aa,bb,epsabs=1e-10/len(edges),epsrel=2e-12,limit=80)[0]
              for aa,bb in zip(edges[:-1],edges[1:]))
    return homogeneous+value


class LayersTests(unittest.TestCase):
    def test_homogeneous_disk_and_units(self):
        worst=0.
        for size in (60,100,140,200):
            m=PlanarModel(size)
            g=(disk_elliptic(size/4000,.0025)-disk_elliptic(3*size/4000,.0025))/np.pi
            worst=max(worst,abs(m.homogeneous_factor_m_inv-g))
            self.assertAlmostEqual(m.z([12,12,12],[8,28]),12*g,delta=1e-9)
            self.assertAlmostEqual(m.z([12,4,9],[8,28])*3,
                                   m.z([36,12,27],[8,28]),delta=1e-10)
            self.assertAlmostEqual(m.z([12,4,9],[8,28])/2,
                PlanarModel(size*2,diameter_mm=10).z([12,4,9],[16,56]),delta=1e-10)
        print('homogeneous moment-series vs elliptic max factor error [1/m]',worst)
        self.assertLess(worst,1e-11)

    def test_spectral_passivity_and_limits(self):
        rng=np.random.default_rng(20261124)
        k=np.r_[0.,np.geomspace(1e-7,1e8,200),np.inf]
        for _ in range(60):
            rho=np.exp(rng.uniform(np.log(.05),np.log(250),3))
            h=np.exp(rng.uniform(np.log(.5),np.log(200),2))
            rr=surface_resistivity(k,rho,h)
            self.assertTrue(np.all(rr>=rho.min()*(1-2e-14)))
            self.assertTrue(np.all(rr<=rho.max()*(1+2e-14)))
            self.assertAlmostEqual(rr[0],rho[-1],delta=1e-11)
            self.assertAlmostEqual(rr[-1],rho[0],delta=1e-11)
            self.assertGreater(PlanarModel(100).z(rho,h),0)
        np.testing.assert_allclose(surface_resistivity([0,np.inf],[80,3,9],[0,20]),[9,3])
        np.testing.assert_allclose(surface_resistivity([0,np.inf],[80,3,9],[0,0]),[9,9])
        with self.assertRaises(ValueError):surface_resistivity(-1,[2,3],20)
        with self.assertRaises(ValueError):PlanarModel(60).z([0,3],20)
        with self.assertRaises(ValueError):PlanarModel(60).z([2,3],-1)
        with self.assertRaises(ValueError):PlanarModel(60).z([2+1j,3],20)

    def test_reductions_and_zero_thickness(self):
        worst=0.
        for size in (60,100,140,200):
            m=PlanarModel(size)
            checks=[(m.z([4,4,12],[8,28.5]),m.z([4,12],36.5)),
                    (m.z([30,4,4],[8,28.5]),m.z([30,4],8)),
                    (m.z([30,4,12],[0,36.5]),m.z([4,12],36.5)),
                    (m.z([30,4,12],[36.5,0]),m.z([30,12],36.5)),
                    (m.z([30,4,12],[0,0]),12*m.homogeneous_factor_m_inv)]
            worst=max(worst,max(abs(x-y) for x,y in checks))
            for x,y in checks:self.assertAlmostEqual(x,y,delta=1e-8)
        m=PlanarModel(60,cache_size=2)
        limiting=m.z([4,9],35.)
        errors=[abs(m.z([12,4,9],[h,35])-limiting) for h in (1.,.1,.01)]
        self.assertTrue(errors[2]<errors[1]<errors[0])
        self.assertLess(errors[2],.02*errors[0])
        limiting=9*m.homogeneous_factor_m_inv
        errors2=[abs(m.z([4,9],h)-limiting) for h in (1.,.1,.01)]
        self.assertTrue(errors2[2]<errors2[1]<errors2[0])
        self.assertLess(errors2[2],.02*errors2[0])
        print('exact reductions max error [ohm]',worst,'h->0 [1,.1,.01]mm errors',errors,errors2)

    def test_old_two_layer_disk_model(self):
        old_path=Path(__file__).resolve().parents[5]/'scorpion_v2/lateral_pilot.py'
        spec=importlib.util.spec_from_file_location('legacy_analytical_disk',old_path)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        # CT-relevant wall depths, full technical rho range; enough image terms
        # for near-unit reflection. No FEM module or field file is imported.
        worst=0.;count=0
        for h in (32.,36.5,49.5,56.):
            legacy=old.DiskModel([60,100,140,200],h,terms=4096)
            new=[PlanarModel(s).prepare(h) for s in (60,100,140,200)]
            for rho1 in (.05,.5,5.,30.,250.):
                for rho2 in (.05,.5,5.,30.,250.):
                    zs=legacy.evaluate([rho1,rho2])[0]
                    zz=np.array([m.z([rho1,rho2]) for m in new])
                    worst=max(worst,float(np.max(np.abs(zz-zs))));count+=4
                    np.testing.assert_allclose(zz,zs,atol=2e-8,rtol=2e-11)
        print('legacy 4096-image two-layer disk checks',count,'max error [ohm]',worst)

    def test_three_layer_independent_quadrature(self):
        cases=[([30,3,9.315252924705511],[8,28.5]),([4,12,4],[36.5,117]),
               ([5,30,5],[51.6,198]),([250,.05,250],[5,25]),
               ([.05,250,.05],[5,25]),([.05,5,250],[.5,49]),
               ([250,5,.05],[24,25]),([12,4,9],[8,28.5])]
        worst=conv=0.
        for size in (60,200):
            m=PlanarModel(size);fine=PlanarModel(size,quad_order=24,tail_decay=30)
            for rho,h in cases:
                z=m.z(rho,h);ref=reference_z(size,rho,h)
                worst=max(worst,abs(z-ref));conv=max(conv,abs(z-fine.z(rho,h)))
                self.assertAlmostEqual(z,ref,delta=1e-7)
                self.assertAlmostEqual(z,fine.z(rho,h),delta=1e-7)
        print('3-layer reflection/adaptive/elliptic max error [ohm]',worst,
              '16/24 vs 24/30 quadrature change [ohm]',conv)

    def test_cache_fd_and_speed(self):
        m=PlanarModel(140);p=m.prepare([8.,28.5]);q=m.prepare([36.5,150])
        self.assertIs(p,m.prepare(np.array([8,28.5])))
        self.assertIsNot(p,q)
        self.assertFalse(p.kernel_weights_m_inv.flags.writeable)
        rho=np.array([30.,3.,9.315252924705511])
        def jac(step):
            return np.array([(p.z(rho*np.exp(np.eye(3)[i]*step))-p.z(rho*np.exp(-np.eye(3)[i]*step)))/(2*step) for i in range(3)])
        j1,j2=jac(1e-4),jac(3e-5)
        np.testing.assert_allclose(j1,j2,rtol=1e-6,atol=1e-7)
        self.assertAlmostEqual(j1.sum(),p.z(rho),delta=1e-6)
        start=time.perf_counter()
        for _ in range(10000):p.z(rho)
        microseconds=(time.perf_counter()-start)*1e6/10000
        print('log-FD 1e-4 vs 3e-5 max J difference [ohm]',float(np.max(np.abs(j1-j2))),
              'nodes',p.n_nodes,'warm z microseconds',microseconds)


if __name__=='__main__':unittest.main(verbosity=2)
