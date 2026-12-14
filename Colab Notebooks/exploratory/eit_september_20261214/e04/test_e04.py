"""Tests of published aggregates, with no access to the private study data."""
import csv
import hashlib
import json
from pathlib import Path
import unittest
from view_results import data

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE/(name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


class CheckE04(unittest.TestCase):
    def test_pinned_sources(self):
        manifest=rows('baseline')
        self.assertEqual(len(manifest),36)
        for r in manifest:
            content=(HERE.parent/r['file']).read_bytes().replace(b'\r\n',b'\n')
            self.assertEqual(hashlib.sha256(content).hexdigest(),r['sha256_lf'])

    def test_replay(self):
        src=rows('../standalone')
        for r in rows('tissues'):
            if r['variant']!='split_original':
                continue
            original,=[x for x in src if x['step']==r['step'] and x['compartment']==r['region']]
            self.assertEqual(r['frame'],original['frame'])
            for col,prior in [('rho_ohm_m','rho_ohm_m'),('delta_ohm_m','delta_rho_ohm_m')]:
                if original[prior]:
                    self.assertAlmostEqual(float(r[col]),float(original[prior]),places=9)
                else:
                    self.assertEqual(r[col],'')

    def test_coverage(self):
        labels,payload=json.loads(data())
        self.assertEqual(len(labels),9)
        for name,seq in payload.items():
            self.assertEqual([x['frame'] for x in seq],[204,82,281,462,659,854,1029,1208])
            self.assertEqual([x['beats'] for x in seq],[15,8,7,7,8,8,7,8])
            expected={'split_original':7,'united_old':0}.get(name,8)
            self.assertEqual(sum(r['converged'] for r in seq),expected)
            for x in seq:
                self.assertEqual(x['fat'] is not None,name.startswith('fat_'))
                self.assertEqual(x['lung_derived'],name.startswith('split_'))

    def test_geometry(self):
        for row in rows('quality'):
            sel=[r for r in rows('tissues') if (r['variant'],r['step'])==(row['variant'],row['step'])]
            self.assertAlmostEqual(sum(float(r['volume_ml']) for r in sel),19528.93197376,places=5)
            self.assertEqual([r['region'] for r in sel if r['fixed']=='1'],['bones'])
            self.assertEqual(float(next(r['rho_ohm_m'] for r in sel if r['region']=='bones')),50)
        self.assertEqual(int(next(x['elements'] for x in rows('fat_summary') if x['region']=='fat')),88442)

    def test_fd_and_start(self):
        fd=rows('derivative')
        self.assertEqual(len(fd),22)
        self.assertLess(max(float(x['corrected_rel_error']) for x in fd),3e-7)
        self.assertGreater(min(float(x['original_rel_error']) for x in fd),0.15)
        t={(x['variant'],x['step'],x['region']):x for x in rows('tissues')}
        for (v,s,k),x in t.items():
            if v.endswith('_cold') and x['fixed']=='0':
                y=t[v.replace('_cold','_exact'),s,k]
                for col,tol in [('rho_ohm_m',1.2e-4),('delta_ohm_m',1.2e-5)]:
                    self.assertLess(abs(float(x[col])-float(y[col])),tol)
            if v=='united_exact':
                self.assertEqual(x['initial_rho'],t['united_old',s,k]['initial_rho'])

    def test_bounds(self):
        for r in rows('quality'):
            if r['variant'].endswith('_box'):
                self.assertFalse(r['outside_scenario'])
            if r['variant']=='fat_box':
                self.assertIn('fat',r['at_bound'].split('|'))
        for x in rows('overview'):
            if x['variant']=='fat_exact':
                self.assertLess(float(x['fat']),float(x['soft']))

    def test_omitted(self):
        t={(x['variant'],x['step']):x for x in rows('quality')}
        o=rows('omitted_channels')
        self.assertEqual(len(o),80)
        for r in o:
            if r['rule']=='free':
                self.assertAlmostEqual(float(r['fit_pct']),float(t[r['variant'],r['step']]['pulse_pct']),places=7)
        for rule in ('fat_constant','shared_log'):
            group=[x for x in o if x['variant']=='fat_exact' and x['rule']==rule]
            self.assertEqual(sum(int(x['free_better']) for x in group),67)
            self.assertEqual(sum(int(x['n']) for x in group),68)


if __name__=='__main__':
    unittest.main()
