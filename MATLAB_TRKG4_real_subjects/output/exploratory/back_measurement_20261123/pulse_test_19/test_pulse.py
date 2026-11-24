import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np
from scipy import signal

ROOT = Path.cwd()
SPEC = importlib.util.spec_from_file_location('pulse19', ROOT / 'Colab Notebooks/exploratory/back_measurement_20261123/pulse_20261119.py')
p = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p)


def synthetic(fs=1000, noise=.002):
    t = np.arange(48*fs)/fs
    rng = np.random.default_rng(19)
    e = noise*rng.normal(size=len(t))
    for b in np.arange(1, 47, .8):
        e += np.exp(-.5*((t-b)/.015)**2)
        e += .1*np.exp(-.5*((t-b-.25)/.05)**2)
    pulse = .02*np.sin(2*np.pi*1.25*(t-1))
    z = 70 + pulse + .3*np.sin(2*np.pi*.15*t)
    return t, e, z


class Checks(unittest.TestCase):
    def test_known_frequency_amplitude_and_ratio(self):
        for fs in [400,1000]:
            t,e,z=synthetic(fs)
            r=p.analyze_pulse(t,e,z,2*z,return_cycles=True)
            self.assertGreater(r['paired']['n_common_cycles'],35)
            self.assertAlmostEqual(r['ecg']['rr_median_s'],.8,delta=.003)
            self.assertAlmostEqual(r['paired']['ptp_ratio_2_over_1_median'],2,places=10)
            sos=signal.butter(4,[.7,12],btype='bandpass',fs=fs,output='sos')
            _,h=signal.sosfreqz(sos,worN=[1.25],fs=fs)
            expected=.04*abs(h[0])**2
            self.assertAlmostEqual(r['channels']['1']['common_cycles']['ptp_median_ohm'],expected,delta=.0001)
            known=np.arange(1,47,.8)
            errors=np.min(abs(known[:,None]-np.array(r['ecg']['r_times_s'])[None,:]),axis=1)
            self.assertLess(np.quantile(errors,.9),.003)
            json.dumps(r,allow_nan=False)

    def test_clean_gaussian_qrs_not_misclassified_as_steps(self):
        t,e,z=synthetic(noise=0)
        r=p.analyze_pulse(t,e,z,z)
        self.assertEqual(r['ecg']['channels']['1']['step_outlier_samples'],0)
        self.assertGreater(r['paired']['n_common_cycles'],35)

    def test_flat_ecg_and_flat_single_bei(self):
        t,e,z=synthetic()
        r=p.analyze_pulse(t,np.ones(len(t)),z,z)
        self.assertEqual(r['ecg']['n_candidates'],0)
        self.assertIsNone(r['channels']['1']['common_cycles']['ptp_median_ohm'])
        r=p.analyze_pulse(t,e,np.full(len(t),70.),z)
        self.assertEqual(r['paired']['n_common_cycles'],0)
        self.assertIn('bei1_flat',r['qc']['warnings'])
        self.assertGreater(r['channels']['2']['n_accepted_cycles'],35)
        json.dumps(r,allow_nan=False)

    def test_unchanged_inputs_and_absolute_time_and_indices(self):
        t,e,z=synthetic(); originals=[a.copy() for a in [t,e,z]]
        peaks=np.rint(np.arange(1,47,.8)*1000).astype(int)
        r=p.analyze_pulse(t+123,e,z,z,r_indices=peaks,interval_s=(133.,153.),return_cycles=True)
        self.assertEqual(r['ecg']['r_indices'],peaks.tolist())
        self.assertEqual(r['ecg']['r_times_s'][0],124.)
        self.assertFalse(r['ecg']['events_are_confirmed_R_waves'])
        for row in r['cycles']:
            if row['paired_accepted']:
                self.assertGreaterEqual(row['start_s'],133.)
                self.assertLessEqual(row['end_s'],153.)
        for a,b in zip([t,e,z],originals):np.testing.assert_array_equal(a,b)

    def test_step_spike_and_nan_do_not_bridge_filter(self):
        for kind in ['spike','nan','constant']:
            t,e,z=synthetic(); bad=z.copy()
            if kind=='spike':bad[24000]+=100
            elif kind=='nan':bad[23900:24100]=np.nan
            else:bad[23800:24200]=bad[23800]
            r=p.analyze_pulse(t,e,bad,z,return_cycles=True)
            self.assertGreater(r['channels']['1']['qc']['invalid_raw_fraction'],0)
            self.assertGreater(r['paired']['n_common_cycles'],15)
            self.assertLess(r['paired']['n_common_cycles'],35)
            for row in r['cycles']:
                if row['paired_accepted']:
                    self.assertTrue(row['end_s']<18.8 or row['start_s']>29.2)
            json.dumps(r,allow_nan=False)

    def test_alternating_samples_preserved_and_suppressed_by_filter(self):
        t,e,z=synthetic()
        alt=z+.8*(-1.)**np.arange(len(z))
        a=p.analyze_pulse(t,e,z,2*z)
        b=p.analyze_pulse(t,e,alt,2*z)
        self.assertAlmostEqual(b['channels']['1']['qc']['alternating_component_ohm'],.8,delta=1e-5)
        self.assertEqual(b['channels']['1']['qc']['step_outlier_samples'],0)
        self.assertEqual(a['paired']['n_common_cycles'],b['paired']['n_common_cycles'])
        self.assertAlmostEqual(a['channels']['1']['common_cycles']['ptp_median_ohm'],b['channels']['1']['common_cycles']['ptp_median_ohm'],delta=1e-5)

    def test_random_distorted_ecg_and_good_second_ecg(self):
        t,e,z=synthetic(); noise=np.random.default_rng(120).normal(size=len(t))
        a=p.analyze_pulse(t,noise,z,z)
        self.assertFalse(a['paired']['sufficient_cycles'])
        b=p.analyze_pulse(t,noise,z,z,ecg2=e)
        self.assertEqual(b['ecg']['selected_channel'],'2')
        self.assertGreater(b['paired']['n_common_cycles'],35)

    def test_no_sign_forcing_or_channel_scale_change(self):
        t,e,z=synthetic()
        a=p.analyze_pulse(t,e,z,-2*z)
        self.assertAlmostEqual(a['paired']['ptp_ratio_2_over_1_median'],2,places=10)
        self.assertAlmostEqual(a['paired']['waveform_correlation_median'],-1,places=10)

    def test_invalid_contract(self):
        t,e,z=synthetic()
        cases=[dict(time_s=t[::2],ecg=e,reo1=z,reo2=z),
               dict(time_s=t[::-1],ecg=e,reo1=z,reo2=z),
               dict(time_s=np.r_[t[:20000],t[20000:]+1],ecg=e,reo1=z,reo2=z),
               dict(time_s=t,ecg=e,reo1=z,reo2=z,r_indices=[1,1]),
               dict(time_s=t,ecg=e,reo1=z,reo2=z,r_indices=[1.5,4]),
               dict(time_s=t,ecg=e,reo1=z,reo2=z,interval_s=(1,99))]
        for args in cases:
            with self.assertRaises(ValueError):p.analyze_pulse(**args)

    def test_short_all_nan_json_safe(self):
        t=np.arange(1000)/1000
        for e in [np.zeros(len(t)),np.full(len(t),np.nan)]:
            r=p.analyze_pulse(t,e,e,e)
            self.assertFalse(r['paired']['sufficient_cycles'])
            json.dumps(r,allow_nan=False)

    def test_real_conditions(self):
        folder=Path(__file__).parent
        rows=[]
        for k in [0,3,5,8,10,12,13,16,18,20,24]:
            a=np.load(folder/f'real_{k:02d}.npz')['raw']
            r=p.analyze_pulse(np.arange(len(a))/1000,a[:,1],a[:,3],a[:,4],ecg2=a[:,2],timebase_status='bin_matched_working_1000Hz',return_cycles=True)
            (folder/f'result_{k:02d}.json').write_text(json.dumps(r,allow_nan=False,indent=2),encoding='utf8')
            for row in r['cycles']:
                self.assertEqual(row['paired_accepted'],row['channels']['1']['accepted'] and row['channels']['2']['accepted'])
            for ch in ['1','2']:
                cr=r['channels'][ch]
                for diagnostic in cr['filter_sensitivity_timing_cycles'].values():
                    self.assertEqual(diagnostic['n_cycles'],r['qc']['n_timing_only_common_cycles'])
            if k in [3,8,16,20]:
                self.assertGreater(r['qc']['n_timing_only_common_cycles'],30)
                self.assertIsNotNone(r['channels']['1']['timing_only_diagnostic']['ptp_median_ohm'])
                self.assertIsNone(r['channels']['1']['common_cycles']['ptp_median_ohm'])
            rows.append(dict(index=k,ecg=r['ecg']['selected_channel'],n_candidates=r['ecg']['n_candidates'],n_qrs_pass=r['ecg']['n_morphology_pass'],common=r['paired']['n_common_cycles'],ptp=[r['channels'][c]['common_cycles']['ptp_median_ohm'] for c in ['1','2']],alternating=[r['channels'][c]['qc']['alternating_component_ohm'] for c in ['1','2']],filter_ratios={c:{s:q['ratio_to_primary'] for s,q in r['channels'][c]['filter_sensitivity_common_cycles'].items()} for c in ['1','2']},warnings=r['qc']['warnings']))
        self.assertGreater(rows[0]['common'],10)
        self.assertEqual(rows[-1]['common'],0)
        (folder/'real_summary.json').write_text(json.dumps(rows,allow_nan=False,indent=2),encoding='utf8')
        print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':unittest.main(verbosity=2)
