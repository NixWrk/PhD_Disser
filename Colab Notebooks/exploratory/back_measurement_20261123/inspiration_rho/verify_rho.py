"""Воспроизводимые проверки значений, полученных для исходных восьмисекундных окон."""
import numpy as np
import pandas as pd

import summarize_rho as s


def verify():
    f = pd.read_csv(s.HERE/"fem60_fields.csv")
    fits = pd.read_csv(s.HERE/"fem60_fits.csv")
    assert len(f)==64 and len(fits)==16
    assert not f.duplicated(s.KEY+["scenario"]).any()
    good = f.root_converged
    assert f.loc[good, "prediction_is_full_FEM"].all()
    n = f[good & f.size_mm.eq(60)]
    assert (n.predicted_Z_ohm-n.measured_Z_ohm).abs().max()<1.1e-5
    assert f.loc[~good,"predicted_Z_ohm"].isna().all()
    x=f[good & f.scenario.eq("common_absolute")]
    np.testing.assert_allclose(x.rho_soft_ohm_m,x.rho_fat_ohm_m,rtol=1e-10)
    nom=s.nominal_tissues()
    x=f[good & f.scenario.eq("common_multiplier")]
    np.testing.assert_allclose(x.rho_fat_ohm_m/x.rho_soft_ohm_m,nom["fat"]/nom["soft_background"],rtol=1e-9)
    r=pd.read_csv(s.HERE/"rho_by_size.csv")
    assert r.shape[0]==172 and not r.duplicated(s.KEY+["model","component"]).any()
    source=s.measurements()
    assert len(source)==16 and source.common_cycles.ge(5).sum()==10
    invalid=r.size_mm.eq(60) | r.common_cycles.lt(5) | r.J_ohm.isna()
    for col in ("delta_rho_signed_ohm_m","delta_rho_ptp_ohm_m","delta_rho_signed_q25_ohm_m","delta_rho_signed_q75_ohm_m"):
        assert r.loc[invalid,col].isna().all() and r.loc[~invalid,col].notna().all()
    x=r.loc[~invalid]
    np.testing.assert_allclose(1000*x.J_ohm*x.delta_rho_signed_ohm_m/x.rho_ohm_m,x.back_contrast_mohm,atol=1e-7,rtol=1e-9)
    np.testing.assert_allclose(1000*x.J_ohm.abs()*x.delta_rho_ptp_ohm_m/x.rho_ohm_m,x.back_median_wave_ptp_mohm,atol=1e-7,rtol=1e-9)
    assert (x.delta_rho_signed_q25_ohm_m<=x.delta_rho_signed_ohm_m).all()
    assert (x.delta_rho_signed_q75_ohm_m>=x.delta_rho_signed_ohm_m).all()
    ct=pd.read_csv(s.HERE/"rho_ct_mixtures.csv")
    cols=s.KEY+["effective_model","law"]
    assert len(ct)==128
    a=ct[ct.component.eq("soft")].merge(ct[ct.component.eq("fat")],on=cols,suffixes=("_s","_f"),validate="one_to_one")
    soft,fat,frac=a.rho_ohm_m_s,a.rho_ohm_m_f,a.fat_fraction_s
    back=np.where(a.law.eq("series"),(1-frac)*soft+frac*fat,1/((1-frac)/soft+frac/fat))
    np.testing.assert_allclose(back,a.rho_effective_ohm_m_s,rtol=2e-10)
    np.testing.assert_allclose(a.delta_rho_signed_ohm_m_f,a.fixed_fat_to_soft_rho_s*a.delta_rho_signed_ohm_m_s,rtol=2e-10,equal_nan=True)
    bi=pd.read_csv(s.HERE/"rho_bilateral.csv")
    assert len(bi)==9 and bi.eligible.sum()==6
    for row in bi[bi.eligible].itertuples():
        mat=np.array([[row.right_Jsoft_ohm,row.right_Jfat_ohm],[row.left_Jsoft_ohm,row.left_Jfat_ohm]])
        theta=np.array([row.delta_rho_soft_ohm_m/row.rho_soft_nominal_ohm_m,row.delta_rho_fat_ohm_m/row.rho_fat_nominal_ohm_m])
        np.testing.assert_allclose(1000*mat@theta,[row.right_contrast_mohm,row.left_contrast_mohm],atol=1e-7,rtol=1e-8)
    ext = s.HERE/"extended_holds"
    ecg = pd.read_csv(ext/"extended_cycles.csv")
    assert len(ecg)==510 and not ecg.duplicated(s.KEY+["pair","variant","timing_basis","channel"]).any()
    assert ecg.loc[ecg.size_mm.eq(60),"n_channel_accepted"].max()<5
    windows = pd.read_csv(ext/"extended_windows.csv")
    primary = windows[windows.variant.eq("primary")]
    assert len(primary)==25 and primary.duration_s.between(10,15).all()
    assert primary.respiratory_supported.sum()==19 and windows.manual_review_complete.all()
    long = pd.read_csv(ext/"rho_long_windows.csv")
    assert len(long)==34
    selected = long[long.delta_rho_signed_ohm_m.notna()]
    np.testing.assert_allclose(1000*selected.J_ohm*selected.delta_rho_signed_ohm_m/selected.rho_ohm_m,selected.pulse_contrast_mohm,atol=1e-7)
    assert long.loc[long.size_mm.eq(60),"delta_rho_signed_ohm_m"].isna().all()
    rare = pd.read_csv(ext/"cross_lead_140.csv").set_index("variant")
    assert tuple(rare.loc["primary", ["n_qrs","n_rr","n_back"]])==(15,14,14)
    assert tuple(rare.loc["original8", ["n_qrs","n_rr","n_back"]])==(8,7,7)
    assert rare.threshold_tolerance_variants_matching.eq(9).all()
    print("Проверены основные решения, 25 расширенных окон, 510 поканальных условий и повторный подсчёт.")


if __name__ == "__main__":
    verify()

