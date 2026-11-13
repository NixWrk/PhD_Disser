"""Held-out comparison of the signed pulses in the nine BMSTU recordings."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from launch import HERE, OUTPUT, PILOT, WORK

SIZES = np.array([50, 60, 70, 80, 90, 110, 120, 130, 140])
MODELS = {"soft": [0], "soft_lung": [0, 1], "soft_fat": [0, 4],
          "soft_lung_fat": [0, 1, 4]}
LABELS = ["Мягкие ткани", "Мягкие ткани + лёгкие", "Мягкие ткани + жир",
          "Мягкие ткани + лёгкие + жир"]
COLORS = ["#64748b", "#1966a1", "#c66921", "#6b4799"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csvout(name, rows):
    with (HERE/name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def center(waves):
    return waves-waves.mean(axis=-1, keepdims=True)


def cpu_medians(waves, ids, sl):
    return center(np.stack([np.median(w[i[sl]], axis=1) for w,i in zip(waves,ids)], axis=1))


def gpu_medians(waves, ids, sl, index):
    with torch.cuda.device(index), torch.inference_mode():
        device=torch.device(f"cuda:{index}")
        result=[]
        for w,i in zip(waves,ids):
            wgpu=torch.as_tensor(w,device=device)
            batches=[]
            for block in torch.as_tensor(i[sl],device=device).split(128):
                ordered=torch.sort(wgpu[block],dim=1).values
                lo=(ordered.shape[1]-1)//2
                hi=ordered.shape[1]//2
                batches.append(((ordered[:,lo]+ordered[:,hi])*.5).cpu().numpy())
            result.append(np.concatenate(batches))
        torch.cuda.synchronize(device)
        return center(np.stack(result,axis=1))


def bootstrap(waves, count=2048):
    rng=np.random.default_rng(20261110)
    ids=[rng.integers(0,len(w),(count,len(w)),dtype=np.int64) for w in waves]
    use_gpu=torch.cuda.device_count() >= 2
    check_n=512
    timing={}
    start=perf_counter()
    reference=cpu_medians(waves,ids,slice(check_n))
    timing["cpu_512_s"]=perf_counter()-start
    if use_gpu:
        with ThreadPoolExecutor(max_workers=2) as pool:
            def dual(n):
                jobs=[pool.submit(gpu_medians,waves,ids,sl,i)
                      for i,sl in enumerate((slice(0,n//2),slice(n//2,n)))]
                return np.concatenate([j.result() for j in jobs])
            dual(16)
            start=perf_counter()
            check=dual(check_n)
            timing["two_gpu_512_s"]=perf_counter()-start
            np.testing.assert_allclose(check,reference,rtol=0,atol=1e-12)
            if timing["two_gpu_512_s"]<timing["cpu_512_s"]:
                start=perf_counter()
                all_samples=dual(count)
                timing.update(backend="two_gpu",full_s=perf_counter()-start,
                              devices=[torch.cuda.get_device_name(i) for i in range(2)])
                return all_samples,timing
    start=perf_counter()
    all_samples=cpu_medians(waves,ids,slice(count))
    timing.update(backend="cpu",full_s=perf_counter()-start)
    return all_samples,timing


def load_measurements():
    path=OUTPUT/"bmstu_pulse_20261107/inputs/pulse.local.json"
    subjects=read(path)["subjects"]
    records=sorted(next(s["records"] for s in subjects if s["subject_alias"]=="nik"),
                   key=lambda r:r["size_mm"])
    assert [x["size_mm"] for x in records]==SIZES.tolist()
    waves=[np.array([c["centered_native_mohm"] for c in r["cycles"]])*1e-3 for r in records]
    factors=np.array([r["rho0_ohm_m"]/r["dZ_dlogrho_ohm"] for r in records])
    measured=center(np.array([np.median(w,axis=0) for w in waves]))
    amp=np.array([np.median(np.ptp(w,axis=1)) for w in waves])
    np.testing.assert_allclose(amp,[r["delta_Z_median_ohm"] for r in records],atol=1e-12)
    np.testing.assert_allclose(amp*factors,[r["delta_rho_median_ohm_m"] for r in records],atol=1e-12)
    np.testing.assert_allclose(np.ptp(measured,axis=-1)*factors,
                               [r["ensemble_peak_to_peak_ohm_m"] for r in records],atol=1e-12)
    return path,waves,measured,factors,amp


def load_scenarios():
    p=read(PILOT/"cpu_one.local.json")
    rows=p["rows"].copy()
    for i in (1,2):
        w=read(WORK/f"worker_{i}.local.json")
        assert w["mesh_sha256"]==p["identity"]["mesh_sha256"]
        assert w["pilot_plan_sha256"]==p["identity"]["plan_sha256"]
        rows+=w["rows"]
    scenarios={}
    for r in rows:
        key=(r["frequency_hz"],r["heart_scenario"])
        scenarios.setdefault(key,[]).append(r)
    for rs in scenarios.values():
        rs.sort(key=lambda r:r["L_mm"])
        assert [r["L_mm"] for r in rs]==SIZES.tolist()
        assert all(r["rho_ohm_m"]==rs[0]["rho_ohm_m"] for r in rs)
    return scenarios


def folds():
    for anchor in (120,130,140):
        yield "pair",anchor,np.flatnonzero((SIZES<90)|(SIZES==anchor)),np.array([4,5])
    for anchor in (110,120,130,140):
        yield "long",anchor,np.flatnonzero((SIZES<=90)|(SIZES==anchor)),np.flatnonzero((SIZES>90)&(SIZES!=anchor))


def predict(j,cols,train,test,measured):
    design=j[np.ix_(train,cols)]
    scales=np.linalg.norm(design,axis=0)
    assert np.all(scales>0)
    scaled=design/scales
    rank=np.linalg.matrix_rank(scaled)
    if rank!=len(cols):
        raise ValueError("A training design is rank deficient")
    solve=np.linalg.pinv(scaled,rcond=1e-12)/scales[:,None]
    return j[np.ix_(test,cols)]@solve, solve@measured[train],float(np.linalg.cond(scaled))


def summarize(scenarios, measured, boot, factors):
    scores, predictions, curves, aggregate = [], [], [], []
    main_predictions={}
    for (freq,heart),rows in sorted(scenarios.items()):
        j=np.array([r["J_logrho_ohm"] for r in rows])
        for model,cols in MODELS.items():
            for family in ("pair","long"):
                errors,boot_errors,jumps=[],[],[]
                for kind,anchor,train,test in folds():
                    if kind!=family:
                        continue
                    op,eta,condition=predict(j,cols,train,test,measured)
                    yhat=op@measured[train]
                    a=np.ptp(yhat,axis=1)
                    observed=np.ptp(measured[test],axis=1)
                    boot_error=np.mean((op@boot[:,train,:]-boot[:,test,:])**2,axis=(1,2))
                    mse=float(np.mean((yhat-measured[test])**2))
                    errors.append(mse)
                    boot_errors.append(boot_error)
                    context=dict(frequency_hz=freq,heart_scenario=heart,model=model,
                                 fold_family=family,anchor_mm=anchor,
                                 train_sizes_mm=" ".join(map(str,SIZES[train])),
                                 test_sizes_mm=" ".join(map(str,SIZES[test])))
                    scores.append(dict(**context,rmse_mohm=1000*np.sqrt(mse),
                                       normalized_condition=condition,max_abs_delta_logrho=float(np.max(np.abs(eta)))))
                    for i,row in enumerate(test):
                        predictions.append(dict(**context,size_mm=int(SIZES[row]),
                                                measured_median_wave_range_mohm=1000*observed[i],
                                                predicted_median_wave_range_mohm=1000*a[i],
                                                measured_apparent_median_wave_range_ohm_m=factors[row]*observed[i],
                                                predicted_apparent_median_wave_range_ohm_m=factors[row]*a[i]))
                        for k,v in enumerate(yhat[i]):
                            curves.append(dict(**context,size_mm=int(SIZES[row]),phase_RR=k/len(yhat[i]),
                                               predicted_Z_mohm=1000*v,observed_Z_mohm=1000*measured[row,k]))
                    if family=="pair":
                        jumps.append([1000*(a[1]-a[0]),1000*(a[1]*factors[5]-a[0]*factors[4])])
                        if freq==50000 and heart=="blood_proxy":
                            main_predictions[model,anchor]=yhat
                q=np.quantile(1000*np.sqrt(np.mean(boot_errors,axis=0)),[.025,.5,.975])
                aggregate.append(dict(frequency_hz=freq,heart_scenario=heart,model=model,fold_family=family,
                    rmse_mohm=1000*np.sqrt(np.mean(errors)),
                    bootstrap_rmse_q025_mohm=q[0],bootstrap_rmse_median_mohm=q[1],bootstrap_rmse_q975_mohm=q[2],
                    jump_Z_mohm_by_anchor=[x[0] for x in jumps],
                    jump_apparent_milliohm_m_by_anchor=[x[1] for x in jumps]))
    return scores,predictions,curves,aggregate,main_predictions


def make_figure(measured,predictions):
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True,layout="constrained")
    phase=np.arange(measured.shape[1])/measured.shape[1]
    for i,ax in enumerate(axes):
        ax.plot(phase,1000*measured[4+i],color="#111827",linewidth=2.2,label="Измерение")
        for k,(model,label) in enumerate(zip(MODELS,LABELS)):
            waves=1000*np.array([predictions[model,s][i] for s in (120,130,140)])
            ax.plot(phase,waves.mean(0),color=COLORS[k],label=label)
            ax.fill_between(phase,waves.min(0),waves.max(0),color=COLORS[k],alpha=.10)
        ax.set_title(f"{SIZES[4+i]} мм")
        ax.set_xlabel("Доля интервала R–R")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Пульсовое изменение импеданса, мОм")
    axes[1].legend(fontsize=8,loc="best")
    fig.suptitle("Прогноз для двух отложенных записей МГТУ, У1\n50 кГц, ρ сердца 1,35 Ом·м")
    for ext in ("png","svg"):
        fig.savefig(HERE/f"heldout_90_110.{ext}",dpi=180)
    plt.close(fig)


def write_nonlinear_plan(scenarios,measured):
    rows=scenarios[50000,"blood_proxy"]
    j=np.array([r["J_logrho_ohm"] for r in rows])
    _,_,train,test=next(f for f in folds() if f[0]=="pair" and f[1]==130)
    targets=[]
    for model in ("soft_lung","soft_fat"):
        cols=MODELS[model]
        op,eta,_=predict(j,cols,train,test,measured)
        predicted=op@measured[train]
        for index,i in enumerate(test):
            for endpoint,k in (("min",int(predicted[index].argmin())),("max",int(predicted[index].argmax()))):
                rho=np.array(rows[i]["rho_ohm_m"])
                rho[cols]*=np.exp(eta[:,k])
                targets.append(dict(L_mm=int(SIZES[i]),model=model,endpoint=endpoint,
                                    rho_ohm_m=rho.tolist(),phase_RR=k/measured.shape[1],
                                    base_Z_ohm=rows[i]["Z_ohm"],linear_delta_Z_ohm=predicted[index,k]))
    (WORK/"nonlinear_plan.local.json").write_text(json.dumps(dict(targets=targets),indent=2),encoding="utf-8")


def main():
    path,waves,measured,factors,amp=load_measurements()
    scenarios=load_scenarios()
    write_nonlinear_plan(scenarios,measured)
    boot,timing=bootstrap(waves)
    scores,predictions,curves,aggregate,main_predictions=summarize(scenarios,measured,boot,factors)
    csvout("fold_scores.csv",scores)
    csvout("heldout_amplitudes.csv",predictions)
    csvout("heldout_waveforms.csv",curves)
    rows=[]
    for (freq,heart),rs in sorted(scenarios.items()):
        for r in rs:
            for k,tissue in enumerate(["Мягкие ткани","Лёгкие","Кость","Сердце","Жир"]):
                rows.append(dict(size_mm=r["L_mm"],frequency_hz=freq,heart_scenario=heart,tissue=tissue,
                                 rho_ohm_m=r["rho_ohm_m"][k],modeled_Z_ohm=r["Z_ohm"],
                                 dZ_drho=r["absolute_ohm_per_ohm_m"][k],relative=r["relative_elasticity"][k],
                                 dZ_dlogrho_ohm=r["J_logrho_ohm"][k]))
    csvout("sensitivity.csv",rows)
    metrics=dict(aggregate=aggregate,bootstrap=timing,bootstrap_count=len(boot),pulse_input_sha256=digest(path),
        observed=dict(sizes_mm=SIZES.tolist(),conversion_factor_ohm_m_per_ohm=factors.tolist(),
                      median_cycle_range_mohm=(1000*amp).tolist(),
                      median_wave_range_mohm=(1000*np.ptp(measured,axis=1)).tolist(),
                      apparent_median_cycle_range_ohm_m=(amp*factors).tolist(),
                      apparent_median_wave_range_ohm_m=(np.ptp(measured,axis=1)*factors).tolist()))
    (HERE/"comparison.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    make_figure(measured,main_predictions)
    print(json.dumps(dict(bootstrap=timing,observed=metrics["observed"],main=[r for r in aggregate
        if r["frequency_hz"]==50000 and r["heart_scenario"]=="blood_proxy"]),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
