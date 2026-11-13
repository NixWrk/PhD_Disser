"""Read-only audit of Scorpion inspiration windows against original TXT traces."""
import base64
import csv
import html
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from common import ROOT,HERE,WORK,PIPE,read,write,sha

sys.path.insert(0,str(ROOT/"Colab Notebooks/scorpion_v2"))
sys.path.insert(0,str(PIPE/"tools"))
from audit_scorpion_session import load_txt
from lateral_pilot import candidate_windows
from scorpion_pulse_resistivity import cycle_data
from scorpion_qc import PARAMS

OUT=HERE/"window_check_20261112"
LOCAL=WORK/"window_check_20261112"
FILES=set()
PEOPLE={"nik":"Ник","georg":"Георгий"}
ROLE={"ttrkg":"ТТРКГ","lateral":"боковая","lateral_horizontal":"боковая горизонтальная",
      "lateral_vertical":"боковая вертикальная","disconnected":"отключён"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,
 "axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"path","savefig.facecolor":"white"})

def data(p):
    FILES.add(p);return read(p)
def fmt(v,d=2):return f"{v:.{d}f}".rstrip("0").rstrip(".").replace(".",",").replace("-","−")
def write_csv(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def corr(w):
    if len(w)<2:return None
    c=np.corrcoef(w);return float(np.median(c[np.triu_indices(len(w),1)]))

def collect():
    observed=data(WORK/"observed.local.json")["records"]
    primary=data(PIPE/"output/exploratory/scorpion_pulse_20261108/inputs/pulse.local.json")["records"]
    primary={r["record_id"]:r for r in primary}
    records=[]
    for who,exp in (("nik","scorpion_20261022"),("georg","scorpion_v2_georg")):
        root=ROOT/"Experiments"/exp
        if who=="nik":
            cache=root/"derived/exploratory/session_3340"
            annpath=root/"annotations/session_1140/candidate_annotations.local.json"
        else:
            cache=root/"derived/scorpion_review"
            annpath=root/"annotations/scorpion_review/annotations_candidates.local.json"
        summary=data(cache/"summary.local.json")["records"];anns=data(annpath)["records"]
        ids=sorted({r["id"].split("_ch")[0] for r in observed if r["series"]=="scorpion" and r["subject"]==who})
        for rid in ids:
            obs=[r for r in observed if r["id"].split("_ch")[0]==rid]
            fs=obs[0]["fs_hz"]
            s=next(r for r in summary if r["record_id"]==rid and r.get("fs",r.get("fs_hz_scenario"))==fs)
            a=next(r for r in anns if r["record_id"]==rid and r.get("fs_hz",r.get("fs_hz_scenario"))==fs)
            path=root/s["source_relative_path"];FILES.add(path)
            assert sha(path)==s["source_sha256"]==a["source_sha256"]
            frame=load_txt(path);n=len(frame);raw={c:frame[f"BEI{c}ohm_100kHz"].to_numpy(float) for c in (1,2)}
            cached=cache/(rid+".local.npz" if who=="nik" else s["key"]+".npz");FILES.add(cached)
            arrays=np.load(cached)
            if who=="nik":
                assert sha(cached)==s["arrays_sha256"]
                window=a["inner_windows_samples_half_open"]["inhale"]
                bands=a["boundary_uncertainty_ranges_s"]
                ref=s["ecg_reference"]
                roles={c:next((role for role,ch in s["physical_channel_roles"].items() if ch==c),"unknown") for c in (1,2)}
                if s["active_roles"]==["lateral"]:roles[1]="disconnected"
            else:
                window=candidate_windows(a["breathing"],fs,n)["inhale"]
                bands=[[v/fs for v in b] for b in a["breathing"]["boundary_uncertainty_ranges_samples"]]
                ref=s["selected_ecg_channel_candidate"]
                roles={int(c):v for c,v in a["channel_mapping_constraints"]["physical_channel_roles"].items()}
            if rid in primary:assert window==primary[rid]["window_samples_half_open"]
            for o in obs:
                if "window_samples" in o:assert window==o["window_samples"]
            start,end=window
            slow={};pulse={};peaks={}
            for c in (1,2):
                prefix="" if who=="nik" else "bei_"
                assert np.array_equal(raw[c],arrays[prefix+f"raw_{c}"])
                slow[c]=arrays[prefix+f"slow_{c}"]
                pulse[c]=arrays[f"pulse_{c}" if who=="nik" else f"bei_pulse_band_{c}"]
                peaks[c]=arrays[f"qrs_{c}" if who=="nik" else f"qrs_samples_{c}"]
                assert np.array_equal(frame[f"EMG{c}mV"].to_numpy(float),arrays[f"ecg_raw_{c}"])
            cycles={}
            for o in obs:
                c=o["channel"]
                retained,rejected,_=cycle_data(pulse[c],raw[c],peaks[ref],window,fs) if ref else ([],[],[])
                assert len(retained)==o["n_cycles"],rid
                if retained:
                    waves=np.array([v["centered_Z_ohm"] for v in retained])
                    np.testing.assert_allclose(waves,np.array(o["waves"]),atol=1e-14,rtol=0)
                assert abs(float(np.median(raw[c][start:end]))-o["Z0_ohm"])<1e-8
                cycles[c]=retained
            records.append(dict(id=rid,subject=who,fs=fs,n=n,size_mm=obs[0]["size_mm"],
                variant=obs[0]["variant"],roles=roles,window=window,window_s=[v/fs for v in window],
                boundary_ranges_s=bands,raw=raw,slow=slow,pulse=pulse,peaks=peaks,
                ref=ref,cycles=cycles,observed=obs,source_name=path.name,source_hash=sha(path),
                annotations_status=a["status"],annotation_path=annpath.relative_to(ROOT).as_posix(),
                source_path=path.relative_to(ROOT).as_posix()))
    assert len(records)==16 and sum(len(r["observed"]) for r in records)==18
    return records

def decorate(ax,r,whole=False):
    lo,hi=r["window_s"]
    ax.axvspan(lo,hi,color="#86bb9e",alpha=.24,zorder=0)
    for idx,(a,b) in enumerate(r["boundary_ranges_s"]):
        if idx==2 and not whole:continue
        ax.axvspan(a,b,color="#cfa066" if idx!=1 else "#c76b61",alpha=.23,zorder=0)
    ax.axvline(lo,color="#237b52",lw=.9);ax.axvline(hi,color="#237b52",lw=.9)
    ax.grid(alpha=.2);ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:.5g}".replace(".",",")))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:fmt(v)))

def plot_raw(ax,r,c,limits):
    fs=r["fs"];left=max(0,int(limits[0]*fs));right=min(r["n"],int(limits[1]*fs))
    t=np.arange(left,right)/fs
    ax.plot(t,r["raw"][c][left:right],lw=.42,color="#5b6e7e",alpha=.65,rasterized=True,label="Исходный BEI")
    # Existing lowpass is an aid for viewing; boundaries are not inferred from it alone.
    step=max(1,fs//50)
    ax.plot(t[::step],r["slow"][c][left:right:step],color="#b5551d",lw=1.2,label="Медленная составляющая")
    decorate(ax,r,limits[0]==0)
    ax.set_xlim(limits)
    ax.set_ylabel(f"BEI{c}, Ом")
    label=ROLE.get(r["roles"][c],r["roles"][c])
    ax.set_title(f"Канал {c}: {label}",loc="left")
    # Use extrema of visible raw values, rather than full-record autoscale in zooms.
    v=r["raw"][c][left:right];span=max(float(np.ptp(v)),.02)
    ax.set_ylim(float(v.min())-.07*span,float(v.max())+.07*span)

def plot_record(r):
    fig,axes=plt.subplots(4,1,figsize=(8.1,9.0),layout="constrained")
    lo,hi=r["window_s"]
    full=(0,r["n"]/r["fs"]);zoom=(max(0,lo-6),min(full[1],hi+7))
    for row,c in enumerate((1,2)):plot_raw(axes[row],r,c,full)
    for row,c in enumerate((1,2),2):plot_raw(axes[row],r,c,zoom)
    for ax in axes:ax.set_xlabel("Время от начала файла, с")
    for row,c in enumerate((1,2),2):
        for i,cyc in enumerate(r["cycles"].get(c,[])):
            axes[row].plot(np.array([cyc["start_sample"],cyc["stop_sample"]])/r["fs"],
                [.035,.035],transform=axes[row].get_xaxis_transform(),color=("#174e76" if i%2 else "#689bb9"),lw=3)
        if r["id"]=="SCV2-G-003":
            axes[row].axvspan(29,31,facecolor="none",edgecolor="#a22f2f",hatch="////",lw=.7)
    axes[0].legend(loc="upper right",fontsize=8)
    fig.suptitle(f"{PEOPLE[r['subject']]} · {r['size_mm']} мм · {r['id']}\n"
                 f"Использовано {fmt(lo)}–{fmt(hi)} с · {r['fs']} Гц",fontsize=12)
    fig.savefig(OUT/(r["id"]+".png"),dpi=300)
    fig.savefig(OUT/(r["id"]+".svg"))
    plt.close(fig)

def previews(records):
    for who in PEOPLE:
        subset=[r for r in records if r["subject"]==who]
        for chunk in range(0,len(subset),4):
            group=subset[chunk:chunk+4]
            fig,axes=plt.subplots(len(group),2,figsize=(12,2.2*len(group)),layout="constrained",squeeze=False)
            for row,r in enumerate(group):
                for col,c in enumerate((1,2)):
                    plot_raw(axes[row,col],r,c,(0,r["n"]/r["fs"]))
                    axes[row,col].set_title(r["id"]+" · "+str(r["size_mm"])+" мм · BEI"+str(c),loc="left")
            fig.savefig(LOCAL/f"preview_{who}_{chunk//4}.png",dpi=150);plt.close(fig)

def metrics(records):
    rows=[];trim=[]
    for r in records:
        lo,hi=r["window"];fs=r["fs"]
        for o in r["observed"]:
            c=o["channel"];x=r["raw"][c]
            wave=np.array(o["waves"])
            rows.append(dict(record_id=r["id"],subject=r["subject"],size_mm=r["size_mm"],channel=c,
                fs_hz=fs,window_start_s=lo/fs,window_end_s=hi/fs,
                margin_after_old_transition_s=lo/fs-r["boundary_ranges_s"][0][1],
                margin_before_old_exit_s=r["boundary_ranges_s"][1][0]-hi/fs,
                median_Z_ohm=float(np.median(x[lo:hi])),
                last_minus_first_second_ohm=float(np.median(x[hi-fs:hi])-np.median(x[lo:lo+fs])),
                retained_cycles=len(wave),median_cycle_correlation=corr(wave),
                source_sha256=r["source_hash"]))
            for edge in (0,1,2):
                bounds=(lo+edge*fs,hi-edge*fs)
                if bounds[1]<=bounds[0]:continue
                cycles,_,_=cycle_data(r["pulse"][c],x,r["peaks"][r["ref"]],bounds,fs) if r["ref"] else ([],[],[])
                w=np.array([v["centered_Z_ohm"] for v in cycles])
                trim.append(dict(record_id=r["id"],channel=c,trim_each_edge_s=edge,
                    start_s=bounds[0]/fs,end_s=bounds[1]/fs,n_cycles=len(w),
                    median_cycle_correlation=corr(w),
                    median_cycle_ptp_mOhm=float(1000*np.median(np.ptp(w,axis=1))) if len(w) else None,
                    median_Z_ohm=float(np.median(x[bounds[0]:bounds[1]]))))
    write_csv("window_metrics.csv",rows);write_csv("inner_window_check.csv",trim)
    return rows,trim

def focused_plots(records):
    rr=[r for r in records if r["id"] in ("SCV2-N-006","SCV2-N-007","SCV2-N-008")]
    fig,axes=plt.subplots(3,2,figsize=(7.6,6.5),layout="constrained")
    for row,r in enumerate(rr):
        for col,c in enumerate((1,2)):
            plot_raw(axes[row,col],r,c,(10,40))
            axes[row,col].set_title(r["id"]+" · "+("ТТРКГ" if c==1 else "боковая"),fontsize=9,loc="left")
            axes[row,col].set_xlabel("Время, с")
    for suffix in ("png","svg"):fig.savefig(OUT/("nik60_windows."+suffix),dpi=300)
    plt.close(fig)
    rr += [next(r for r in records if r["id"]=="SCV2-G-010")]
    fig,axes=plt.subplots(4,2,figsize=(7.6,7.0),layout="constrained",sharex=True,sharey="row")
    for row,r in enumerate(rr):
        c=next(iter(r["cycles"]));fs=r["fs"];lo,hi=r["window"]
        for col,edge in enumerate((0,1)):
            cycles,_,_=cycle_data(r["pulse"][c],r["raw"][c],r["peaks"][r["ref"]],(lo+fs*edge,hi-fs*edge),fs)
            w=np.array([v["centered_Z_ohm"] for v in cycles]);phase=np.arange(200)/200
            ax=axes[row,col]
            for line in w:ax.plot(phase,1000*line,color="#9faeb8",alpha=.48,lw=.7)
            ax.plot(phase,1000*np.median(w,axis=0),color="#195e83",lw=1.3)
            ax.set_title(r["id"]+" · "+fmt(lo/fs+edge)+"–"+fmt(hi/fs-edge)+" с\n"
                f"n = {len(w)}, r = "+fmt(corr(w),3),fontsize=9)
            ax.grid(alpha=.2);ax.set_xlabel("Фаза RR")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:fmt(v)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:fmt(v)))
            if col==0:ax.set_ylabel("ΔZ, мОм")
    for suffix in ("png","svg"):fig.savefig(OUT/("trimmed_pulse_comparison."+suffix),dpi=300)
    plt.close(fig)
    r=next(r for r in records if r["id"]=="SCV2-G-003");c=2;fs=r["fs"]
    rows=[]
    for bounds in [(29,44),(32,44)]:
        b=[int(t*fs) for t in bounds];cycles,_,_=cycle_data(r["pulse"][c],r["raw"][c],r["peaks"][r["ref"]],b,fs)
        w=np.array([x["centered_Z_ohm"] for x in cycles])
        rows.append(dict(record_id=r["id"],channel=c,start_s=bounds[0],end_s=bounds[1],
            status="original_used" if bounds[0]==29 else "diagnostic_only_not_adopted",
            median_Z_ohm=float(np.median(r["raw"][c][b[0]:b[1]])),n_cycles=len(w),
            median_cycle_correlation=corr(w),median_cycle_ptp_mOhm=float(1000*np.median(np.ptp(w,axis=1)))))
    write_csv("georg003_later_start.csv",rows)

def main():
    OUT.mkdir(exist_ok=True);LOCAL.mkdir(exist_ok=True,parents=True)
    records=collect()
    for r in records:plot_record(r)
    previews(records);rows,trim=metrics(records);focused_plots(records)
    description=[{k:v for k,v in r.items() if k not in ("raw","slow","pulse","peaks","observed")} for r in records]
    # Keep only exact sample pairs, not duplicated signal arrays, in the audit index.
    for r in description:
        r["cycles"]={str(c):[{k:v for k,v in cyc.items() if k!="centered_Z_ohm"} for cyc in cs] for c,cs in r["cycles"].items()}
    cycle_rows=[]
    for r in description:
        for c,cs in r["cycles"].items():
            for i,cyc in enumerate(cs,1):cycle_rows.append(dict(record_id=r["id"],channel=int(c),cycle=i,
                start_sample=cyc["start_sample"],stop_sample=cyc["stop_sample"],
                start_s=cyc["start_sample"]/r["fs"],stop_s=cyc["stop_sample"]/r["fs"],rr_s=cyc["rr_s"]))
    write_csv("used_cycles.csv",cycle_rows)
    write(LOCAL/"index.local.json",dict(records=description,sources=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for p in sorted(FILES)],
          producer_sha256=sha(__file__),original_annotations_changed=False,tissue_estimates_changed=False,
          slow_lowpass_hz=PARAMS["bei_slow_lowpass_hz"],pulse_band_hz=PARAMS["bei_pulse_band_hz"]))
    print("Verified 16 source TXT files and 18 used directions; plots and exact cycle boundaries saved.")
    for row in trim:
        if row["record_id"] in ("SCV2-N-006","SCV2-N-007","SCV2-N-008"):print(row)

if __name__=="__main__":main()
