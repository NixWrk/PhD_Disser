"""19.11.2026. Чтение первичных записей и воспроизведение зафиксированной обработки."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
import zipfile

HERE = Path(__file__).resolve().parent
X = HERE.parents[1]
BACK = X/"back_measurement_20261123"
ES = X/"electrode_search_20261215"
KR = X/"critical_review_20261216"
SC = X/"scorpion_20261214"
OUT = HERE/"private"
ROOT = X.parents[1]
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["MPLCONFIGDIR"] = str(OUT/"fonts")
sys.dont_write_bytecode = True
sys.path.insert(0,str(BACK))
import numpy as np
from scipy import signal
from analyze_recordings_20261119 import iter_exports, expected_records, identify, HEADER
from verify_exports_20261119 import verify, read_intervals, ARCHIVE_SHA256
import pulse_20261119 as pulse
from summarize_pulse_20261119 import review_windows

DATE = "2026-11-19"
FS = 1000
SUBJECTS = ("U1","U2")
POSITIONS = ("seated","lying")
KEY = ("participant","posture","pair","size_mm")


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def near(x,y,tol=5.1e-7):
    if y in ("",None):
        check(x is None,"missing estimate was filled")
    else:
        check(x is not None and abs(float(x)-float(y))<=tol,"numeric disagreement")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",
                    encoding="utf-8",newline="\n")


def table(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(path,rows):
    check(len(rows)>0,"empty table")
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        for row in rows:
            check(row.keys()==rows[0].keys(),"row schema")
            writer.writerow(row)


def indexed(rows,fn):
    d = {}
    for row in rows:
        k = fn(row)
        check(k not in d,"duplicate observation")
        d[k] = row
    return d


def key(r):
    return tuple(r[k] for k in KEY[:3])+(int(r["size_mm"]),)


def tag(k):
    s,pos,pair,size = k
    return f"{s}_{pos}_{pair}_{size}"


def matched(k):
    return k in expected_records() and k[2]=="back_arm" and k[3] in (100,200)


def source():
    v = read(X.parent/"config/storage.local.json")["scorpion_archives"][DATE]
    check(v["sha256"]==ARCHIVE_SHA256==sha(v["file"]),"unexpected archive")
    check(HEADER[3:5]==("BEI1ohm_100kHz","BEI2ohm_100kHz"),"device fields")
    return Path(v["file"])


def prepare_archive(full):
    path = source()
    intervals = BACK/"bin_intervals_20261119.csv"
    cert = OUT/"binary.json"
    if full or not cert.exists():
        audit = verify(path,read_intervals(intervals))
        dump(cert,dict(archive=ARCHIVE_SHA256,intervals=sha(intervals),audit=audit,
                       code=sha(BACK/"verify_exports_20261119.py"),
                       decoder=sha(X.parent/"scorpion_v2/inspect_scorpion_bin.py")))
    cache = read(cert)
    check(cache["archive"]==ARCHIVE_SHA256 and cache["intervals"]==sha(intervals) and
          cache["code"]==sha(BACK/"verify_exports_20261119.py") and
          cache["decoder"]==sha(X.parent/"scorpion_v2/inspect_scorpion_bin.py"),"BIN verification expired")
    audit = cache["audit"]
    check(audit["status"]=="PASS" and audit["exports"]==25 and audit["columns_verified"]==11 and
          audit["matched_rows"]==1719833 and audit["nominal_fs_hz"]==FS and
          max(audit["maximum_residual_by_column"][c] for c in HEADER[3:5])<1.5e-14,"text/BIN")
    with zipfile.ZipFile(path) as archive:
        hashes = {identify(p):hashlib.sha256(archive.read(p)).hexdigest()
                  for p in archive.namelist() if p.lower().endswith(".txt")}
    check(set(hashes)==expected_records(),"source set")
    return path,hashes


def metadata():
    bins = indexed(table(BACK/"bin_intervals_20261119.csv"),key)
    ordered = sorted(bins,key=lambda k:int(bins[k]["start_data_index"]))
    end = -1
    for k in ordered:
        b = bins[k]
        a = int(b["start_data_index"])
        check(a>=end and int(b["nominal_fs_hz"])==FS and b["frequency_blocks"]=="1","clock or overlap")
        end = int(b["end_data_index_exclusive"])
        check(end-a==int(b["samples"]),"interval length")
    for s,sizes in zip(SUBJECTS,([200,140,100,60],[140,60,100,200])):
        check([k[3] for k in ordered if k[0]==s and k[1:3]==("seated","back_arm")]==sizes,"order")
        for size in sizes:
            check(ordered.index((s,"seated","back_arm",size))<ordered.index((s,"lying","back_arm",size)),
                  "posture sequence")
    rows = [r for r in table(ES/"sessions/pairs.csv") if r["date"]==DATE]
    session = indexed(rows,lambda r:(r["participant"],r["posture"],r["record"].rsplit("_",1)[0],
                                     int(r["record"].rsplit("_",1)[1])))
    ecg = table(BACK/"ecg_assignment_20261119.csv")
    assignment = indexed([r for r in ecg if r["row_type"]=="assignment"],
                         lambda r:(r["subject"],r["posture"],r["configuration"],int(r["size_mm"])))
    source_q = indexed([r for r in ecg if r["row_type"]=="record"],
                       lambda r:(key(r),int(r["channel"])))
    windows = review_windows()
    recorded = indexed([r for r in table(BACK/"pulse_levels_20261119.csv")
                        if r["window"]=="inspiration_candidate"],key)
    m = indexed(table(SC/"measurement.csv"),lambda r:(key(r),int(r["channel"])))
    check(set(bins)==set(assignment)==set(session)==set(windows)==expected_records(),"protocol")
    check(len(recorded)==23 and len(m)==46 and len(source_q)==50,"channel coverage")
    return bins,session,assignment,source_q,windows,recorded,m


def linked(k,b,trial,assess,q,txt_digest,data):
    s,pos,pair,size = k
    check(trial["bei1"]=="right"+str(size) and trial["bei2"]==
          ("arms" if pair=="back_arm" else "left"+str(size)) and
          assess["h1_bei1"]=="right_posterior" and
          assess["h1_bei2"]==("arm_ttrkg" if pair=="back_arm" else "left_posterior"),"assignment")
    if size!=60:
        check(assess["preferred_hypothesis"]=="H1" and assess["evidence_code"].startswith("ECG_H1_"),"ECG")
    check(len(data)==int(trial["samples"])==int(b["samples"]) and data.shape[1]==11 and
          np.isfinite(data).all() and np.all(np.diff(data[:,0])%256==1) and
          data[0,0]==int(b["first_count"]) and data[-1,0]==int(b["last_count"]),"counter")
    for i in [1,2]:
        check(q[k,i]["archive_sha256"]==ARCHIVE_SHA256 and q[k,i]["source_sha256"]==txt_digest
              and int(q[k,i]["samples"])==len(data),"ECG source")


def filtered(z,fs):
    valid,_ = pulse._raw_quality(z,fs)
    b = signal.butter(4,(.7,12.),btype="bandpass",fs=fs,output="sos")
    out,mask = pulse._filter_segments(z,valid,fs,b,5,5.)
    return np.where(mask,1000*out,np.nan)


def summarise(k,data,interval,trial,r,measure):
    a,b = [int(round(f*FS)) for f in interval]
    check(a>=FS and b-a==8000 and b+FS<=len(data),"window extent")
    check(interval==tuple(float(r[i]) for i in ("start_s","stop_s"))==
          tuple(float(trial[i]) for i in ("start_s","stop_s")),"window identity")
    t = np.arange(len(data))/FS
    qc = pulse.analyze_pulse(t,data[:,1],data[:,3],data[:,4],ecg2=data[:,2],interval_s=interval,
                             timebase_status="bin_matched_working_1000Hz",return_cycles=True)
    cycles = [v for v in qc["cycles"] if v["paired_accepted"]]
    n = len(cycles)
    check(n==int(r["common_cycles"])==int(trial["cycles"])==qc["paired"]["n_common_cycles"] and
          str(qc["ecg"]["selected_channel"])==r["timing_emg"]==trial["timing_emg"] and
          "|".join(qc["qc"]["warnings"])==r["qc"]==trial["flags"] and
          qc["qc"]["n_timing_pass_cycles"]==int(r["timing_pass_cycles"]),"cycle QC")
    check((n>=5)==(trial["pulse"]=="candidate") and (k[3]!=60 or n<5),"pulse acceptance")
    fs = qc["timebase"]["fs_hz"]
    near(fs,FS,1e-6)
    track = np.zeros(8000,int)
    for count,v in enumerate(cycles,1):
        left,right = v["start_index"],v["end_index"]
        check(a<=left<right<=b,"cycle beyond window")
        track[left-a:right-a] = count
    check(not qc["ecg"]["events_are_confirmed_R_waves"],"QRS labels")
    traces = dict(elapsed_s=np.arange(8000)/FS,source_s=t[a:b],counter=data[a:b,0],
                  ecg1_mv=data[a:b,1],ecg2_mv=data[a:b,2],paired_cycle=track)
    stats,phase = [],{}
    for i in (1,2):
        full = data[:,i+2]
        raw = full[a:b]
        z = float(np.median(raw))
        filt = filtered(full,fs)
        measure_i = measure[k,i]
        change = [float(np.median(full[a+d:b+d])-z) for d in (-FS,FS)]
        shift = max(map(abs,change))
        alt = abs(np.median(raw[::2])-np.median(raw[1::2]))/2
        near(z,r[f"ch{i}_median_Z_ohm"])
        near(z,measure_i["z_ohm"],1e-10)
        near(shift,measure_i["max_shift_one_s_ohm"],1e-10)
        near(alt,measure_i["half_even_odd_difference_ohm"],1e-10)
        c = qc["channels"][str(i)]
        check(c["n_accepted_cycles"]==int(r[f"ch{i}_individually_accepted_cycles"]),"single channel")
        amplitudes,waves = [],[]
        for cycle in cycles:
            v = filt[cycle["start_index"]:cycle["end_index"]+1]
            check(np.isfinite(v).all(),"invalid filtered samples")
            near(np.ptp(v),cycle["channels"][str(i)]["ptp_ohm"]*1000,1e-8)
            amplitudes.append(np.ptp(v))
            waves.append(np.interp(np.linspace(0,1,201),np.linspace(0,1,len(v)),v-v[0]))
        lo,median,hi = np.quantile(amplitudes,[.25,.5,.75]) if n>=5 else (None,)*3
        if n>=5:
            phase[str(i)] = np.quantile(waves,[.25,.5,.75],axis=0)
            near(np.ptp(phase[str(i)][1]),r[f"ch{i}_median_wave_ptp_mohm"])
        ratios = [v["ratio_to_primary"] for v in c["filter_sensitivity_common_cycles"].values()
                  if v["ratio_to_primary"] is not None]
        low,high = min(ratios,default=None),max(ratios,default=None)
        for value,name in ((lo,"pulse_ptp_q25_mohm"),(median,"pulse_ptp_median_mohm"),
                           (hi,"pulse_ptp_q75_mohm"),(shift,"max_abs_median_shift_1s_ohm"),
                           (low,"min_filter_ratio"),(high,"max_filter_ratio")):
            near(value,r[f"ch{i}_"+name])
        lead = "R"+str(k[3]) if i==1 else ("A" if k[2]=="back_arm" else "L"+str(k[3]))
        stats.append(dict(trial=tag(k),subject=k[0],posture=k[1],pair=k[2],mm=k[3],channel=i,
                     lead=lead,start_s=interval[0],end_s=interval[1],interpretation=trial["selection"],
                     matched=int(matched(k)),timing_ecg=r["timing_emg"],timing_pass=r["timing_pass_cycles"],
                     channel_pass=c["n_accepted_cycles"],common=n,base=trial["base"],pulse=trial["pulse"],
                     median_ohm=z,shift_minus_ohm=change[0],shift_plus_ohm=change[1],shift_abs_ohm=shift,
                     even_odd_half_mohm=1000*alt,raw_ptp_mohm=np.ptp(raw)*1000,q25_mohm=lo,
                     median_ptp_mohm=median,q75_mohm=hi,filter_min=low,filter_max=high,
                     filter_change_pct=100*max(abs(v-1) for v in ratios) if ratios else None,
                     valid_filtered=int(np.isfinite(filt[a:b]).sum()),flags=trial["flags"]))
        traces[f"bei{i}_ohm"] = raw
        traces[f"bei{i}_centred_mohm"] = 1000*(raw-z)
        traces[f"bei{i}_pulse_mohm"] = filt[a:b]
    segments = [dict(trial=tag(k),start_s=v["start_s"],end_s=v["end_s"],
                     common=int(v["paired_accepted"]),timing="|".join(v["timing_reasons"]),
                     ch1="|".join(v["channels"]["1"]["reasons"]),ch2="|".join(v["channels"]["2"]["reasons"]))
                for v in qc["cycles"] if a<=v["start_index"]<v["end_index"]<=b]
    return stats,traces,phase,segments


def write_curves(k,traces,phase):
    dest = OUT/"curves"
    dest.mkdir(exist_ok=True)
    with (dest/(tag(k)+".csv")).open("w",encoding="utf-8",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(traces)
        for r in zip(*traces.values(),strict=True):
            w.writerow(["" if not np.isfinite(v) else v for v in r])
    if phase:
        with (dest/(tag(k)+"_phase.csv")).open("w",encoding="utf-8",newline="") as f:
            w = csv.writer(f,lineterminator="\n")
            w.writerow(["phase_pct"]+[f"bei{i}_{col}_mohm" for i in [1,2] for col in ("p25","median","p75")])
            w.writerows(zip(np.arange(201)/2,*phase["1"],*phase["2"],strict=True))


def process(full=False):
    OUT.mkdir(exist_ok=True)
    archive,hashes = prepare_archive(full)
    bins,sessions,assignments,ecg,windows,levels,m = metadata()
    registry,stats,cycles = [],[],[]
    for k,data in iter_exports(archive):
        d,e = sessions[k],assignments[k]
        linked(k,bins[k],d,e,ecg,hashes[k],data)
        interval,grade = windows[k]
        check(grade==d["selection"] and bool(interval)==(k in levels),"availability")
        registry.append(dict(trial=tag(k),date=DATE,subject=k[0],posture=k[1],pair=k[2],mm=k[3],
                    device="Scorpion",frequency_hz=100000,sample_hz=FS,samples=len(data),
                    txt_sha=hashes[k],start_bin=bins[k]["start_data_index"],stop_bin=bins[k]["end_data_index_exclusive"],
                    bei1=d["bei1"],bei2=d["bei2"],evidence=e["evidence_code"],window=grade,
                    start_s=d["start_s"],end_s=d["stop_s"],pulse=d["pulse"],cycles=d["cycles"],
                    whole_cycles=d["whole_cycles"],matched=int(matched(k)),flags=d["flags"]))
        if interval:
            summary,traces,phase,segments = summarise(k,data,interval,d,levels[k],m)
            stats.extend(summary)
            cycles.extend(segments)
            write_curves(k,traces,phase)
    check(len(registry)==25 and len(stats)==46 and sum(r["matched"] for r in registry)==8,"coverage")
    write(OUT/"registry.csv",registry)
    write(OUT/"signals.csv",stats)
    write(OUT/"cycles.csv",cycles)
    print("TXT",len(registry),"windows",len(stats)//2,"paired summaries",sum(r["pulse"]=="candidate" for r in registry))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify-bin",action="store_true")
    process(cli.parse_args().verify_bin)
