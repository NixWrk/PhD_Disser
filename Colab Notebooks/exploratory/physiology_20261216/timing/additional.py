"""Остальные записи 05.10 и отведения 19.11, для которых не прошла пара."""
import numpy as np
from recordings import (OUT,HERE,SC,check,oct5,november,filter_bei,read,sha,write,
                        dump,pulse,november_ecg)
from measure import phase,quant,repeat,summaries,compact,one_match,features
from lateral_pilot import candidate_windows


def summarize(row,y,pairs,fs,results,cycles):
    if len(pairs)<5:
        return
    step = 1000/fs
    f = features(y,pairs)
    r,rms = repeat(phase(y,pairs)[:,:-1])
    mag = np.array([v["ptp_mohm"] for v in f])
    t1 = np.array([v["tmin_ms"]*step for v in f])
    t2 = np.array([v["tmax_ms"]*step for v in f])
    results.append(dict(**row,n=len(f),**summaries(mag,"ptp_mohm"),**summaries(t1,"tmin_ms"),
                        **summaries(t2,"tmax_ms"),edge_n=sum(v["edge"] for v in f),
                        loo_r_med=np.median(r),loo_rmse_med_mohm=np.median(rms)))
    for i,(a,b) in enumerate(pairs):
        cycles.append(dict(**row,beat=i+1,start=a,stop=b,tmin_ms=t1[i],tmax_ms=t2[i],
                           ptp_mohm=mag[i],loo_r=r[i],loo_rmse_mohm=rms[i]))


def extra_october(audit,summary,cycles,coverage):
    src = oct5.DATA
    ann = src/"annotations/scorpion_review/annotations_candidates.local.json"
    old = src/"derived/scorpion_review/summary.local.json"
    inv = read(src/"metadata/inventory.local.json")
    check((inv["instrument"],inv["experiment_date"],inv["instrument_excitation_hz"])==
          ("Scorpion v2","2026-10-05",100000),"05.10 instrument")
    review = read(old)
    check(review["code_sha256"]==sha(SC/"scorpion_qc.py"),"old ECG")
    rates = read(src/inv["binary_review"]["working_rates_relative_to_experiment"])["records"]
    audit.update(annotations=sha(ann),review=sha(old),code=sha(HERE/"additional.py"),files={},binary={})
    annotations = read(ann)["records"]
    keys = [v for v in rates if v["record_id"][-3:] not in oct5.IDS]
    check(len(keys)==12,"05.10 inventory")
    for rate in keys:
        rid = rate["record_id"]
        key = rid[-3:]
        def get(records):
            row, = [v for v in records if v["record_id"]==rid and v["fs_hz_scenario"]==fs]
            return row
        fs = rate["working_sample_rate_hz"]
        spec,labels = get(review["records"]),get(annotations)
        data = oct5.one(inv["files"],rid)
        path = src/data["raw_relative_path"]
        check(sha(path)==data["sha256"]==spec["source_sha256"]==labels["source_sha256"]==
              rate["txt_sha256"],"05.10 source hash")
        roles = oct5.protocol.channel_assignment(rid)
        names = roles["physical_channel_roles"]
        j = spec["selected_ecg_channel_candidate"]
        limits = candidate_windows(labels["breathing"],fs,spec["rows"]).get("inhale")
        base = dict(trial="U2_"+key,bei1=names["1"],bei2=names["2"],
                    arms=roles["ttrkg"]["variant"] if roles.get("ttrkg") else None,
                    assigned=roles["status"].startswith("author_confirmed"))
        audit["files"][key] = dict(sha=data["sha256"], n=spec["rows"],bounds=limits)
        link = rate.get("bin_match")
        if not link:
            check(key in ("001","002"),"missing binary")
            status = "missing_clock" if limits else "missing_clock_and_window"
            coverage.append(dict(**base,fs=None,ecg=None,full=None,used=None,status=status,flags=""))
            continue
        period = rate["sample_period_word_at_offset_2"]
        state, = link["settings_states_in_record"]
        check(period==state["control"]["u16_at_2"] and period*fs==1_000_000 and
              fs==(400 if key in ("005","006") else 1000) and
              link["matched_rows"]==spec["rows"]==state["data_packets"] and
              link["txt_sha256"]==data["sha256"],"period and rows")
        raw = oct5.one(inv["files"],link["bin_id"])
        binary = src/raw["raw_relative_path"]
        bkey = link["bin_id"][-3:]
        if bkey not in audit["binary"]:
            audit["binary"][bkey] = sha(binary)
        check(audit["binary"][bkey]==link["bin_sha256"]==raw["sha256"],"additional BIN")
        info = dict(txt=data["raw_relative_path"],sha256=data["sha256"],rows=spec["rows"],
                    first=link["first_byte_offset"],last=link["last_packet_byte_offset"],
                    control=state["control"]["decoded_hex"])
        x = oct5.fields(info,(0,1,2,3,4))
        for i in [1,2]:
            test = oct5.check_bin(binary,info,x[0],x[i],x[2+i],i)
            audit["files"][key][str(i)] = test
        if not j or not limits:
            coverage.append(dict(**base,fs=fs,ecg=j,full=None,used=None,
                                  status="missing_ecg" if not j else "missing_window",flags=""))
            continue
        j = int(j)
        # Сохраняем номер ЭКГ из прежней проверки. Отбор по двум BEI тот же, что 19.11.
        a,b = limits
        res = pulse.analyze_pulse(np.arange(spec["rows"])/fs,x[j],x[3],x[4],
                interval_s=(a/fs,(b-1)/fs),timebase_status="bin_matched_working",return_cycles=True)
        measured = res["timebase"]["fs_hz"]
        p = np.array(res["ecg"]["r_indices"])
        check(abs(measured-fs)<1e-6 and np.array_equal(p,november_ecg(x[j],measured,(50,100,150))[1]),
              "extra clock or marker")
        pairs = [(v["start_index"],v["end_index"]) for v in res["cycles"] if v["paired_accepted"]]
        full = int(sum((p[:-1]>=a)&(p[1:]<b)))
        coverage.append(dict(**base,fs=fs,ecg=j,full=full,used=len(pairs),
                       status="descriptive" if len(pairs)>=5 else "insufficient",
                       flags="|".join(res["qc"]["warnings"])))
        other = november_ecg(x[3-j],measured,(50,100,150))[1]
        for i in (1,2):
            row = dict(trial=base["trial"],mode="extra_pair",bei=i,lead=names[str(i)],fs=fs,ecg=j)
            additional(row,pairs,x[i+2],measured,other,summary,cycles)


def additional(row,pairs,z,measured,other,summary,cycles):
    markers = sorted(set(np.ravel(pairs).astype(int)))
    fs = row["fs"]
    matched = [(t,one_match(t,other,round(.08*fs))) for t in markers]
    offsets = [abs(b-a)*1000/fs for a,b in matched if b is not None]
    row = dict(**row,markers=len(markers),matched=len(offsets),max_second_ms=max(offsets,default=None))
    y = filter_bei(z,measured,"main",True)
    summarize(row,y,pairs,fs,summary,cycles)


def extra_november(summary,cycles):
    for trial,d in november({}):
        if not d or len(d["pairs"])>=5:
            continue
        for i in (1,2):
            r = d["prior"]
            pairs = d["single"][i]
            check(int(r[f"ch{i}_individually_accepted_cycles"])==len(pairs),"individual count")
            if len(pairs)<5:
                continue
            row = dict(trial=trial["trial"],mode="single_only",bei=i,lead=trial[f"bei{i}"],fs=1000,ecg=d["j"])
            additional(row,pairs,d["z"][:,i-1],d["fs"],d["other"],summary,cycles)
            check(abs(summary[-1]["ptp_mohm_med"]-float(r[f"ch{i}_individual_pulse_ptp_median_mohm"]))<5.1e-7,
                  "individual amplitude")


def run():
    audit,summary,cycles,coverage = {},[],[],[]
    extra_october(audit,summary,cycles,coverage)
    extra_november(summary,cycles)
    write(HERE/"extra_coverage.csv",coverage)
    write(HERE/"extra.csv",compact(summary))
    write(OUT/"extra_cycles.csv",compact(cycles))
    dump(OUT/"extra_audit.json",dict(**audit,results={p.name:sha(p) for p in
           (HERE/"extra_coverage.csv",HERE/"extra.csv",OUT/"extra_cycles.csv")}))
    print(len(summary),"channels,",len(cycles),"channel cycles")


if __name__=="__main__":
    run()
