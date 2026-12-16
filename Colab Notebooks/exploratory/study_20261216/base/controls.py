"""Independent whole records. No transfer of geometry or tissue parameters."""
from functools import lru_cache
import numpy as np
from readings import NB, LABELS, check, decoder, index, packet_span, read, sha

MATCHES = {"05": "88f0299555aee74829c508912679f80d01f38bc582ed66c00c4d43842b293670",
           "22": "bbd1c8a47f1c30a03aadeafffb092b622a2106b5764d0b1154bc9d136f050735"}


@lru_cache(maxsize=4)
def verified_bin(file, digest):
    check(sha(file)==digest, "control BIN")
    return file


def control_record(root, files, links, rid, flags=None):
    r = files[rid,]
    m = links[rid,]
    txt = root/r["raw_relative_path"]
    check(sha(txt)==r["sha256"]==m["txt_sha256"] and r["signal_input_candidate"], "control TXT")
    b = files[m["bin_id"],]
    check(b["sha256"]==m["bin_sha256"],"control bin id")
    binary = verified_bin(root/b["raw_relative_path"],b["sha256"])
    state, = m["settings_states_in_record"]
    n = m["matched_rows"]
    check(m["counter_equal_all_rows"] and n==m["end_data_index_exclusive"]-m["start_data_index"]
          and state["data_packets"]==n and bytes.fromhex(state["control"]["decoded_hex"]).hex()
          ==decoder.SETTINGS_HEX, "control settings")
    lo, hi = m["first_byte_offset"], m["last_packet_byte_offset"]
    with binary.open("rb") as f:
        f.seek(lo-1)
        return packet_span(f.read(hi-lo+40),txt.read_bytes(),lo,hi,n,flags=flags)


def controls():
    roots = NB.parent/"Experiments"
    tags = read(LABELS/"labels.json")["input_hashes"]
    inv5, = [f for f in roots.glob("*/metadata/inventory.local.json")
             if sha(f)==tags[r"metadata\inventory.local.json"]]
    result = []
    for day, path in (("05",inv5),("22",roots/"scorpion_20261022/metadata/inventory.local.json")):
        root = path.parents[1]
        inv = read(path)
        matches = root/"derived/scorpion_bin_review/txt_binary_matches.local.json"
        check(sha(matches)==MATCHES[day],"control matches")
        files = index(inv["files"],"record_id")
        links = index(read(matches)["matches"],"record_id")
        if day=="05":
            check(inv["instrument"]=="Scorpion v2" and inv["instrument_excitation_hz"]==100000
                  and inv["experiment_date"]=="2026-10-05","control scope")
            labels = root/"annotations/scorpion_review/annotations_candidates.local.json"
            check(sha(labels)=="b23610a3c1d01600f4f26edc8f183f7c545f42ac6c249d428af3d11c62d945d4","labels")
            annotations = {r["record_id"]:r for r in read(labels)["records"]
                           if r["fs_hz_scenario"] == 1000}
            ids = sorted(r for r in annotations if r[-3:] in {"007","008","009","010","018"})
            check(len(ids)==5, "arm controls")
        else:
            report = root/"derived/exploratory/session_3340/summary.local.json"
            check(sha(report)=="effd3bd5f30b6b0709db27d1f44501b497f9ae4927a9d12f6696e0e3749e4820",
                  "session summary")
            q = read(report)
            check(inv["session_date_from_directory"]=="2026-10-22" and
                  inv["probing_frequency_hz_in_headers"]==100000 and
                  q["inventory_sha256"]==sha(path) and
                  q["producer_sha256"]==sha(NB/"scorpion_v2/session_20261022.py") and
                  q["annotations_sha256"]==sha(root/"annotations/session_1140/candidate_annotations.local.json"),
                  "22 Oct")
            # Two documented versions. Never substitute one digest for the other.
            check(q["matches_sha256"]=="5ed7723f73421e92497a605da237bcb9aa25c8a20f1fb652fbbaa8cb5790d119"
                  and sha(matches)!=q["matches_sha256"], "review changed October linkage")
            # U1 is the only subject with the documented reciprocity record 008.
            reciprocal, = [r for r, in links if r.endswith("-008")]
            ids = [reciprocal[:-3]+k for k in ("004","007","008")]
        for rid in ids:
            name = rid[-3:]
            flags = [] if day=="22" and name=="004" else None
            text,z,err,ctrl = control_record(root,files,links,rid,flags)
            if flags:
                switches = transitions(text,flags[0])
            if day=="05":
                label = annotations[rid]
                check(label["source_sha256"]==files[rid,]["sha256"],"interval source")
                # 018 uses the later author assignment, arm only, no second geometry.
                ch = 1 if name=="018" else 2
                if ch==2:
                    check(label["physical_channel_roles"]["2"]=="ttrkg","arm channel")
                left, middle, right = label["breathing"]["boundary_uncertainty_ranges_samples"]
                intervals = [("inhale",left[1]+2000,middle[0]-2000),
                             ("exhale",right[1]+2000,len(text)-5000)]
                channels = [(ch,"A1")]
            else:
                r, = [s for s in q["records"] if s["record_id"]==rid]
                check(r["physical_channel_roles"]=={"ttrkg":1,"lateral":2}
                      and r["source_sha256"]==files[rid,]["sha256"],"U1 roles")
                if name=="004":
                    states = [s for s in q["switching"] if s["record_id"]==rid]
                    intervals = [("both",5000,13000),("ttrkg_only",24000,41000),
                                 ("both",55000,62000),("lateral_only",77000,100000),
                                 ("both",112000,116000)]
                    check(intervals==[(s["state"],int(s["start_s"]*1000),int(s["end_s"]*1000))
                                      for s in states], "switch windows")
                    channels = [(1,"A2"),(2,"side140")]
                else:
                    intervals = [("inhale",24000 if name=="007" else 22000,31000),
                                 ("exhale",55000 if name=="007" else 57000,len(text)-5000)]
                    check(intervals==[(k,*r["windows"][k]) for k in ("inhale","exhale")],
                          "reciprocity windows")
                    channels = [(1,"A1" if name=="007" else "A1_reverse"),(2,"side60")]
            for state,a,b in intervals:
                check(0<=a<b<=len(text),"control interval")
                if flags:
                    code = {"both":0,"ttrkg_only":2,"lateral_only":1}[state]
                    check(np.all(flags[0][a:b]==code),"state marker")
                for ch,lead in channels:
                    if state==("ttrkg_only" if ch==2 else "lateral_only"):
                        continue
                    v = text[a:b,ch+2]
                    y = np.median(v)
                    check(abs(y-np.median(z[a:b,ch-1]))<5.01e-7,"control median")
                    if day=="22":
                        role = "ttrkg" if ch==1 else "lateral"
                        if name=="004":
                            expected, = [s[role+"_median_ohm"] for s in states if s["start_s"]==a/1000]
                        else:
                            expected, = [s["baseline_ohm"] for s in q["levels"] if s["record_id"]==rid
                                         and s["state"]==state and s["role"]==role]
                        check(abs(y-expected)<1e-6,"published control")
                    result.append(dict(subject="U1" if day=="22" else "U2",date=f"2026-10-{day}",
                                       record=name,lead=lead,ch=ch,samples=len(text),state=state,
                                       start_s=a/1000,stop_s=b/1000,BEI=y,
                                       q05=np.quantile(v,.05),q95=np.quantile(v,.95),
                                       BPH_deg=np.median(text[a:b,ch+4]),CE=np.median(text[a:b,ch+6]),
                                       CPH_deg=np.median(text[a:b,ch+8]),max_BEI=max(err[3:5]),
                                       max_BPH=max(err[5:7])))
    check(len(result)==26,"control coverage")
    return result,switches


def transitions(text, state):
    check(np.array_equal(np.bincount(state),[42720,41422,33683]),"switch status counts")
    edges = np.r_[0,np.flatnonzero(np.diff(state)!=0)+1,len(state)]
    spans = [(a,b,int(state[a])) for a,b in zip(edges,edges[1:]) if b-a>=1000]
    check([k for a,b,k in spans]==[0,2,0,1,0],"switch sequence")
    rows = []
    for (a,b,i),(c,d,j) in zip(spans,spans[1:]):
        check(0<=c-b<=100 and min(b-a,d-c)>=7000,"transition margin")
        # Only the still connected channel is physically interpretable.
        ch = 3-max(i,j)
        for width in (1000,2000,5000):
            before = text[b-width-1000:b-1000]
            after = text[c+1000:c+width+1000]
            def median(values, start):
                return np.median(values[:,start+ch])
            def delta(start):
                return median(after,start)-median(before,start)
            rows.append(dict(start_s=b/1000,stop_s=c/1000,code_before=i,code_after=j,
                             connected_ch=ch,width_s=width/1000,BEI_before=median(before,2),
                             BEI_after=median(after,2),d_BEI=delta(2),d_BPH_deg=delta(4),
                             d_CE=delta(6)))
    return rows
