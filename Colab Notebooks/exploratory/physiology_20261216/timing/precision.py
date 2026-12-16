"""Сопоставление эмпирического разброса приращений с пробными допусками."""
import numpy as np
from recordings import HERE, OUT, check, table, write, read, sha

TEST = (1, 5, 10, 20, 40)


def verify_inputs():
    manifest = read(OUT/"audit.json")
    for name,val in manifest["files"].items():
        root = HERE if name in ("summary.csv","coverage.csv","paired.csv") else OUT
        check((root/name).is_file() and sha(root/name)==val, "stale table or signal")
    return manifest


def paired_stats(errors):
    """Проверка обоих каналов одновременно для конкретного цикла и перехода."""
    check(errors.ndim==3 and errors.shape[:2]==(2,10) and errors.shape[-1]>=5 and
          np.isfinite(errors).all() and (errors>=0).all(), "unpaired cycle matrix")
    both = errors.max(axis=0)
    return dict(n=both.shape[1],comparisons=both.size,
                **{f"within_{k}":int(np.sum(both<=k)) for k in TEST},
                **{f"cycles_all_{k}":int(np.sum(np.max(both,axis=0)<=k)) for k in TEST},
                maximum_mohm=round(float(both.max()),6))


def run():
    verify_inputs()
    details = table(OUT/"increments.csv")
    pairs = table(HERE/"paired.csv")
    rows = []
    for trial in pairs:
        key = trial["trial"]
        data = [v for v in details if v["trial"]==key]
        tags = sorted(set((v["rr"],v["start_pct"],v["stop_pct"]) for v in data))
        errors = np.full((2,len(tags),int(trial["n"])),np.nan)
        for v in data:
            ind = (int(v["bei"])-1, tags.index((v["rr"],v["start_pct"],v["stop_pct"])),int(v["beat"])-1)
            check(np.isnan(errors[ind]), "duplicate")
            errors[ind] = float(v["loo_abs_mohm"])
        rows.append(dict(trial=key,**paired_stats(errors)))
    write(HERE/"tolerance.csv",rows)
    for r in rows:
        if r["trial"].startswith("U1_") and r["trial"].endswith(("_back_arm_100","_back_arm_200")):
            print(r["trial"],r["comparisons"],*[r[f"within_{v}"] for v in TEST],r["maximum_mohm"])


if __name__=="__main__":
    run()
