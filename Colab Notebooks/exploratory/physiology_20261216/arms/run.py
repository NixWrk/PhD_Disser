"""Reproduce the de-identified tables offline from completed series only."""
from sources import save, tracked, read, HERE, check, hashlib
from audit import control
from effects import effects
from controls import match_ii, pad_controls, prior, swap, isolated_i
from linearity import summaries
import anatomy


def process():
    rho,raw,channels = control()
    overview,deltas,parts = effects(channels)
    pads,earlier = prior(rho)
    result = {"overview.csv":overview,"effects.csv":deltas,"sensitivity.csv":parts,
              "linearity.csv":summaries(raw,channels,rho),"matched_II.csv":match_ii(channels,rho),
              "pads.csv":pad_controls(rho)+pads,"prior.csv":earlier,"partner.csv":swap(channels),
              "isolated_I.csv":isolated_i(rho),"contacts.csv":anatomy.table()}
    public = {k:v for k,v in tracked.items() if not k.startswith(("U1/","U2/"))}
    for s in ("U1","U2"):
        keys = sorted(k for k in tracked if k.startswith(s+"/"))
        public[s+"/geometry_bundle"] = hashlib.sha256(
            "".join(tracked[k] for k in keys).encode()).hexdigest()
    result["sources.csv"] = [dict(source=k,sha256=v) for k,v in sorted(public.items())]
    if (HERE/"sources.csv").is_file():
        check(read(HERE/"sources.csv")==result["sources.csv"],"inputs changed since review")
    return result


if __name__=="__main__":
    for name,rows in process().items():
        save(name,rows)
        print(name,len(rows))
