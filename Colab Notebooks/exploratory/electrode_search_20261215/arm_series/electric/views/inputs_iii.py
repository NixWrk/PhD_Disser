"""Read the pinned geometry. Only views/private is writable here."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE/"private"
ROOT = HERE.parents[1]
ES = ROOT.parent
GEOMETRY = HERE.parent/"geometry/private"
PADS = ES/"refinement/pads/private"
MESH = ES/"refinement/mesh/private"
SUBJECTS = ("U1","U2")
SERIES_II = "19e5e2004db3dc5699ba857f61cc6a4f28ca1febcc852b1f9f7c2605e9283d36"
sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLCONFIGDIR"] = str(OUT/"mpl")
sys.path.insert(0,str(ROOT))

import psutil
import arm_data as ad
from arm_data import (series, np, queue, Anatomy, load_archive, FIXED, SIDES, read, require,
                      encode,digest,STATUS,loadmat)
from experiment import pinned, sha
from queue_ctl import write


def room(gib=2):
    require(psutil.virtual_memory().available>(25+gib)*2**30,"25 GiB reserve for series II")


def anatomy(s,archive):
    room()
    require(s in SUBJECTS and len(FIXED)==6 and "shift" not in FIXED,"subject or forms")
    ref = read(PADS/f"{s}_L0/ready.json")
    original = ad.PRIVATE/"support"/(s+"_"+ref["support_sha"]+".mat")
    require(original.is_file() and sha(original)==ref["support_sha"],"original cache")
    # Keep even temporary outputs of series.prepare away from the earlier releases.
    from unittest.mock import patch
    with patch.object(ad,"PRIVATE",OUT/"L0_cache"):
        m = Anatomy(s,*archive)
    require(m.files["support"]["sha"]==sha(original)==ref["support_sha"],"L0 contact matrices")
    return m


def electrodes(s,level):
    d = PADS/f"{s}_L{level}"
    header = read(d/"ready.json")
    codes = [k for k in series.CODES if (s,k)!=("U1","T3")]
    require(header["subject"]==s and header["level"]==level and header["leads"]==codes
            and header["roles"]==series.ROLES==["I+","V+","V−","I−"]
            and header["manifest_sha"]==series.ARCHIVE,"contact identity")
    src = pinned(series.DATA/"manifest_CT.json",series.ARCHIVE)
    name = f"{s}_contacts.json"
    require(header["contacts_sha"]==src["products"][name],"contact source")
    leads = pinned(series.DATA/name,header["contacts_sha"])["leads"]
    data = pinned(d/"geometry.json",header["geometry_sha"])
    for kind in ("pads","support"):
        require(sha(d/(kind+".mat"))==header[kind+"_sha"],"changed MAT")
    a,extra = loadmat(d/"pads.mat"),loadmat(d/"support.mat")
    require(a["zc"].item()==.01 and header["contacts"]==4*len(codes),"contact model")
    records = {}
    for code in codes:
        for i,q in enumerate(leads[code],1):
            tag = f"{code}_{i}"
            local = data["contacts"][tag]
            require(q["role"]==series.ROLES[i-1] and not q["cut"] and q["status"]=="geometry_ok"
                    and local["raw"]==q["raw"] and local["model"]==q["model"],"polarity or centre")
            if code=="A":
                faces = a[f"face{i}"]-1
                nodes = np.unique(faces)
                g = None
            else:
                faces = None
                nodes = extra["nodes"+tag].ravel()-1
                g = extra["mass"+tag]
            records[tag] = (q,nodes,faces,g)
    require(len(records)==header["contacts"],"contact count")
    return records,header
