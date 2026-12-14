"""Independent breath-context check only. No imports into run.py."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
from transfer import HERE, RUN, require, table

sys.path.insert(0, str(HERE.parent/"H2"))
import h2

# Original Z volumes, 14 December. No files outside the two allowlists.
TAGS = ("A01", "A02", "A04", "A05", "A06", "A08", "B01", "B02", "B03", "B04")
ARCHIVE_SHA = "4f63d85350680956eb3b1f4ea3c7430b6563337d75dc2f4ca7e6c2482017bd71"


def run(july, sept, check):
    rows, sources = [], {}
    for tag in TAGS:
        first = tag.startswith("A")
        directory = sept if first else july
        path = directory/f"ID_SC_{tag[1:]}_001.eit"
        m, _, meta = h2.read(path,tag)
        raw = path.read_bytes()
        header = raw[:int.from_bytes(raw[4:8], "little")]
        belt = re.search(rb"ElBelt (\w)", header)[1].decode()
        require(belt==("M" if first else "L"),tag)
        sources[tag]=meta
        windows = h2.windows(m,limit=.006)
        total = m.sum(axis=1)
        data = dict(uid="У3" if first else "У1", tag=tag, belt=belt, frames=len(m),
                    notes=int(meta["notes"]), count=len(windows))
        if not windows:
            rows.append(dict(**data, start_s="",stop_s="",change_pct=""))
        for i,j in windows:
            rows.append(dict(**data, start_s=i/20,stop_s=j/20,
                             change_pct=100*(total[i:j].mean()/total[:100].mean()-1)))
    hashes = "".join(sources[t]["sha256"].lower() for t in TAGS)
    require(hashlib.sha256(hashes.encode("ascii")).hexdigest()==ARCHIVE_SHA, "EIT identity")
    RUN.mkdir(parents=True,exist_ok=True)
    (RUN/"breath.local.json").write_text(json.dumps(sources,indent=2,ensure_ascii=False),encoding="utf-8")
    table(HERE/"breath.csv",rows,check)
    print(len(sources),len(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("july",type=Path)
    cli.add_argument("--sept",type=Path,default=RUN.parent/"H2")
    cli.add_argument("--check",action="store_true")
    run(**vars(cli.parse_args()))
