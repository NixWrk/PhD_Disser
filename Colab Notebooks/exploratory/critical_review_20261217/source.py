"""Inputs for the post hoc audit. No solver entry points, no CT files."""
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CT = HERE.parent/"hidden_ct_20261215"
IV = "3f913269fcf41f5cebe67b79f947c5beafd50283e7f3b13e09acfab99b6b7e03"
V = "e27f7fd0fb3b51a25fcd31e54f5b82af7b05c8af92aef026b12ceee630664d77"
FIELD = "91ea3713aa10fb51abb73d933a989e8cd05757e341e481e8bcb5a54ce6fe4a26"
DIRECT = CT/"motion_series/electric/private/runs"/IV
PRIVATE = CT/"inverse_series/electric/private"
CONTROL = PRIVATE/"controller"/V
FIELDS = PRIVATE/"runs"/FIELD
REFERENCE = CT/"run/transitions.csv"
STAGES = CT/"inverse_series/stages.csv"
KEY = ["rr", "start", "stop"]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def verify(path, expected):
    with path.open("rb") as f:
        check(hashlib.file_digest(f,"sha256").hexdigest()==expected,path.name)
    return path


def reference():
    file = verify(REFERENCE,"bfe1f024c5b718cabe46d90e6534504b1a5848e0d41c252d5250858c3a581296")
    data = pd.read_csv(file)
    check(not data.duplicated(KEY).any() and data.groupby("rr").size().to_dict()=={1:8,2:2},"transitions")
    return data


def write(name, df):
    df.to_csv(HERE/name,index=False,float_format="%.11g",lineterminator="\n")


def save(name, table):
    write(name,pd.DataFrame(table))


def inverse_root():
    check(read(CONTROL/"checkpoint.json")["stage"]=="complete","controller")
    info = read(CONTROL/"complete.json")
    check(info["iv"]==IV and info["fields"]==FIELD and info["count"]==107360,"wrong run")
    inv = PRIVATE/"inverse"/info["inverse"]
    verify(CONTROL/"plan.json",V)
    verify(FIELDS/"plan.json",FIELD)
    verify(inv/"plan.json",info["inverse"])
    verify(inv/"complete.json",info["summary"])
    check(read(inv/"verified.json")==info,"summary")
    for name,h in info["diagnostics"].items():
        verify(inv/name,h)
    return inv
