"""Только чтение. Сопоставление прерванной попытки с уже принятым повтором."""
from pathlib import Path
import numpy as np
from probe import FIELD, LEDGER, QUEUE, approved, digest, read


def compare():
    unit = read(LEDGER/"queue.json", QUEUE)["units"][183]
    gid, = [g for g in unit["jobs"] if len(list((FIELD/"_jobs"/g).glob("*/bundle.json"))) > 1]
    ref = approved(183, gid, unit)
    failed, = [p for p in ref.parent.parent.glob("*/bundle.json")
               if len(list(p.parent.glob("*/response.json"))) == 3]
    a, b = read(failed), read(ref)
    if any(a[k] != b[k] for k in ("code", "core", "driver", "driver6", "approved_sha", "version")):
        raise ValueError("configuration")
    times = []
    for path in (failed, ref):
        lines = path.with_name("console.log").read_text(errors="ignore").splitlines()
        data = [s for s in lines if s.startswith("VII ")]
        print(next(s for s in lines if s.startswith("GPU ")), data)
        times.append(np.diff([0.] + [float(s.split()[3][:-1]) for s in data]))
    print("seconds per part", times)
    identical = 0
    rows = []
    for ja, jb in zip(a["jobs"][:3], b["jobs"][:3], strict=True):
        p, q = Path(ja["file"]), Path(jb["file"])
        if ja["sha"] != jb["sha"] or read(p, ja["sha"]) != read(q, jb["sha"]):
            raise ValueError("inputs")
        x, y = [read(i.with_name("response.json")) for i in (p, q)]
        identical += int(digest(p.with_name("response.json")) == digest(q.with_name("response.json")))
        for obj in (x, y):
            if obj["input_sha"] != ja["sha"] or obj["group_sha"] != a["code"] or obj["id"] != x["id"]:
                raise ValueError("response")
        delta = np.asarray(x["rows"][1]["T"]) - np.asarray(y["rows"][1]["T"])
        for r, s in zip(x["rows"], y["rows"], strict=True):
            if r["key"] != s["key"] or r["volume_ml"] != s["volume_ml"]:
                raise ValueError("state")
            err = np.asarray(r["T"]) - np.asarray(s["T"])
            qc = r["qc"]
            rows.append([np.max(abs(err)), np.max(abs(err-delta)), qc["system_relative_residual"],
                         qc["reciprocity_ohm"], qc["identity"]])
    values = np.asarray(rows)
    if not np.isfinite(values).all() or np.max(abs(values)) >= 1.e-7:
        raise ValueError("mismatch")
    print("identical files", identical)
    print("rows, max |T| error, delta error, residual, reciprocity, identity", len(rows), values.max(axis=0))


if __name__ == "__main__":
    compare()
