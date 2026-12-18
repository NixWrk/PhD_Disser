"""Два независимых запуска IX. Сначала фиксируют прогнозы, затем открывают эталоны."""
import argparse
import gzip
import json
import re
import sys
from contextlib import ExitStack
from pathlib import Path

from inverse9 import intervals as iv, evaluate as ev, source as src, prepare as io, phases as ph
from inverse9.intervals import require
from . import accepted, blind

HERE = Path(__file__).resolve().parent
PRED = "predictions.jsonl.gz"


def versions():
    files = [Path(m.__file__).resolve() for m in (iv, ev, src, io, ph, ph.catalog, ph.geometry,
             ph.field, ph.contrast, ph.check7, accepted, blind)] + [HERE / "run.py"]
    return {f.relative_to(src.BASE).as_posix(): src.sha(f) for f in files}


def folder(name):
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", name), "name")
    path = HERE / "private" / name
    require(path.resolve() == path, "output_path")
    return path


def freeze(path, intake):
    code = versions()
    path.mkdir(parents=True, exist_ok=False)
    count = 0
    with gzip.open(path / PRED, "xt", encoding="utf-8", compresslevel=1) as out:
        for unit, packet, series in intake:
            fields = blind.models(packet)
            for pair, y in blind.observations(packet, series):
                for mode in blind.MODES:
                    key = blind.trial_key(unit, packet.meta, pair, mode)
                    data = blind.encode(blind.predict(fields[mode], y))
                    out.write(json.dumps([key, data], separators=(",", ":"), allow_nan=False) + "\n")
                    count += len(data)
    require(count and code == versions(), "freeze_incomplete")
    lock = dict(status=src.STATUS, device="Scorpion", frequency_hz=100000,
                tolerance_mohm=ev.TAU, program=code, python=sys.version, inputs=intake.proof,
                predictions=src.sha(path / PRED), cases=count)
    io.save(path / "lock.json", lock)
    return src.sha(path / "lock.json")


def score(path, digest, reader=accepted.Intake):
    lock = src.read(path / "lock.json", digest)
    require(lock["program"] == versions() and lock["status"] == src.STATUS
            and lock["device"] == "Scorpion" and lock["frequency_hz"] == 100000
            and lock["tolerance_mohm"] == ev.TAU, "protocol_changed")
    pred = src.checked(path / PRED, lock["predictions"])
    origin = lock["inputs"]
    options = {"retry9": True} if origin.get("retry9") else {}
    intake = reader(origin["run"], origin["queue"], **options)
    require(intake.proof == origin, "input_changed")
    out = path / "scores"
    require(out.resolve() == out, "score_path")
    out.mkdir(exist_ok=False)
    with ExitStack() as stack:
        report = io.Report(out, stack)
        stream = stack.enter_context(gzip.open(pred, "rt", encoding="utf-8"))
        rows = map(json.loads, stream)
        for unit, packet, series in intake:
            blind.compare(report, packet, unit, series, intake.refs[packet.meta["anchor"]], rows)
        require(next(rows, None) is None and report.counts["cases.csv.gz"] == lock["cases"],
                "incomplete_score")
    src.checked(pred, lock["predictions"])
    src.checked(path / "lock.json", digest)
    require(lock["program"] == versions(), "code_changed")
    outputs = {k: src.sha(out / k) for k in report.counts}
    io.save(out / "receipt.json", dict(status=src.STATUS, lock=digest, counts=report.counts,
                                       outputs=outputs, python=sys.version))
    io.verify(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    first = subs.add_parser("freeze")
    first.add_argument("name")
    first.add_argument("run")
    first.add_argument("--queue-sha", required=True)
    first.add_argument("--retry9", action="store_true", help="включить принятый пересчёт VII")
    second = subs.add_parser("score")
    second.add_argument("name")
    second.add_argument("--lock-sha", required=True)
    args = parser.parse_args()
    path = folder(args.name)
    if args.action == "freeze":
        inputs = accepted.Intake(args.run, args.queue_sha, retry9=args.retry9)
        print("SHA-256 lock.json", freeze(path, inputs))
        print("Группы", inputs.proof["counts"])
    else:
        score(path, args.lock_sha)


if __name__ == "__main__":
    main()
