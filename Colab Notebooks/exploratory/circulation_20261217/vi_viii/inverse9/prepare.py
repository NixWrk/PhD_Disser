"""IX. Запуск численной проверки и сопоставления с фактическими фазами."""
import argparse
import csv
import gzip
import json
import os
import re
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from . import evaluate as ev, source as src
    from .intervals import require
else:
    import evaluate as ev
    import source as src
    from intervals import require

PRIVATE = src.HERE/"private"


def folder(name, create=False):
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", name), "имя запуска")
    dest = PRIVATE/name
    require(PRIVATE.resolve().parent == src.HERE and dest.resolve().parent == PRIVATE,
            "каталог результата")
    if create:
        dest.mkdir(exist_ok=False, parents=True)
    return dest


def save(path, data):
    with path.open("x", encoding="utf-8", newline="") as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


class Report:
    """Запись построчно. В памяти только суммы и данные текущего сопоставления."""
    def __init__(self, path, stack):
        self.path, self.stack = path, stack
        self.files = {}
        self.counts = Counter()
        self.totals = defaultdict(Counter)

    def put(self, name, row):
        if name not in self.files:
            stream = self.stack.enter_context(gzip.open(self.path/name, "xt", encoding="utf-8",
                                                        newline="", compresslevel=1))
            self.files[name] = csv.DictWriter(stream, fieldnames=list(row))
            self.files[name].writeheader()
        self.files[name].writerow({k: json.dumps(v, separators=(",", ":"), allow_nan=False)
                                   if isinstance(v, tuple) else v for k, v in row.items()})
        self.counts[name] += 1

    def trial(self, packet, test, model_key, axis, step, y, predictions, truth, actual, pair=""):
        for opened, result, hidden in ev.compare(predictions, y, truth, actual):
            if test == "self":
                require(result["covered"] and result["actual_covered"]
                        and all(t["compatible"] for t in hidden), "ошибка контроля на узлах")
            i = self.counts["cases.csv.gz"]+1
            base = dict(case=i, test=test, batch_id=packet.key, model_id=model_key,
                        opened="+".join(opened), axis=axis, step=step, pair=pair,
                        observed_mohm=tuple(y[k] for k in opened))
            self.put("cases.csv.gz", dict(**base, **result))
            for t in hidden:
                self.put("hidden.csv.gz", dict(case=i, **t))
            n, m = len(packet.leads), len(opened)
            groups = ["all", f"{m}of{n}", packet.meta["subject"]]
            if n == m:
                groups.append("full")
            if test == "stress":
                groups.append(axis)
            if pair:
                groups.append(axis)
                groups.append("outside" if result["outside"] else "inside")
            for tag in groups:
                ev.count_result(self.totals[test, packet.meta["role"], tag], result, hidden)

    def summary(self):
        return {"/".join(key): ev.summarize(v) for key, v in self.totals.items()}


def run_vii(report, packets):
    partners = src.repeats(packets)
    for packet in packets.values():
        for trial in ev.experiments(packet, partners[packet.key]):
            report.trial(packet, *trial)
    subsets = sum(2**len(p.leads)-1 for p in packets.values())
    withheld = sum(len(p.leads)*(2**(len(p.leads)-1)-1) for p in packets.values())
    require(report.counts["cases.csv.gz"] == subsets*75
            and report.counts["hidden.csv.gz"] == withheld*75, "объём проверки")
    return dict(subsets=subsets, hidden_per_state=withheld,
                per_packet=dict(self=15, fixed=15, free=15, omit=6, stress=24))


def verify(path):
    doc = json.loads((path/"receipt.json").read_bytes())
    for name, digest in doc["outputs"].items():
        require(Path(name).name == name, "имя результата")
        src.checked(path/name, digest)
    for name, n in doc["counts"].items():
        with gzip.open(path/name, "rt", encoding="utf-8") as f:
            require(sum(1 for _ in f) == n+1, "число строк результата")
    print("Сверены SHA-256 и число строк", doc["counts"])


def run(args):
    if args.command == "verify":
        return verify(folder(args.name))
    packets, inputs = src.accepted()
    if args.command == "check":
        src.repeats(packets)
        print("Принято", len(packets), "пакетов. Расчётных наборов каналов",
              sum(2**len(p.leads)-1 for p in packets.values()))
        return
    code = {p.name: src.sha(p) for p in src.HERE.glob("*.py")}
    out = folder(args.name, create=True)
    with ExitStack() as stack:
        report = Report(out, stack)
        for packet in packets.values():
            report.put("packets.csv.gz", dict(**packet.meta, leads="+".join(packet.leads)))
        if args.command == "vii":
            detail = run_vii(report, packets)
        else:
            if __package__:
                from . import phases
            else:
                import phases
            detail = phases.run(report, packets, args)
    summary = report.summary()
    save(out/"summary.json", summary)
    require(all(src.sha(src.HERE/f) == h for f, h in code.items()), "версия программы изменилась")
    outputs = {p.name: src.sha(p) for p in out.iterdir() if p.is_file()}
    save(out/"receipt.json", dict(status=src.STATUS, device="Scorpion", frequency_hz=100000,
                                  tolerance_mohm=ev.TAU, program=code, python=sys.version,
                                  command=args.command, inputs=inputs, detail=detail,
                                  counts=report.counts, outputs=outputs))
    verify(out)
    for key, c in sorted(summary.items()):
        if key.endswith("/main/all"):
            print(key, "покрытие", c["covered"], "/", c["total"], "отказы", c["empty"],
                  "несвязные множества", c["disconnected"])


def main():
    for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    if sys.platform == "win32":
        import ctypes
        # Низкий приоритет только у процесса IX.
        k = ctypes.windll.kernel32
        require(k.SetPriorityClass(ctypes.c_void_p(-1), 0x40), "приоритет процесса")
        # Отдельный объект задания ограничивает только этот процесс, без изменения очереди.
        from ctypes import c_uint32, c_uint64, c_size_t, c_void_p
        class Limits(ctypes.Structure):
            _fields_ = [("times", c_uint64*2), ("flags", c_uint32),
                        ("working_set", c_size_t*2), ("count", c_uint32),
                        ("affinity", c_size_t), ("priority", c_uint32*2),
                        ("io", c_uint64*6), ("process_memory", c_size_t),
                        ("other_memory", c_size_t*3)]
        limits = Limits(flags=0x100, process_memory=160*1024**2)
        k.CreateJobObjectW.restype = c_void_p
        job = c_void_p(k.CreateJobObjectW(None, None))
        require(job and k.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
                and k.AssignProcessToJobObject(job, c_void_p(-1)), "ограничение памяти")
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("check", help="сверить исходную приёмку")
    for mode in ("vii", "inventory", "preflight", "phases", "verify"):
        sub = subs.add_parser(mode)
        sub.add_argument("name", help="имя каталога внутри private")
        if mode == "preflight":
            sub.add_argument("--stage", choices=("real", "final"), default="real")
            sub.add_argument("--domain", choices=("expanded", "strict"), default="expanded")
        if mode == "phases":
            sub.add_argument("run", help="имя выдачи field7 и weekend")
            sub.add_argument("--queue-sha", help="ожидаемый SHA-256 описи очереди")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
