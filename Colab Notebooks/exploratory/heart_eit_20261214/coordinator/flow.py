"""Local queue for the existing H1–H7 conversations. No network or chat API.
Only the coordinating chat records transitions, after inspecting the live turn.
"""
from pathlib import Path
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIVATE = ROOT.parents[1] / ".notebook-runs" / ROOT.name / "coordinator"
ARCHIVE = Path("Z:/01 Project/02 Researches/Кандидатская/Сердце_и_ЭИТ_20261214/Этап_2")
JOBS = json.loads((HERE / "jobs.json").read_text(encoding="utf-8-sig"))
LIMIT = 3
MF = "SHA256SUMS.txt"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return path.read_text(encoding="utf-8-sig")


def manifest(folder):
    """No executable commands in metadata, absolute paths or unlisted returns."""
    source = folder / MF
    require(not source.is_symlink() and not folder.is_symlink(), "linked manifest")
    result = {}
    seen = set()
    for line in read(source).splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        require(m, "bad SHA256SUMS line")
        digest, name = m.groups()
        require(not re.search(r"[:\\\x00-\x1f]", name) and not name.startswith("/")
                and all(part not in ("", ".", "..") and not part.endswith((" ", "."))
                        for part in name.split("/")), "unsafe path")
        require(name.casefold() not in seen | {MF.casefold()}, "duplicate/self entry")
        seen.add(name.casefold())
        file = folder / name
        require(not file.is_symlink() and file.resolve().is_relative_to(folder.resolve())
                and file.is_file() and sha(file) == digest, f"invalid contents: {name}")
        result[name] = digest
    require(result, "empty manifest")
    return result


def receipt(folder, key, pins):
    listed = manifest(folder)
    required = {"PLAN.md", "README.md", "JOURNAL.md", "RESULT.json", JOBS[key]["deliver"]}
    if key == "H2":
        required.add("crosswalk.csv")
    require(required <= listed.keys(), f"missing {sorted(required-listed.keys())}")
    for name in required:
        require(read(folder / name).strip(), f"empty {name}")
        if name.endswith(".csv"):
            with (folder / name).open(encoding="utf-8-sig", newline="") as src:
                rows = csv.DictReader(src)
                require(len(rows.fieldnames or []) > 1 and next(rows, None), f"empty CSV: {name}")
    unlisted = [p for p in folder.rglob("*") if p.is_file() and p.name != MF
                and "__pycache__" not in p.parts and p.relative_to(folder).as_posix() not in listed]
    require(not unlisted, f"unlisted files: {len(unlisted)}")
    meta = json.loads(read(folder / "RESULT.json"))
    require(isinstance(meta, dict) and meta.get("task") == key and meta.get("inputs") == pins,
            "wrong task or upstream versions")
    require(meta.get("verdict") in ("supported", "refuted", "mixed", "indeterminate"), "bad verdict")
    require(isinstance(meta.get("series"), dict) and set(meta["series"]) == {"EIT_JUL_L","EIT_SEP1_M"},
            "missing series")
    checks = meta.get("checks")
    require(isinstance(checks, list) and checks, "missing checks")
    for value in [meta.get(f) for f in ("finding", "limits", "next")] + checks + list(meta["series"].values()):
        require(isinstance(value, str) and value.strip(), "empty report field")
    return sha(folder / MF)


def mirror(folder, target, digest):
    require(sha(folder/MF) == digest == sha(target/MF), "different manifest on archive")
    manifest(target)


class Queue:
    def __init__(self, base=ROOT/"round2", private=PRIVATE, archive=ARCHIVE):
        self.base, self.archive = base, archive
        self.history = private/"events"
        self.data = {k: {} for k in JOBS}
        self.rev = 0
        for file in sorted(self.history.glob("*.json")):
            require(file.stem == f"{self.rev+1:06d}", "event sequence broken")
            event = json.loads(read(file))
            self.data[event["key"]] = event["state"]
            self.rev += 1

    def upstream(self, key):
        return {k: self.data[k]["digest"] for k in JOBS[key]["needs"]}

    def status(self):
        board = {}
        for k, job in JOBS.items():
            state, folder = self.data[k], self.base/k
            mode = state.get("mode", "waiting")
            require(all(n in board for n in job["needs"]), "jobs must be topologically sorted")
            pending = [n for n in job["needs"] if board[n] != "accepted"]
            if mode == "hold" or (folder/"CRITICAL.md").exists():
                s = "hold"
            elif pending:
                s = "stale" if mode in ("claimed","active","accepted") else "waiting"
            elif mode in ("claimed","active","accepted") and state.get("pins") != self.upstream(k):
                s = "stale"
            elif mode == "accepted":
                try:
                    valid = receipt(folder, k, self.upstream(k)) == state["digest"]
                except (ValueError, KeyError, TypeError, OSError, csv.Error):
                    valid = False
                s = "accepted" if valid else "stale"
            elif mode in ("claimed", "active"):
                s = mode
            else:
                s = "ready"
            board[k] = s
        return board

    def check(self, key, version=1, on_z=False):
        states = self.status()
        require(all(states[k] == "accepted" for k in JOBS[key]["needs"]), "unaccepted inputs")
        folder = self.base/key
        require(not any((folder/f).exists() for f in ("CRITICAL.md","BLOCKER.md")), "unresolved alert")
        digest = receipt(folder, key, self.upstream(key))
        require(version >= 1, "invalid version")
        if on_z:
            folder_z = self.archive/key
            if version > 1:
                folder_z /= f"v{version}"
            mirror(folder, folder_z, digest)
        return digest

    def record(self, action, key, note="", turn="", version=1):
        board = self.status()
        mode = board[key]
        item = self.data[key].copy()
        if action == "claim":
            require(mode == "ready", f"{key} is {mode}")
            require(sum(r.get("mode") in ("active","claimed") for r in self.data.values()) < LIMIT,
                    "no free slot")
            item.update(mode="claimed", pins=self.upstream(key))
        elif action == "active":
            require(mode == "claimed" and re.fullmatch(r"[a-f0-9-]{36}",turn)
                    and item.get("turn") != turn, "need a new observed turn after claim")
            item.update(mode="active", turn=turn)
        elif action == "accept":
            require(mode == "active" and note.strip(), "need active job and a review note")
            digest = self.check(key, version, on_z=True)
            item.update(mode="accepted", digest=digest, version=version)
        elif action == "hold":
            require(note.strip(), "record the reason")
            item.update(mode="hold")
        elif action == "retry":
            require(mode in ("active","claimed","hold","stale") and note.strip(), "explain recovery")
            require(not (self.base/key/"CRITICAL.md").exists(), "resolve alert first")
            item.update(mode="waiting", retries=item.get("retries",0)+1)
        else:
            raise ValueError(action)
        self.history.mkdir(parents=True,exist_ok=True)
        event = dict(key=key, action=action, state=item, note=note, time=datetime.now(timezone.utc).isoformat())
        # An outdated concurrent coordinator cannot reserve the next slot twice.
        with (self.history/f"{self.rev+1:06d}.json").open("x", encoding="utf-8") as stream:
            json.dump(event, stream, ensure_ascii=False, indent=2)
        self.rev += 1
        self.data[key] = item

    def show(self):
        states = self.status()
        for k,s in states.items():
            state = self.data[k]
            info = " ".join(n for n in JOBS[k]["needs"] if states[n] != "accepted")
            if s == "ready":
                info = json.dumps(self.upstream(k))
            elif s == "accepted":
                info = state["digest"]
            elif s in ("active", "claimed"):
                info = state.get("turn", "")
            flags = [x for x in ("RESULT.json", MF, "CRITICAL.md","BLOCKER.md")
                     if (self.base/k/x).is_file() and s != "accepted"]
            print(k, s, info, *flags)
        print("all_accepted", all(s == "accepted" for s in states.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status","claim","active","check","accept","hold","retry","verify"])
    parser.add_argument("key",nargs="?",choices=JOBS.keys())
    parser.add_argument("--note",default="")
    parser.add_argument("--turn",default="")
    parser.add_argument("--version",type=int,default=1)
    args = parser.parse_args()
    q = Queue()
    if args.action == "verify":
        require(all(s=="accepted" for s in q.status().values()), "work remains")
        for key in JOBS:
            require(q.check(key,q.data[key]["version"],True)==q.data[key]["digest"],key)
        print("local and Z verified")
    elif args.action != "status":
        require(args.key,"task key required")
        if args.action == "check":
            print(q.check(args.key))
        else:
            q.record(args.action,args.key,args.note,args.turn,args.version)
    q.show()


if __name__ == "__main__":
    main()
