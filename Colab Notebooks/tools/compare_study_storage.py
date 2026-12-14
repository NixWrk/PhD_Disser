"""Read-only comparison of selected archive sections. Paths and inventory stay local."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess

NOTEBOOKS = Path(__file__).resolve().parents[1]
CONFIG = NOTEBOOKS/"config/storage.local.json"
SKIP = {".git", ".venv", "venv", "__pycache__", "node_modules", ".trash"}


def available(path):
    info = path.lstat()
    # Do not hydrate offline cloud files, cross a junction or follow a symlink.
    return not (path.is_symlink() or getattr(info, "st_file_attributes", 0) &
                (0x400 | 0x1000 | 0x40000 | 0x400000))


def fail_read(error):
    raise error


def files(root, skipped):
    if not available(root):
        skipped.append(str(root))
        return
    for folder, dirs, names in os.walk(root, onerror=fail_read):
        for name in dirs.copy():
            path = Path(folder)/name
            if name in SKIP or not available(path):
                skipped.append(str(path))
                dirs.remove(name)
        for name in sorted(names):
            p = Path(folder)/name
            if name.startswith("~$") or not available(p):
                skipped.append(str(p))
            else:
                yield p


def digest(path):
    before = path.stat()
    with path.open("rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
        raise RuntimeError(f"File changed while reading {path}")
    return h


def compare_documents(cfg, skipped):
    academic = Path(cfg["academic"])
    cloud = Path(cfg["nextcloud"])
    section = cfg["selected"]
    source = [p for d in section for p in files(cloud/d, skipped)]
    sizes = {p.stat().st_size for p in source}
    current = [p for d in section for p in files(academic/d, skipped)]
    by_path = {p.relative_to(academic):p for p in current}
    by_hash = defaultdict(list)
    for p in current:
        if p.stat().st_size in sizes:
            by_hash[digest(p)].append(str(p))
    other = defaultdict(list)
    for folder in cfg["other_search"]:
        p = Path(cfg["code"])/folder
        if not p.is_dir():
            skipped.append(str(p))
            continue
        for f in files(p, skipped):
            if f.stat().st_size in sizes:
                other[digest(f)].append(str(f))
    rows = []
    for p in source:
        rel = p.relative_to(cloud)
        key = digest(p)
        direct = by_path.get(rel)
        status = ("same" if direct and str(direct) in by_hash[key] else
                  "different" if direct else "no_counterpart")
        rows.append(dict(relative=str(rel), size=p.stat().st_size, sha256=key, status=status,
                         direct=str(direct) if direct else None, matches=by_hash[key], extra=other[key]))
    source_paths = {p.relative_to(cloud) for p in source}
    return dict(nextcloud=rows, academic_count=len(current),
                academic_only=[str(k) for k in by_path if k not in source_paths])


def blob_id(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()


def code_signatures(root, skipped, history=None):
    """Keep byte identity separate from line endings and notebook code cells."""
    for folder, dirs, names in os.walk(root, onerror=fail_read):
        dirs[:] = [d for d in dirs if not d.startswith(".") and
                   d not in SKIP | {"output","Отчёт_ГПХ_РНЦХ"}]
        for d in dirs.copy():
            path=Path(folder)/d
            if not available(path):
                skipped.append(str(path))
                dirs.remove(d)
        for name in sorted(names):
            p=Path(folder)/name
            ext=p.suffix.lower()
            if ext not in (".ipynb",".m",".py",".xmcd",".mlx"):
                continue
            if not available(p):
                skipped.append(str(p))
                continue
            raw=p.read_bytes()
            h=hashlib.sha256(raw).hexdigest()
            normalized=None
            if ext in (".m",".py"):
                normalized=hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest()
            if ext==".ipynb":
                try:
                    cells=json.loads(raw)["cells"]
                    code=["".join(c["source"]).replace("\r\n","\n")
                          for c in cells if c["cell_type"]=="code"]
                    if any(s.strip() for s in code):
                        normalized=hashlib.sha256(json.dumps(code).encode()).hexdigest()
                except (ValueError,TypeError,KeyError):
                    skipped.append("notebook parsing: "+str(p))
            archived=None
            if history is not None:
                # The set includes only known, locally available Git objects.
                archived="exact" if blob_id(raw) in history else (
                    "lf" if blob_id(raw.replace(b"\r\n",b"\n")) in history else "unknown")
            yield p,ext,h,normalized,archived


def compare_code(cfg):
    skipped=[]
    by_hash,by_code=defaultdict(list),defaultdict(list)
    roots={"current":cfg["code"],**cfg["alternate_code"]}
    if not all(Path(p).is_dir() and available(Path(p)) for p in roots.values()):
        raise ValueError("Check code roots")
    def git(*args):
        return subprocess.check_output(["git","--no-lazy-fetch","-C",roots["current"],*args]).decode().splitlines()
    if git("rev-parse","--show-object-format")!=["sha1"]:
        raise ValueError("This history check requires Git SHA-1 object identifiers")
    revision,=git("rev-parse","HEAD")
    ids=git("rev-list","--objects","--no-object-names","--missing=print",revision)
    history={s for s in ids if not s.startswith("?")}
    for p,ext,h,n,_ in code_signatures(Path(roots["current"]),skipped):
        by_hash[h].append(str(p))
        if n:
            by_code[ext,n].append(str(p))
    result={}
    for label,root in cfg["alternate_code"].items():
        rows=[]
        for p,ext,h,n,archived in code_signatures(Path(root),skipped,history):
            exact=by_hash.get(h,[])
            analogous=by_code.get((ext,n),[]) if n else []
            status="same" if exact else ("cells" if ext==".ipynb" else "lf") if analogous else "review"
            rows.append(dict(relative=str(p.relative_to(root)),sha256=h,status=status,
                             matches=exact or analogous,history=archived))
        result[label]=rows
        print(label,len(rows),dict(Counter(r["status"] for r in rows)))
    return dict(roots=roots,comparisons=result,skipped=skipped,revision=revision,
                missing_objects=sum(s.startswith("?") for s in ids))


def compare_tree(a, b):
    left = {x.name for x in a.iterdir() if x.is_dir()}
    right = {x.name for x in b.iterdir() if x.is_dir()}
    return dict(local_only=sorted(left-right),network_only=sorted(right-left),both=sorted(left & right))


def frame_info(path):
    # Format 51 layout from pulmovista_measurement_audit.py. No waveform export.
    data = path.read_bytes()
    version, start = struct.unpack_from("<II", data)
    if version != 51 or not (12 <= start <= len(data)):
        raise ValueError(f"Unsupported recording {path.name}")
    n, tail = divmod(len(data)-start, 5495)
    header = data[:start].decode("latin1")
    def field(name):
        return re.search(re.escape(name) + r":\s*([^\r\n]+)",header).group(1).strip()
    if n < 1:
        raise ValueError("Empty file")
    count = [struct.unpack_from("<H",data,start+5495*i+5491)[0] for i in range(n)]
    return dict(date=field("Date"), time=field("Time"), hz=float(field("Framerate [Hz]")),
                khz=float(field("Frequency [kHz]")), microamps=float(field("Amplitude [uA]")),
                frames=n, trailing_bytes=tail,
                jumps=sum((b-a)%65536!=1 for a,b in zip(count,count[1:])),
                sha256=hashlib.sha256(data).hexdigest())


def september(root, cfg):
    protocol = root/cfg["eit_protocol"]
    notes = protocol.read_text(encoding="utf-8-sig")
    expected = {}
    for line in notes.splitlines():
        cells = [c.strip(" \t\047\140") for c in line.strip("|").split("|")]
        if len(cells)>=5 and cells[1].lower().endswith(".eit") and cells[4].isdecimal():
            expected[cells[1]] = (cells[2],int(cells[4]))
    if not expected:
        raise ValueError("No recording table in the protocol")
    recordings = {}
    for f in sorted(root.glob("*.eit")):
        row = frame_info(f)
        row["matches_protocol"] = (row["time"][:8],row["frames"]) == expected.get(f.name)
        row["protocol_time"],row["protocol_frames"]=expected.get(f.name,(None,None))
        recordings[f.name] = row
    return dict(protocol_sha256=digest(protocol), recordings=recordings,
                missing=sorted(expected.keys()-recordings.keys()),
                photos=len(list(protocol.parent.rglob("*.jpg"))))


def audit(cfg):
    local, network = (Path(cfg[k]) for k in ("bitrix","network"))
    sections = [*cfg["other_sections"],cfg["experiments"]]
    result = {"folders":{s:compare_tree(local/s,network/s) for s in sections}}
    skipped = []
    result["docs"] = compare_documents(cfg, skipped)
    result["archives"] = {}
    for date, meta in cfg["scorpion_archives"].items():
        p = Path(meta["file"])
        result["archives"][date] = ("missing" if not p.is_file() else "skipped" if not available(p)
                                    else "match" if digest(p)==meta["sha256"] else "different")
    result["eit"] = {}
    for name in cfg["eit_folders"]:
        left,right = [p/cfg["experiments"]/name for p in (local,network)]
        a = {str(f.relative_to(left)):digest(f) for f in files(left,skipped)
             if f.suffix.lower()==".eit"} if left.is_dir() else {}
        b = {str(f.relative_to(right)):digest(f) for f in files(right,skipped)
             if f.suffix.lower()==".eit"} if right.is_dir() else {}
        if (left.is_dir() and not a) or (right.is_dir() and not b):
            raise ValueError("No accessible .eit recording in an existing session")
        result["eit"][name] = dict(local=a,network=b,equal_paths=sum(a[k]==b[k] for k in a.keys() & b.keys()),
                                  common_unique_hashes=len(set(a.values()) & set(b.values())))
    root = Path(cfg["eit_session"])
    if root.is_absolute() or ".." in root.parts:
        raise ValueError("A relative session directory is required")
    session=network/cfg["experiments"]/cfg["eit_folders"][-1]
    result["session"]=september(session/root,cfg)
    for key, row in result["session"]["recordings"].items():
        if result["eit"][session.name]["network"].get(str(root/key)) != row["sha256"]:
            raise ValueError("Recording changed between the listing and the header check")
    result["skipped"]=skipped
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",help="New local snapshot name. Omit for counts only.")
    parser.add_argument("--code",action="store_true",help="Compare code directories only")
    args=parser.parse_args()
    cfg=json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    result=compare_code(cfg) if args.code else audit(cfg)
    if args.save:
        if not re.fullmatch(r"[a-z0-9_-]+",args.save):
            raise ValueError("Expected a simple snapshot name")
        out=NOTEBOOKS/".notebook-runs"/args.save
        out.mkdir(exist_ok=True,parents=True)
        with (out/("code.local.json" if args.code else "storage.local.json")).open("x", encoding="utf-8") as f:
            json.dump(result,f,ensure_ascii=False,indent=2)
    if args.code:
        print("Skipped entries",len(result["skipped"]))
        return
    docs=result["docs"]
    print("Selected local files",docs["academic_count"],"skipped entries",len(result["skipped"]))
    for s in cfg["selected"]:
        rows=[r for r in docs["nextcloud"] if Path(r["relative"]).parts[0]==s]
        print(s,len(rows),dict(Counter(r["status"] for r in rows)),
              "matched including other locations",sum(bool(r["matches"] or r["extra"]) for r in rows))
    print("Archives",result["archives"])
    for row in result["eit"].values():
        print("EIT local / network / matched paths / shared hashes",len(row["local"]),len(row["network"]),
              row["equal_paths"],row["common_unique_hashes"])
    seq=result["session"]
    print("Session files / missing / photos",len(seq["recordings"]),len(seq["missing"]),seq["photos"])
    print("Header checks",Counter((v["date"],v["hz"],v["khz"],v["matches_protocol"],
          v["trailing_bytes"],v["jumps"]) for v in seq["recordings"].values()))


if __name__=="__main__":
    main()
