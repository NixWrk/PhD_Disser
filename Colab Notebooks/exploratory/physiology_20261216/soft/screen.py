"""Verify the frozen text-search results without publishing text or local paths."""
import json
import re
from collections import Counter

from library import OUT, fitz, normalize, sources

FOCUS = re.compile(
    r"(?:пульсов\w* кровенаполн|объ[её]м\w* крови|pulse volume|blood volume pulse|"
    r"pulsatile blood volume|pulse wave volume).{0,80}(?:мягк|кож|жир|мышц|forearm|skin|muscle|adipose)"
    r"|(?:forearm|skin|muscle|adipose).{0,60}(?:blood volume pulse|pulsatile blood volume|"
    r"pulse volume|pulse wave volume)"
)


def screen():
    papers, files = sources()
    search = json.loads((OUT/"search.json").read_bytes())
    hits = search["attachments"]
    if {r["attachment"] for r in hits} != set(files) or len(search["papers"]) != len(papers):
        raise ValueError("library changed")
    fitz.TOOLS.mupdf_display_warnings(False)
    fitz.TOOLS.mupdf_display_errors(False)
    near = {}
    counts = Counter()
    for r in hits:
        if "TVW" not in r["flags"]:
            continue
        pdf = r["mode"] == "pdf"
        counts["matched"] += 1
        counts["pdf"] += pdf
        pages = [int(i) for i, flags in r["pages"].items() if "TVW" in flags]
        counts["page"] += bool(pages)
        counts["pdf_page"] += pdf and bool(pages)
        if pdf and pages:
            key = r["attachment"]
            with fitz.open(files[key][2]) as d:
                found = [i for i in pages if FOCUS.search(normalize(d[i-1].get_text()))]
            if found:
                near[key] = found
    (OUT/"near.json").write_text(json.dumps(near), encoding="utf-8")
    print(len(papers), len(files), search["counts"])
    print(dict(counts), "near", len(near))
    if counts != dict(matched=236, pdf=98, page=189, pdf_page=51) or 3 not in near.get("U563K9DJ", []):
        raise ValueError("different coverage")
    for group in (34, 36, 45, 47, 51):
        print(group, sum(group in r["collections"] for r in papers.values()))


if __name__ == "__main__":
    screen()
