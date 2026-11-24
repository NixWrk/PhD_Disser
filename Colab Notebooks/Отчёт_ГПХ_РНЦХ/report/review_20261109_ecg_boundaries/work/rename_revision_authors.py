#!/usr/bin/env python3
"""Rename Word revision authors to nix, preserving Alex Ti and comment authors.

Python 3.10+, standard library only. Input is never written; output must be new.
XML is parsed with namespaces, but NOT serialized: only author-value byte spans
are replaced. All XML parts are inspected, including nonstandard part names
declared as XML in [Content_Types].xml. UTF-8 and UTF-16 are supported.

Usage: python rename_revision_authors.py INPUT.docx OUTPUT.docx
       [--audit AUDIT.json] [--expect-sha256 INPUT_SHA256]
"""

import argparse
import copy
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET
from xml.parsers import expat
from zipfile import ZipFile

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W_STRICT = "http://purl.oclc.org/ooxml/wordprocessingml/main"
W14 = "http://schemas.microsoft.com/office/word/2010/wordml"
WORD_NS = {W, W_STRICT}
TARGET_AUTHOR = "nix"
PRESERVE_AUTHOR = "alex ti"

# Author-bearing revisions, not comments or general document properties.
REVISION_NAMES = {
    "ins", "del", "moveFrom", "moveTo", "moveFromRangeStart", "moveToRangeStart",
    "customXmlInsRangeStart", "customXmlDelRangeStart",
    "customXmlMoveFromRangeStart", "customXmlMoveToRangeStart",
    "rPrChange", "pPrChange", "sectPrChange", "tblPrChange", "tblPrExChange",
    "trPrChange", "tcPrChange", "numberingChange", "cellIns", "cellDel", "cellMerge",
}
CONFLICT_NAMES = {
    "conflictIns", "conflictDel",
    "customXmlConflictInsRangeStart", "customXmlConflictDelRangeStart",
}
# These revision markers normally have an id, but no author. Do not add one.
AUTHORLESS_NAMES = {
    "tblGridChange", "moveFromRangeEnd", "moveToRangeEnd",
    "customXmlInsRangeEnd", "customXmlDelRangeEnd",
    "customXmlMoveFromRangeEnd", "customXmlMoveToRangeEnd",
}
CONFLICT_END_NAMES = {"customXmlConflictInsRangeEnd", "customXmlConflictDelRangeEnd"}
ATTR = re.compile(r'''([^\s=<>/]+)\s*=\s*(["'])(.*?)\2''', re.S)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def preserved(author):
    return author.strip().casefold() == PRESERVE_AUTHOR


def expanded(name):
    fields = name.split("|")
    return (fields[0], fields[1], fields[2] if len(fields) == 3 else "") if len(fields) > 1 else ("", name, "")


def xml_codec(data):
    if data.startswith(b"\xff\xfe") or data.startswith(b"<\x00?\x00"):
        codec = "utf-16-le"
    elif data.startswith(b"\xfe\xff") or data.startswith(b"\x00<\x00?"):
        codec = "utf-16-be"
    else:
        codec = "utf-8"
    prefix = data[:256].decode(codec, errors="ignore")
    declaration = re.search(r'''encoding\s*=\s*["']([^"']+)''', prefix, re.I)
    if declaration and declaration[1].lower().replace("_", "-") not in {
        "utf-8", "utf8", "utf-16", "utf-16le", "utf-16be", "utf-16-le", "utf-16-be",
    }:
        raise ValueError("Unsupported XML encoding: " + declaration[1])
    return codec


def start_tag(data, offset, codec):
    width = 2 if codec.startswith("utf-16") else 1
    quotes = {q.encode(codec) for q in ("'", '"')}
    end = ">".encode(codec)
    quote = None
    for pos in range(offset, len(data), width):
        unit = data[pos:pos + width]
        if quote is not None:
            if unit == quote:
                quote = None
        elif unit in quotes:
            quote = unit
        elif unit == end:
            return data[offset:pos + width].decode(codec)
    raise ValueError("Unterminated XML start tag")


def scan_xml(data):
    """Return parsed revision authors, comments and authorless revision markers."""
    codec = xml_codec(data)
    parser = expat.ParserCreate(namespace_separator="|")
    parser.namespace_prefixes = True
    revisions, comments, markers = [], [], Counter()

    def reject_dtd(*args):
        raise ValueError("DTD/entity declarations are not supported")

    def start(name, attrs):
        uri, local, _ = expanded(name)
        attributes = {expanded(k)[:2]: v for k, v in attrs.items()}
        authors = [(k, v) for k, v in attrs.items()
                   if expanded(k)[0] in WORD_NS and expanded(k)[1] == "author"]
        revision = ((uri in WORD_NS and local in REVISION_NAMES)
                    or (uri == W14 and local in CONFLICT_NAMES))
        marker = ((uri in WORD_NS and local in AUTHORLESS_NAMES)
                  or (uri == W14 and local in CONFLICT_END_NAMES))
        if uri in WORD_NS and local == "comment":
            comments.append({"id": attributes.get((uri, "id")),
                             "author": attributes.get((uri, "author"))})
            return
        if not revision and not marker:
            if authors:
                raise ValueError(f"Unclassified Word author attribute on {{{uri}}}{local}")
            return
        if not authors:
            if revision:
                raise ValueError(f"Author-bearing revision has no author: {{{uri}}}{local}")
            markers[f"{{{uri}}}{local}"] += 1
            return
        if len(authors) != 1:
            raise ValueError("Multiple Word author attributes on one revision")
        attr_name, author = authors[0]
        attr_uri, attr_local, prefix = expanded(attr_name)
        qname = f"{prefix}:{attr_local}" if prefix else attr_local
        offset = parser.CurrentByteIndex
        tag = start_tag(data, offset, codec)
        matches = [m for m in ATTR.finditer(tag) if m[1] == qname]
        if len(matches) != 1:
            raise ValueError("Cannot locate the exact revision-author value")
        match = matches[0]
        first = offset + len(tag[:match.start(3)].encode(codec))
        last = offset + len(tag[:match.end(3)].encode(codec))
        revisions.append({"element": f"{{{uri}}}{local}",
                          "id": attributes.get((attr_uri, "id")),
                          "author": author, "start": first, "end": last,
                          "codec": codec})

    parser.StartElementHandler = start
    parser.StartDoctypeDeclHandler = reject_dtd
    parser.EntityDeclHandler = reject_dtd
    parser.Parse(data, True)
    return revisions, comments, dict(markers)


def replace_spans(data, revisions, mask=False):
    chunks, cursor = [], 0
    for revision in revisions:
        first, last = revision["start"], revision["end"]
        if first < cursor:
            raise ValueError("Overlapping XML attributes")
        chunks.append(data[cursor:first])
        if mask:
            value = b"__REVISION_AUTHOR__"
        elif preserved(revision["author"]) or revision["author"] == TARGET_AUTHOR:
            value = data[first:last]
        else:
            value = TARGET_AUTHOR.encode(revision["codec"])
        chunks.append(value)
        cursor = last
    chunks.append(data[cursor:])
    return b"".join(chunks)


def authors_count(revisions):
    return dict(sorted(Counter(r["author"] for r in revisions).items()))


def types_count(revisions):
    return dict(sorted(Counter(r["element"] for r in revisions).items()))


def xml_names(entries):
    # Validate declarations before using ElementTree; no DTD expansion.
    scan_xml(entries["[Content_Types].xml"])
    root = ET.fromstring(entries["[Content_Types].xml"])
    defaults, overrides = {}, {}
    for item in root:
        if item.tag.endswith("}Default"):
            defaults[item.attrib["Extension"].lower()] = item.attrib["ContentType"]
        elif item.tag.endswith("}Override"):
            overrides[item.attrib["PartName"].lstrip("/")] = item.attrib["ContentType"]
    result = set()
    for name in entries:
        kind = overrides.get(name, defaults.get(name.rsplit(".", 1)[-1].lower(), "")).lower()
        if name.lower().endswith((".xml", ".rels")) or kind.endswith("+xml") or kind in {"application/xml", "text/xml"}:
            result.add(name)
    return result


def transform_package(source):
    """Transform in memory and prove byte equality outside revision author values."""
    with ZipFile(io.BytesIO(source)) as package:
        infos = package.infolist()
        if len({i.filename for i in infos}) != len(infos):
            raise ValueError("Duplicate ZIP part names")
        entries = {i.filename: package.read(i) for i in infos}
        package_comment = package.comment
    parts = xml_names(entries)
    transformed = dict(entries)
    all_before, all_after, comments_before, comments_after = [], [], [], []
    part_audit = []
    changed_total = 0
    for name, original in entries.items():
        before, after, cb, ca, markers = [], [], [], [], {}
        if name in parts:
            before, cb, markers = scan_xml(original)
            result = replace_spans(original, before)
            after, ca, markers_after = scan_xml(result)
            if replace_spans(original, before, True) != replace_spans(result, after, True):
                raise ValueError(f"Non-author XML bytes changed: {name}")
            if len(before) != len(after) or cb != ca or markers != markers_after:
                raise ValueError(f"Revision/comment structure changed: {name}")
            for left, right in zip(before, after):
                if (left["element"], left["id"]) != (right["element"], right["id"]):
                    raise ValueError(f"Revision identity changed: {name}")
                expected = left["author"] if preserved(left["author"]) else TARGET_AUTHOR
                if right["author"] != expected:
                    raise ValueError(f"Wrong output author: {name}")
                if preserved(left["author"]):
                    if original[left["start"]:left["end"]] != result[right["start"]:right["end"]]:
                        raise ValueError(f"Alex Ti lexical value changed: {name}")
            transformed[name] = result
            all_before.extend(before)
            all_after.extend(after)
            comments_before.extend(dict(x, part=name) for x in cb)
            comments_after.extend(dict(x, part=name) for x in ca)
        else:
            result = original
        changes = sum(not preserved(x["author"]) and x["author"] != TARGET_AUTHOR for x in before)
        changed_total += changes
        part_audit.append({"part": name, "xml": name in parts,
                           "sha256_before": sha256(original), "sha256_after": sha256(result),
                           "byte_identical": result == original,
                           "revision_author_changes": changes,
                           "revision_authors_before": authors_count(before),
                           "revision_authors_after": authors_count(after),
                           "revision_types": types_count(before),
                           "authorless_revision_markers": markers,
                           "only_revision_author_values_changed": True})
    output = io.BytesIO()
    with ZipFile(output, "w") as package:
        package.comment = package_comment
        for info in infos:
            package.writestr(copy.copy(info), transformed[info.filename])
    result = output.getvalue()
    # Also read back the ZIP, not merely the data supplied to writestr.
    with ZipFile(io.BytesIO(result)) as package:
        if package.namelist() != list(entries) or package.comment != package_comment:
            raise ValueError("ZIP member order/comment changed")
        for info in package.infolist():
            if package.read(info) != transformed[info.filename]:
                raise ValueError("ZIP read-back mismatch")
    report = {
        "schema_version": 1,
        "policy": {"target": TARGET_AUTHOR, "preserve_if_strip_casefold_equals": PRESERVE_AUTHOR,
                   "comment_authors": "unchanged", "xml_reserialized": False},
        "input_sha256": sha256(source), "output_sha256": sha256(result),
        "xml_parts_scanned": len(parts), "zip_parts": len(entries),
        "revision_count": len(all_before), "changed_author_attributes": changed_total,
        "revision_authors_before": authors_count(all_before),
        "revision_authors_after": authors_count(all_after),
        "revision_types_before": types_count(all_before), "revision_types_after": types_count(all_after),
        "comments": {"count": len(comments_before), "authors_before": authors_count(comments_before),
                     "authors_after": authors_count(comments_after),
                     "identities_and_authors_unchanged": comments_before == comments_after},
        "checks": {"only_revision_author_value_bytes_changed": True,
                   "alex_ti_values_preserved_exactly": True,
                   "non_xml_parts_byte_identical": True,
                   "zip_parts_and_order_preserved": True},
        "parts": part_audit,
    }
    return result, report


def run(input_path, output_path, audit_path, expected_sha256=None):
    source_path, target_path, report_path = (Path(p).resolve() for p in (input_path, output_path, audit_path))
    if len({source_path, target_path, report_path}) != 3:
        raise ValueError("Input, output and audit must be different paths")
    for path in (target_path, report_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")
    source = source_path.read_bytes()
    if expected_sha256 and sha256(source) != expected_sha256.lower():
        raise ValueError("Input SHA-256 does not match --expect-sha256")
    output, report = transform_package(source)
    if source_path.read_bytes() != source:
        raise ValueError("Input changed during processing")
    report.update(input=str(source_path), output=str(target_path),
                  utility_sha256=sha256(Path(__file__).read_bytes()))
    report["checks"]["input_unchanged"] = True
    target_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with target_path.open("xb") as stream:
            created.append(target_path)
            stream.write(output)
        with report_path.open("x", encoding="utf-8", newline="\n") as stream:
            created.append(report_path)
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except Exception:
        for path in created:
            path.unlink()
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audit", type=Path, help="Default: OUTPUT.authors.audit.json")
    parser.add_argument("--expect-sha256", help="Refuse input with a different SHA-256")
    args = parser.parse_args()
    report_path = args.audit or args.output.with_suffix(".authors.audit.json")
    try:
        report = run(args.input, args.output, report_path, args.expect_sha256)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(json.dumps({k: report[k] for k in (
        "input_sha256", "output_sha256", "changed_author_attributes",
        "revision_authors_before", "revision_authors_after", "comments")}, ensure_ascii=False, indent=2))
    print(f"Audit: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
