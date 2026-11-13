"""Verify coverage, frozen inputs, standalone assets and estimated formula layout."""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image,ImageFont
from build_review import HERE,SOURCE,ROOT,ASSETS,NAME,CARDS,sha,verify_html

def estimate_card_mm(card):
    """Font metrics only; does not pretend to exercise a browser print engine."""
    mm=96/25.4;width=186*mm
    def block(text,pt=10.5,bold=False,available=width,anywhere=False):
        font=ImageFont.truetype("C:/Windows/Fonts/"+("arialbd.ttf" if bold else "arial.ttf"),round(pt*96/72*4))
        lines=1;line=""
        for word in (list(text) if anywhere else text.split()):
            trial=line+("" if anywhere or not line else " ")+word
            if font.getlength(trial)/4 > available*.95 and line:lines+=1;line=word
            else:line=trial
        return lines*pt*96/72*1.4
    height=block(card["key"]+" · "+card["title"],16,True)+5*mm
    height+=block(card["status"],10.5,True)+4*mm
    for i,_ in enumerate(card["equations"],1):
        e=ET.parse(ASSETS/(card["key"]+f"_{i:02d}.svg")).getroot()
        h=float(e.attrib["height"].removesuffix("pt"))*96/72
        height+=h+6*mm
    height+=sum(block(t,available=width-6*mm)+2*mm for t in card["definitions"])+6*mm
    height+=block(card["meaning"],available=width-4*mm)+5*mm
    height+=block("Соответствие коду: "+card["source"],8.3,anywhere=True)+4*mm
    return round(height/mm,1)

def main():
    coverage=json.loads((HERE/"coverage.json").read_text(encoding="utf-8"))
    old=json.loads((SOURCE/"artifact_manifest.json").read_text(encoding="utf-8"))
    old_csv=[r for r in old["files"] if r["path"].endswith(".csv") and "/" not in r["path"]]
    for r in old_csv:assert sha(SOURCE/r["path"])==r["sha256"],r["path"]
    for r in coverage["sources"]:assert sha(ROOT/r["path"])==r["sha256"],r["path"]
    images=verify_html(HERE/NAME)
    for f in coverage["figures"]:
        with Image.open(ASSETS/(f["key"]+".png")) as im:
            assert im.width>1000 and all(abs(d-300)<.1 for d in im.info["dpi"]);im.verify()
    text="\n".join((HERE/name).read_text(encoding="utf-8") for name in ["AUDIT.md","FORMULAS.md"])
    assert not re.search(r"монтаж|РЕО32|мягкотканный|\bфон\b",text,re.I)
    for p in HERE.glob("*.py"):compile(p.read_text(encoding="utf-8"),str(p),"exec")
    heights=[dict(key=c["key"],estimated_mm=estimate_card_mm(c)) for c in CARDS]
    assert max(h["estimated_mm"] for h in heights)<273,heights
    report=dict(audit_items=19,formula_cards=31,equations=coverage["equations"],
      additional_figures=4,embedded_images=images,all_40_inverse_variants_present=True,
      original_CSV_hashes_unchanged=len(old_csv),source_hashes_verified=len(coverage["sources"]),
      all_images_embedded=True,tables_closed_by_default=True,PNG_dpi=300,
      numerical_models_recomputed=False,browser_print_render_verified=False,
      visual_review="All four additional plots reviewed; all formula expressions reviewed in three raster contact sheets.",
      print_layout_check="Conservative Arial metrics; not browser pagination",
      formula_estimated_heights=heights)
    (HERE/"verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    files=[p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name!="artifact_manifest.json"]
    manifest=dict(files=[dict(path=p.relative_to(HERE).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)])
    (HERE/"artifact_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="formula_estimated_heights"},ensure_ascii=False))
    print("Max formula height, mm:",max(h["estimated_mm"] for h in heights))

if __name__=="__main__":main()
