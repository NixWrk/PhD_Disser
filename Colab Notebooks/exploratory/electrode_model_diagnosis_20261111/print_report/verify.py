"""Check the printable bundle without rerunning its scientific calculations."""
import base64
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from bs4 import BeautifulSoup
from PIL import Image, ImageFont
from figures import HERE, FIG, ROOT, WORK, sha
from build import NAME,review,SETS


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csv_rows(name):
    with (HERE.parent/name).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def estimated_print_height(item,figures_only=False):
    """Conservative font-metric estimate, not a browser pagination test."""
    mm=96/25.4
    width=186*mm
    font_dir=Path('C:/Windows/Fonts')
    def block(text,pt,line_height,bold=False,available=width,anywhere=False):
        font=ImageFont.truetype(str(font_dir/('arialbd.ttf' if bold else 'arial.ttf')),round(pt*96/72*4))
        lines=1;line=''
        tokens=list(text) if anywhere else text.split()
        for token in tokens:
            proposed=line+('' if anywhere or not line else ' ')+token
            if font.getlength(proposed)/4 > available*.95 and line:
                lines+=1;line=token
            else:line=proposed
        return lines*pt*96/72*line_height
    height=block(item['kind'],8.5,1.32)+1.5*mm
    height+=block(item['title'],16,1.18,True)+3*mm
    if 'paragraphs' in item:
        height+=sum(block(p,10.5,1.32)+4*mm for p in item['paragraphs'])
    else:
        if not figures_only:height+=block(item['before'],10.5,1.32)+3*mm
        svg=ET.parse(FIG/(item['key']+'.svg')).getroot()
        _,_,w,h=map(float,svg.attrib['viewBox'].split())
        height+=2*mm+min(width*h/w,(215 if figures_only else 142)*mm)+2*mm
        height+=block(f"Рисунок {item['figure']}. "+item['caption'],9.1,1.28)+3*mm
        if not figures_only:height+=block(item['after'],10.5,1.32,available=width-3.4*mm)+3*mm
    height+=block('Источник: '+item['source'],7.7,1.25,anywhere=True)+5*mm
    height+=7.7*96/72*1.32+4.5*mm
    return round(height/mm,1)


def main():
    soup=BeautifulSoup((HERE/NAME).read_text(encoding='utf-8'),'html.parser')
    contents=read_json(HERE/'contents.json')
    metadata=read_json(HERE/'figure_sources.json')
    sections=soup.select('section.sheet');images=soup.select('section.sheet figure img')
    assert len(sections)==len(contents)==35 and len(images)==34
    assert len(soup.select('section.sheet:not(.appendix) figure'))==23
    assert len(soup.select('section.appendix figure'))==11
    ids=[x['id'] for x in soup.select('[id]')]
    assert len(ids)==len(set(ids))
    for anchor in soup.select('a[href]'):
        assert anchor['href'].startswith('#') and anchor['href'][1:] in ids
    assert not soup.select('script[src],link[href],iframe')
    review.verify_html(HERE/NAME)
    assert soup.find('meta',attrs={'http-equiv':'Content-Security-Policy'})
    embedded=[]
    for section in sections:
        img=section.find('img')
        if img is None:continue
        assert img['src'].startswith('data:image/svg+xml;base64,')
        raw=base64.b64decode(img['src'].split(',',1)[1],validate=True)
        key=section['id'];path=FIG/(key+'.svg')
        assert hashlib.sha256(raw).hexdigest()==sha(path)
        svg=ET.fromstring(raw)
        for node in svg.iter():
            for attr,value in node.attrib.items():
                if attr.endswith('href'):assert value.startswith(('#','data:'))
        with Image.open(FIG/(key+'.png')) as png:
            assert png.width>1000 and all(abs(v-300)<.1 for v in png.info['dpi'])
            png.verify()
        embedded.append(key)
    for source in metadata['sources']:
        assert sha(ROOT/source['path'])==source['sha256'],source['path']
    assert sha(HERE/'figures.py')==metadata['producer_sha256']
    assert metadata['forward_or_inverse_recomputed'] is False
    with zipfile.ZipFile(HERE/'Рисунки_PNG_SVG.zip') as archive:
        with zipfile.ZipFile(SETS/'Графики_формулы_таблицы.zip') as extra:
            added={name:extra.read(name) for name in extra.namelist()}
        assert archive.testzip() is None and len(archive.namelist())==79+len(added)
        for name in archive.namelist():
            if name.startswith('Способы_и_наборы/'):
                assert archive.read(name)==added[name.removeprefix('Способы_и_наборы/')]
                continue
            if name.startswith('Дополнение/assets/'):
                path=review.ASSETS/Path(name).name
            elif name=='Дополнение/Критическая_проверка.md':path=review.HERE/'AUDIT.md'
            elif name=='Дополнение/Формулы.md':path=review.HERE/'FORMULAS.md'
            else:path=HERE/name
            assert hashlib.sha256(archive.read(name)).hexdigest()==sha(path)
    markdown=(HERE/'Текст_и_рисунки.md').read_text(encoding='utf-8')
    for target in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',markdown):
        assert (HERE/target).is_file()
    assert not re.search(r'монтаж|РЕО32|мягкотканный|\bфон\b',markdown,re.I)
    observations=read_json(WORK/'observed.local.json')['records']
    regular_ids=[rid for page in metadata['pulse_pages'] for rid in page['ids']]
    cross=[r for r in observations if r['cross']]
    assert len(regular_ids)==len(set(regular_ids))==33
    assert set(regular_ids)|{r['id'] for r in cross}=={r['id'] for r in observations}
    apparent=csv_rows('apparent_values.csv')
    assert len(apparent)==37 and sum(bool(r['rho_CT']) for r in apparent)==30
    assert sum(bool(r['n_cycles']) and int(r['n_cycles'])>0 for r in apparent)==35
    sensitivities=csv_rows('sensitivity_all_placements.csv')
    assert len(sensitivities)==350
    assert len(csv_rows('inverse_method_comparison.csv'))==40
    for path in HERE.glob('*.py'):compile(path.read_text(encoding='utf-8'),str(path),'exec')
    heights=[dict(key=r['key'],full_mm=estimated_print_height(r),
        figure_only_mm=estimated_print_height(r,True) if 'figure' in r else None) for r in contents]
    assert all(r['full_mm']<273 and (r['figure_only_mm'] is None or r['figure_only_mm']<273) for r in heights),heights
    sets_meta=json.loads((SETS/'contents.json').read_text(encoding='utf-8'))
    report=dict(original_sections=35,main_figures=23,appendix_figures=11,supplement_figures=4,
        formula_cards=31,equations=len(soup.select('.review-equation')),embedded_SVG=len(soup.select('img')),PNG_dpi=300,
        source_hashes_verified=len(metadata['sources']),all_37_observed_records_covered=True,
        pulse_ensembles=35,records_without_usable_ECG_shown_as_time_traces=2,
        standalone_HTML_assets_verified=True,archive_entries_verified=79+len(added),
        original_figure_numerical_models_recomputed=False,
        additional_method_set_figures=len(sets_meta['figures']),additional_formula_groups=sets_meta['formula_groups'],new_pair_inverse_cases=20,
        sequential_by_size_cases=sets_meta['per_size_sequential_cases'],
        visual_review='All 34 figures reviewed in contact sheets; revised layouts reviewed individually.',
        browser_print_render_verified=False,
        print_layout_check='Conservative Arial font-metric estimate with 5% line-width reserve; not a browser render.',
        estimated_print_heights=heights)
    (HERE/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    paths=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='artifact_manifest.json')
    manifest=dict(files=[dict(path=p.relative_to(HERE).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in paths])
    (HERE/'artifact_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='estimated_print_heights'},ensure_ascii=False))
    print('Maximum estimated content height, mm:',max(r['full_mm'] for r in heights),'; available: 273')


if __name__=='__main__':main()
