from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E
import hashlib, json

HERE = Path(__file__).resolve().parent
SOURCE = Path('C:/Users/ELVIS_NIX/Downloads/Telegram Desktop/Отчёт_ГПХ_РНЦХ_20261029_ правки.docx')
EXPECTED = 'e45e45f56c3938fbc0ca154a0e1570f1fe669145862828cb63a1868af4fc4008'
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS = {'w': W}
def q(name): return '{' + W + '}' + name

def prepare(dest):
    raw = SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED, 'Изменился авторский исходник'
    with ZipFile(SOURCE) as zi:
        root = E.fromstring(zi.read('word/document.xml'))
        paragraphs = root.xpath('.//w:body//w:p', namespaces=NS)
        assert len(paragraphs) == 1140
        for number in range(126, 210):
            p = paragraphs[number-1]
            bid = str(100000 + number)
            start = E.Element(q('bookmarkStart'), {q('id'): bid, q('name'): f'_CodexP{number:04d}'})
            end = E.Element(q('bookmarkEnd'), {q('id'): bid})
            p.insert(1 if len(p) and p[0].tag == q('pPr') else 0, start)
            p.append(end)
        settings = E.fromstring(zi.read('word/settings.xml'))
        if settings.find(q('trackRevisions')) is None:
            settings.append(E.Element(q('trackRevisions')))
        overrides = {'word/document.xml': E.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True),
                     'word/settings.xml': E.tostring(settings, xml_declaration=True, encoding='UTF-8', standalone=True)}
        with ZipFile(dest, 'w', ZIP_DEFLATED) as zo:
            for info in zi.infolist(): zo.writestr(info, overrides.get(info.filename, zi.read(info.filename)))
    return str(dest)

if __name__ == '__main__':
    HERE.mkdir(parents=True, exist_ok=True)
    print(prepare(HERE/'probe.docx'))
