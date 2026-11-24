"""Рецензируемая замена линейной записи формулы 15 на структурированную OMML."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from datetime import datetime,timezone
import json
HERE=Path(__file__).resolve().parent;OUT=HERE.parent/'Отчёт_ГПХ_РНЦХ_20261109_ЭКГ_и_рецензии.docx'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main';M='http://schemas.openxmlformats.org/officeDocument/2006/math';NS={'w':W,'m':M,'w14':'http://schemas.microsoft.com/office/word/2010/wordml'}
w=lambda s:'{'+W+'}'+s;m=lambda s:'{'+M+'}'+s
with ZipFile(OUT) as z:parts={n:z.read(n) for n in z.namelist()}
root=E.fromstring(parts['word/document.xml']);p=root.xpath('.//w:p[@w14:paraId="65000051"]',namespaces=NS)[0]
old=p.xpath('.//m:oMath[not(ancestor::w:del)]',namespaces=NS)[0]
assert '_' in ''.join(old.xpath('.//m:t/text()',namespaces=NS))
def mt(text):
 r=E.Element(m('r'));rp=E.SubElement(r,w('rPr'));E.SubElement(rp,w('rFonts'),{w('ascii'):'Cambria Math',w('hAnsi'):'Cambria Math'});E.SubElement(rp,w('sz'),{w('val'):'26'});E.SubElement(r,m('t')).text=text;return r
def sub(base,index):
 el=E.Element(m('sSub'));E.SubElement(el,m('e')).append(mt(base));E.SubElement(el,m('sub')).append(mt(index));return el
new=E.Element(m('oMath'));new.extend([mt('Q('),sub('ρ','ф'),mt(', '),sub('ρ','л'),mt(') = ')])
sigma=E.SubElement(new,m('nary'));pr=E.SubElement(sigma,m('naryPr'));E.SubElement(pr,m('chr'),{m('val'):'∑'});E.SubElement(pr,m('limLoc'),{m('val'):'subSup'})
E.SubElement(sigma,m('sub')).append(mt('j=1'));E.SubElement(sigma,m('sup')).append(mt('2'));expr=E.SubElement(sigma,m('e'));sq=E.SubElement(expr,m('sSup'));base=E.SubElement(sq,m('e'))
br=E.SubElement(base,m('d'));pr=E.SubElement(br,m('dPr'));E.SubElement(pr,m('begChr'),{m('val'):'['});E.SubElement(pr,m('endChr'),{m('val'):']'});contents=E.SubElement(br,m('e'))
contents.extend([sub('F','б,j'),mt('('),sub('V','0'),mt(', '),sub('ρ','ф'),mt(', '),sub('ρ','л'),mt(') − '),sub('Z','б0,j')]);E.SubElement(sq,m('sup')).append(mt('2'));new.append(mt(' → min.'))
rid=max(int(x) for x in root.xpath('//@w:id',namespaces=NS) if x.isdigit())+1;date=datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00','Z')
parent=old.getparent();at=parent.index(old);parent.remove(old)
de=E.Element(w('del'),{w('id'):str(rid),w('author'):'nix',w('date'):date});de.append(old)
ins=E.Element(w('ins'),{w('id'):str(rid+1),w('author'):'nix',w('date'):date});ins.append(new);parent.insert(at,de);parent.insert(at+1,ins)
parts['word/document.xml']=E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
with ZipFile(OUT,'w',ZIP_DEFLATED) as z:
 for name,data in parts.items():z.writestr(name,data)
a=json.loads((HERE/'patch_audit.json').read_text(encoding='utf8'));a['new_revision_ids']+=list(map(str,[rid,rid+1]));a['edits'].append({'para_id':'65000051','kind':'native_math_formatting','before':''.join(old.xpath('.//m:t/text()',namespaces=NS)),'after':''.join(new.xpath('.//m:t/text()',namespaces=NS))});(HERE/'patch_audit.json').write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding='utf8')
print('Формула 15 оформлена; номер и математическое содержание сохранены')
