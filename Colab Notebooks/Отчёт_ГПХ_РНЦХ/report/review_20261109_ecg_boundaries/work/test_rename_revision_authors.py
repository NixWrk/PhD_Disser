"""Focused regression tests; all generated packages are in memory or this folder."""
import io
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import rename_revision_authors as tool


def package(xml, extra=None):
    parts = {
        "[Content_Types].xml": b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="xml" ContentType="application/xml"/><Override PartName="/customXml/odd.part" ContentType="application/example+xml"/></Types>',
        "word/document.xml": xml,
        "word/media/unchanged.bin": bytes(range(256)),
        "docProps/core.xml": b'<properties><author>Other author</author></properties>',
    }
    parts.update(extra or {})
    output = io.BytesIO()
    with ZipFile(output, "w") as z:
        z.comment = b"Retain ZIP comment"
        for name, data in parts.items():
            z.writestr(name, data)
    return output.getvalue()


def doc(body, namespace=tool.W):
    return (f'<w:document xmlns:w="{namespace}" xmlns:w14="{tool.W14}"><w:body>'
            + body + '</w:body></w:document>').encode()


def independent_compare(test, before, after):
    """Different parser; inspect every XML text, tail, tag and attribute."""
    changes = 0
    with ZipFile(io.BytesIO(before)) as a, ZipFile(io.BytesIO(after)) as b:
        test.assertEqual(a.namelist(), b.namelist())
        test.assertEqual(a.comment, b.comment)
        for name in a.namelist():
            left, right = a.read(name), b.read(name)
            if left == right:
                continue
            root_a, root_b = ET.fromstring(left), ET.fromstring(right)
            aa, bb = list(root_a.iter()), list(root_b.iter())
            test.assertEqual(len(aa), len(bb))
            for x, y in zip(aa, bb):
                test.assertEqual((x.tag, x.text, x.tail), (y.tag, y.text, y.tail))
                test.assertEqual(set(x.attrib), set(y.attrib))
                for key in x.attrib:
                    if x.attrib[key] == y.attrib[key]:
                        continue
                    changes += 1
                    test.assertIn(key, {f'{{{tool.W}}}author', f'{{{tool.W_STRICT}}}author'})
                    test.assertNotIn(x.tag, {f'{{{tool.W}}}comment', f'{{{tool.W_STRICT}}}comment'})
                    test.assertNotEqual(x.attrib[key].strip().casefold(), 'alex ti')
                    test.assertEqual(y.attrib[key], 'nix')
    return changes


class RevisionAuthorTests(unittest.TestCase):
    def test_every_revision_family_and_all_parts(self):
        elements = ''.join(f'<w:{tag} w:id="{n}" w:author="Other" w:date="2026-11-09T00:00:00Z"/>'
                           for n, tag in enumerate(sorted(tool.REVISION_NAMES)))
        elements += ''.join(f'<w14:{tag} w:id="x" w:author="Other"/>' for tag in sorted(tool.CONFLICT_NAMES))
        elements += ''.join(f'<w:{tag} w:id="x"/>' for tag in sorted(tool.AUTHORLESS_NAMES))
        elements += ''.join(f'<w14:{tag} w:id="x"/>' for tag in sorted(tool.CONFLICT_END_NAMES))
        elements += '<w:p><w:r><w:t>Alex Ti, Ник, nix — unchanged content</w:t></w:r></w:p>'
        source = package(doc(elements), {
            part: doc('<w:ins w:id="1" w:author="Other"/>') for part in (
                'word/header1.xml', 'word/footer1.xml', 'word/footnotes.xml',
                'word/endnotes.xml', 'customXml/odd.part')})
        result, report = tool.transform_package(source)
        expected = len(tool.REVISION_NAMES) + len(tool.CONFLICT_NAMES) + 5
        self.assertEqual(independent_compare(self, source, result), expected)
        self.assertEqual(report['changed_author_attributes'], expected)
        self.assertTrue(report['checks']['only_revision_author_value_bytes_changed'])

    def test_exact_alex_variants_entities_and_comments(self):
        authors = ['Alex Ti', '  aLeX tI  ', 'Al&#101;x Ti', '&#xA0;Alex Ti&#xA0;',
                   'Alex  Ti', 'Alex Tiger', 'nix', ' NIX ', '', 'Арендатор']
        body = ''.join(f'<w:ins w:id="{i}" w:author="{v}"/>' for i, v in enumerate(authors))
        comment = f'<w:comments xmlns:w="{tool.W}"><w:comment w:id="12" w:author="Codex"><w:p><w:r><w:t>Keep comment</w:t></w:r></w:p></w:comment></w:comments>'.encode()
        source = package(doc(body), {'word/comments.xml': comment})
        result, report = tool.transform_package(source)
        self.assertEqual(independent_compare(self, source, result), 5)
        with ZipFile(io.BytesIO(result)) as z:
            self.assertEqual(z.read('word/comments.xml'), comment)
            for author in authors[:4]:
                self.assertIn(('w:author="' + author + '"').encode(), z.read('word/document.xml'))
        self.assertEqual(report['comments']['authors_after'], {'Codex': 1})

    def test_utf16_strict_and_namespace_aliases(self):
        for encoding in ('utf-16-le', 'utf-16-be', 'utf-8'):
            with self.subTest(encoding=encoding):
                declaration = 'UTF-16' if encoding.startswith('utf-16') else 'UTF-8'
                text = f'''<?xml version="1.0" encoding="{declaration}"?><document xmlns="{tool.W_STRICT}" xmlns:z="{tool.W_STRICT}"><ins z:author='Other &amp; Person' z:id="1"><r><t>Текст &#x41;</t></r></ins><del z:author=' ALEX TI ' z:id="2"/></document>'''
                bom = {'utf-16-le': b'\xff\xfe', 'utf-16-be': b'\xfe\xff', 'utf-8': b'\xef\xbb\xbf'}[encoding]
                source = package(bom + text.encode(encoding))
                result, report = tool.transform_package(source)
                self.assertEqual(independent_compare(self, source, result), 1)
                self.assertEqual(report['revision_authors_after'], {' ALEX TI ': 1, 'nix': 1})

    def test_nested_revision_inside_comment_keeps_comment_author(self):
        comments = doc('<w:comment w:id="5" w:author="Keep"><w:ins w:id="7" w:author="Change"/></w:comment>')
        source = package(doc(''), {'word/comments.xml': comments})
        result, report = tool.transform_package(source)
        self.assertEqual(independent_compare(self, source, result), 1)
        self.assertEqual(report['comments']['authors_after'], {'Keep': 1})

    def test_unknown_author_or_missing_revision_author_refused(self):
        for body in ('<w:unknown w:author="Other"/>', '<w:ins w:id="1"/>'):
            with self.subTest(body=body), self.assertRaises(ValueError):
                tool.transform_package(package(doc(body)))

    def test_dtd_refused(self):
        data = b'<!DOCTYPE document [<!ENTITY x "bad">]><document/>'
        with self.assertRaises(ValueError):
            tool.transform_package(package(data))

    def test_idempotent_payloads(self):
        first, _ = tool.transform_package(package(doc('<w:ins w:author="Other"/>')))
        second, report = tool.transform_package(first)
        self.assertEqual(first, second)
        self.assertEqual(report['changed_author_attributes'], 0)

    def test_output_input_and_hash_guards(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix='rename_author_test_') as folder:
            folder = Path(folder)
            source = folder / 'input.docx'
            original = package(doc('<w:ins w:author="Other"/>'))
            source.write_bytes(original)
            with self.assertRaises(ValueError):
                tool.run(source, source, folder / 'audit.json')
            with self.assertRaises(ValueError):
                tool.run(source, folder / 'output.docx', folder / 'audit.json', '0' * 64)
            self.assertFalse((folder / 'output.docx').exists())
            target = folder / 'occupied.docx'
            target.write_bytes(b'keep')
            with self.assertRaises(FileExistsError):
                tool.run(source, target, folder / 'audit.json')
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(target.read_bytes(), b'keep')


if __name__ == '__main__':
    unittest.main(verbosity=2)
