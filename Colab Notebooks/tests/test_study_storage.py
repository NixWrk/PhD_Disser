"""Archive checks use only temporary fixtures and no external files."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from tools.compare_study_storage import (compare_documents, compare_tree,
                                         code_signatures, frame_info, september)


class StorageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_sections_and_same_name(self):
        a,b = self.root/"a",self.root/"b"
        for p in (a,b):
            (p/"selected").mkdir(parents=True)
            (p/"selected"/"old.pdf").write_bytes(p.name.encode())
            (p/"selected"/"common").write_bytes(b"same")
        (a/"only").mkdir()
        (a/"selected"/"renamed").write_bytes(b"b")
        (b/"selected"/"~$lock").write_bytes(b"ignored")
        self.assertEqual(compare_tree(a,b)["local_only"], ["only"])
        skipped = []
        rows = compare_documents(dict(academic=a,nextcloud=b,code=a,
                                      selected=["selected"],other_search=[]),skipped)
        items = {Path(r["relative"]).name:r for r in rows["nextcloud"]}
        self.assertEqual(len(skipped),1)
        self.assertEqual(items["common"]["status"],"same")
        self.assertEqual(items["old.pdf"]["status"],"different")
        self.assertEqual(items["old.pdf"]["matches"],[str(a/"selected"/"renamed")])

    def test_notebooks_are_not_equal_based_on_cells(self):
        for name in ("one","two"):
            note = {"cells":[{"cell_type":"code","source":["x=1"]},
                             {"cell_type":"markdown","source":[name]}]}
            (self.root/(name+".ipynb")).write_text(json.dumps(note),encoding="utf-8")
        (self.root/"invalid.ipynb").write_bytes(b"{")
        skipped=[]
        rows = {p.stem:(h,n) for p,_,h,n,_ in code_signatures(self.root,skipped)}
        self.assertNotEqual(rows["one"][0],rows["two"][0])
        self.assertEqual(rows["one"][1],rows["two"][1])
        self.assertIsNone(rows["invalid"][1])
        self.assertEqual(len(skipped),1)

    def test_blocks_and_missing_file(self):
        p=self.root/"one.eit"
        header=(b"\nDate: 01.01.2000\nTime: 10:00:00.500\nFramerate [Hz]: 20\n"
                b"Frequency [kHz]: 79.505\nAmplitude [uA]: 7234\n")
        data=bytearray(struct.pack("<II",51,len(header)+8)+header)
        for counter in (65535,0,2):
            block=bytearray(5495)
            struct.pack_into("<H",block,5491,counter)
            data.extend(block)
        p.write_bytes(data+b"\0"*8)
        row=frame_info(p)
        self.assertEqual((row["frames"],row["trailing_bytes"],row["jumps"]),(3,8,1))
        (self.root/"note.md").write_text(
            "| 01 | `one.eit` | 10:00:00 | ... | 4 |\n| 02 | two.eit | 10:00:00 | ... | 4 |\n",
            encoding="utf-8")
        result=september(self.root,{"eit_protocol":"note.md"})
        self.assertFalse(result["recordings"]["one.eit"]["matches_protocol"])
        self.assertEqual(result["missing"],["two.eit"])
        p.write_bytes(struct.pack("<II",52,0))
        with self.assertRaises(ValueError):
            frame_info(p)


if __name__=="__main__":
    unittest.main()
