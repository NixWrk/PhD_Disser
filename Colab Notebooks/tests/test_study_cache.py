"""Synthetic, disposable files only. No archive or study data required."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import study_cache as sc


class StudyCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "archive" / "scan.stl"
        self.src.parent.mkdir()
        self.data = b"\x00\xff\r\n" * 300_000
        self.key = hashlib.sha256(self.data).hexdigest()
        self.cache = self.root / "private" / "cache"
        self.local = self.root / "renamed.stl"
        self.target = self.cache / self.key

    def resolve(self, **kw):
        return sc.resolve(self.src, self.key, self.cache, [self.local], **kw)

    def test_local_then_cache_without_archive_probe(self):
        self.local.write_bytes(self.data)

        def guarded(method):
            def call(path, *args, **kwargs):
                self.assertNotIn(self.src.parent, (path, *path.parents))
                return method(path, *args, **kwargs)
            return call

        with patch.multiple(Path, stat=guarded(Path.stat), lstat=guarded(Path.lstat),
                            open=guarded(Path.open), resolve=guarded(Path.resolve)):
            self.assertEqual(self.resolve(), self.local)
            self.assertFalse(self.cache.exists())
            self.cache.mkdir(parents=True)
            self.target.write_bytes(self.data)
            self.assertEqual(self.resolve(), self.local)
            self.local.write_bytes(b"other version")
            self.assertEqual(self.resolve(), self.target)
            self.assertEqual(self.resolve(offline=True), self.target)
            self.assertEqual(self.local.read_bytes(), b"other version")

    def test_offline_miss_does_not_read_or_write(self):
        self.src.write_bytes(self.data)
        with patch.object(Path, "open", side_effect=AssertionError), self.assertRaises(FileNotFoundError):
            sc.resolve(self.src, self.key, self.cache, [self.src, self.local], offline=True)
        self.assertFalse(self.cache.parent.exists())

    def test_copy_once_and_reuse_under_another_name(self):
        self.src.write_bytes(self.data)
        self.local.write_bytes(b"user")
        with patch.object(sc.shutil, "copyfileobj", wraps=sc.shutil.copyfileobj) as copy:
            path = sc.resolve(self.src, self.key.upper(), self.cache, [self.local])
            self.assertEqual(path, self.target)
            self.assertEqual(sc.resolve(self.src.with_suffix(".bin"), self.key, self.cache, []), path)
            copy.assert_called_once()
        self.assertEqual(path.read_bytes(), self.data)
        self.assertFalse(path.samefile(self.src))
        self.assertEqual(self.local.read_bytes(), b"user")
        self.assertEqual(list(self.src.parent.iterdir()), [self.src])
        self.assertEqual(list(self.cache.iterdir()), [path])

    def test_wrong_digest_and_interrupted_copy_leave_no_partial_file(self):
        self.src.write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.resolve()
        with patch.object(sc.shutil, "copyfileobj", side_effect=OSError), self.assertRaises(OSError):
            self.resolve()
        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertEqual(self.src.read_bytes(), b"unexpected")

    def test_change_during_copy_prevents_publication(self):
        self.src.write_bytes(self.data)
        copy = sc.shutil.copyfileobj

        def mutate_after_read(src, tmp, **kwargs):
            copy(src, tmp, **kwargs)
            with self.src.open("ab") as writer:
                writer.write(b"changed")

        with patch.object(sc.shutil, "copyfileobj", mutate_after_read):
            with self.assertRaisesRegex(ValueError, "changed during read"):
                self.resolve()
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_existing_wrong_cache_object_is_preserved(self):
        self.cache.mkdir(parents=True)
        self.target.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.resolve()
        self.assertEqual(self.target.read_bytes(), b"other")

    def test_competing_publisher(self):
        self.src.write_bytes(self.data)
        link = os.link

        def race(staged, target):
            self.assertEqual(staged.parent, self.cache)
            self.assertEqual(staged.read_bytes(), self.data)
            with target.open("xb") as f:
                f.write(winner)
            link(staged, target)

        with patch.object(sc.os, "link", race):
            winner = b"someone else's file"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.resolve()
            self.assertEqual(self.target.read_bytes(), winner)
            self.cache = self.root / "second"
            winner = self.data
            self.assertEqual(self.resolve(), self.cache / self.key)
            self.assertEqual(len(list(self.cache.iterdir())), 1)

    def test_bad_keys_and_paths(self):
        self.src.write_bytes(self.data)
        for key in ("", "a" * 63, "g" * 64, self.key + "\n", "../" + self.key):
            with self.subTest(key=key), self.assertRaises(ValueError):
                sc.resolve(self.src, key, self.cache, [])
        for cache in (self.src, self.src.parent, self.root / ".." / "bad"):
            with self.subTest(cache=cache), self.assertRaises(ValueError):
                sc.resolve(self.src, self.key, cache, [])
        with self.assertRaises(ValueError):
            sc.resolve(self.src.parent, self.key, self.cache, [])
        self.assertFalse(self.cache.exists())
        self.assertEqual(list(self.src.parent.iterdir()), [self.src])

    def test_linked_parent_for_local_source_and_cache(self):
        self.src.write_bytes(self.data)
        alias = self.root / "alias"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(self.src.parent), str(alias))
        else:
            alias.symlink_to(self.src.parent, target_is_directory=True)
        indirect = alias / self.src.name
        with self.assertRaises(FileNotFoundError):
            sc.resolve(self.src, self.key, self.cache, [indirect], offline=True)
        with self.assertRaises(ValueError):
            sc.resolve(indirect, self.key, self.cache, [])
        with self.assertRaises(ValueError):
            sc.resolve(self.src, self.key, alias / "new", [])
        self.assertFalse((self.src.parent / "new").exists())

    @unittest.skipUnless(os.name == "nt", "Windows path rules")
    def test_remote_and_device_paths_are_not_local(self):
        bad = [Path(p) for p in (r"Z:\archive", r"\\server\share\cache", "D:relative",
                                  r"D:\NUL.stl", r"D:\data:stream", r"\\?\D:\cache")]
        with patch.object(Path, "lstat", side_effect=AssertionError):
            for path in bad:
                with self.subTest(path=path), self.assertRaises(ValueError):
                    sc.resolve(self.src, self.key, path, [], offline=True)

    def test_skip_placeholder_in_local_list(self):
        self.local.write_bytes(self.data)
        placeholder = self.root / "cloud.stl"
        placeholder.write_bytes(self.data)
        lstat = Path.lstat

        def marked(path):
            if path == placeholder:
                return SimpleNamespace(st_mode=lstat(path).st_mode, st_file_attributes=0x400000)
            return lstat(path)

        with patch.object(Path, "lstat", marked):
            found = sc.resolve(self.src, self.key, self.cache, [placeholder, self.local])
        self.assertEqual(found, self.local)

    def test_placeholder_flags_before_open(self):
        self.src.write_bytes(self.data)
        lstat = Path.lstat

        def marked(path):
            info = lstat(path)
            if path == blocked:
                return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=flag)
            return info

        for flag in (0x400, 0x1000, 0x40000, 0x400000):
            for blocked in (self.src, self.src.parent):
                with self.subTest(flag=flag, path=blocked), patch.object(Path, "lstat", marked), \
                        patch.object(Path, "open", side_effect=AssertionError), self.assertRaises(ValueError):
                    self.resolve()

    def test_cli(self):
        self.local.write_bytes(self.data)
        args = [sys.executable, "-B", "-X", "utf8", sc.__file__, "--offline",
                "--source", self.src, "--cache", self.cache, "--sha256", self.key]
        hit = subprocess.run([*args, "--local", self.src, "--local", self.local],
                             capture_output=True, encoding="utf-8", check=True)
        self.assertEqual(hit.stdout.strip(), str(self.local))
        miss = subprocess.run(args, capture_output=True, encoding="utf-8")
        self.assertEqual(miss.returncode, 2)
        self.assertIn("offline", miss.stderr)
        self.assertFalse(self.cache.exists())


if __name__ == "__main__":
    unittest.main()
