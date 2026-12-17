"""Offline checks for restore_base.py. No W&B install, credentials or real model required."""
import base64
from contextlib import redirect_stdout
import hashlib
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import restore_base as base


class RestoreTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp")))
        self.target = self.root / "models" / base.MODEL
        self.files = {
            base.TRACKER: b"release",
            "release/.metadata": b"local test metadata",
            "release/metadata.json": b'{"sharded_backend":"torch_dist"}',
            "release/__0_0.distcp": b"local test weights",
        }
        self.assertEqual(set(base.SIZES), set(self.files))
        self.assertEqual(sum(base.SIZES.values()), 71_108_425_076)
        self.enterContext(patch.dict(base.SIZES, {k: len(v) for k, v in self.files.items()}))
        self.entries = {
            k: SimpleNamespace(size=len(v), ref=None, digest=self.digest(v)) for k, v in self.files.items()
        }
        self.artifact = SimpleNamespace(
            version="v0", type="model", digest=base.ARTIFACT_DIGEST, manifest=SimpleNamespace(entries=self.entries),
            download=Mock(side_effect=self.download),
        )
        self.api = Mock()
        self.api.artifact.return_value = self.artifact
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    @staticmethod
    def digest(data):
        return base64.b64encode(hashlib.md5(data, usedforsecurity=False).digest()).decode()

    def download(self, *, root, skip_cache):
        self.assertTrue(skip_cache)
        stage = Path(root)
        self.assertEqual(stage.parent, self.target.parent)
        self.assertNotEqual(stage, self.target)
        self.assertEqual(os.listdir(stage), [])
        (stage / "release").mkdir()
        for key, data in self.files.items():
            (stage / key).write_bytes(data)

    def test_cli(self):
        fake = SimpleNamespace(__version__="0.23.1", Api=Mock(return_value=self.api))
        self.enterContext(patch.dict("sys.modules", wandb=fake))
        self.enterContext(patch("sys.argv", ["restore_base.py", "--root", str(self.root)]))
        self.enterContext(patch("restore_base.netrc.netrc"))
        self.enterContext(patch.dict(os.environ, WANDB_API_KEY="private-test-value", WANDB_MODE="offline"))
        self.addCleanup(os.umask, os.umask(0o077))
        base.main()
        self.assertNotIn("WANDB_API_KEY", os.environ)
        self.assertNotIn("private-test-value", self.output.getvalue())
        self.assertEqual(os.environ["WANDB_MODE"], "online")
        self.assertTrue(os.environ["WANDB_CACHE_DIR"].startswith("/tmp/"))
        self.api.artifact.assert_called_once_with(base.REF, type="model")
        for key, data in self.files.items():
            self.assertEqual((self.target / key).read_bytes(), data)
        with self.assertRaises(FileExistsError):
            base.restore(self.root, self.api)
        self.artifact.download.assert_called_once()

    def test_manifest(self):
        with patch.object(self.artifact, "digest", "wrong"):
            with self.assertRaises(ValueError):
                base.restore(self.root, self.api)
        for field, value in (("size", 0), ("ref", "external"), ("digest", "bad")):
            with self.subTest(field=field), patch.object(self.entries[base.TRACKER], field, value):
                with self.assertRaises(ValueError):
                    base.restore(self.root, self.api)
        self.entries["../untrusted"] = self.entries[base.TRACKER]
        with self.assertRaises(ValueError):
            base.restore(self.root, self.api)
        self.artifact.download.assert_not_called()

    def test_corrupt_download(self):
        self.files["release/__0_0.distcp"] = b"x" * len(self.files["release/__0_0.distcp"])
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            base.restore(self.root, self.api)
        self.assertFalse(self.target.exists())

    def test_inconsistent_metadata(self):
        for key in (base.TRACKER, "release/metadata.json"):
            data = self.files[key].replace(b"release", b"invalid").replace(b"torch_dist", b"other_dist")
            with self.subTest(key=key), patch.dict(self.files, {key: data}), patch.object(
                self.entries[key], "digest", self.digest(data)
            ):
                with self.assertRaisesRegex(ValueError, "tracker|backend"):
                    base.restore(self.root, self.api)
                self.assertFalse(self.target.exists())

    def test_concurrent_publication(self):
        def race(**kwargs):
            self.download(**kwargs)
            self.target.mkdir()

        self.artifact.download.side_effect = race
        with self.assertRaises(FileExistsError):
            base.restore(self.root, self.api)
        self.assertEqual(os.listdir(self.target), [])


if __name__ == "__main__":
    unittest.main()
