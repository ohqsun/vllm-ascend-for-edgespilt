# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from examples.disaggregated.edge_cloud.trace_viewer.package_batching import package


class PortablePackageTest(unittest.TestCase):
    def test_manifests_web_proof_and_partial_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "raw").mkdir()
            contents = {"raw/run.tar.gz": b"test", "runtime-source.tar.gz": b"runtime",
                        "analysis-source.tar.gz": b"analysis", "qualified-summary.json": b"{}",
                        "suffix-audit-all.json": b"{}", "source-ids.json": b"{}"}
            rows = []
            for name, data in contents.items():
                (root / name).write_bytes(data)
                rows.append(f"{hashlib.sha256(data).hexdigest()}  ./{name}")
            manifest = root / "SHA256SUMS"
            manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
            (root / "verification.json").write_text(json.dumps({"formal_replays": 3, "selected_formal_replays": 3,
                                                               "archives": 1}), encoding="utf-8")
            page = root / "index.html"
            page.write_bytes(b"offline html")
            output = root / "portable.zip"
            (root / "web-qa.json").write_text('{"page_sha256":"older-page"}', encoding="utf-8")
            package(root, page, output)
            with zipfile.ZipFile(output) as bundle:
                self.assertIsNone(bundle.testzip())
                self.assertNotIn("evidence/web-qa.json", bundle.namelist())
                self.assertEqual(bundle.read("index.html"), page.read_bytes())
                self.assertEqual(bundle.read("evidence/raw/run.tar.gz"), b"test")
            (root / "web-qa.json").write_text(json.dumps({"page_sha256": hashlib.sha256(page.read_bytes()).hexdigest()}))
            package(root, page, output)
            with zipfile.ZipFile(output) as bundle:
                self.assertIn("evidence/web-qa.json", bundle.namelist())
            saved = output.read_bytes()
            (root / "raw/run.tar.gz").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "checksum"):
                package(root, page, output)
            self.assertEqual(output.read_bytes(), saved)
