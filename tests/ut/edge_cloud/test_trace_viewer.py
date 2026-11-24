# SPDX-License-Identifier: Apache-2.0
import base64
import gzip
import json
import re
import tempfile
import unittest
from pathlib import Path

from examples.disaggregated.edge_cloud.trace_viewer.build import bundle


class TimelineBundleTest(unittest.TestCase):
    def test_portable_bundle_preserves_measured_inputs_and_rejects_unpaired_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            prior = directory / "prior.json"
            comparisons = directory / "comparisons.json"
            output = directory / "index.html"
            prior.write_text("{}")
            comparisons.write_text(json.dumps({f"40rps-d{delay}-r1": {} for delay in (0, 10)}))
            for delay in (0, 10):
                for backend in ("fixed-ab", "native"):
                    data = {"schema": 1, "backend": backend, "tp": 4, "cuts": [2, 4, 6, 8],
                            "requests": [{"prompt": 128, "tokens": list(range(128))}] * 64,
                            "trace_sha256": f"trace-{delay}"}
                    path = directory / f"{backend}-40rps-d{delay}-r1.json.gz"
                    path.write_bytes(gzip.compress(json.dumps(data).encode()))
            bundle(directory, prior, comparisons, output)
            html = output.read_text(encoding="utf-8")
            payloads = re.findall(r'<script type="application/octet-stream" id="data-([^"]+)">([^<]+)</script>', html)
            self.assertEqual(len(payloads), 4)
            for key, payload in payloads:
                self.assertEqual(gzip.decompress(base64.b64decode(payload)),
                                 gzip.decompress((directory / f"{key}.json.gz").read_bytes()))
            data["trace_sha256"] = "different"
            path.write_bytes(gzip.compress(json.dumps(data).encode()))
            with self.assertRaisesRegex(ValueError, "same trace"):
                bundle(directory, prior, comparisons, output)


if __name__ == "__main__":
    unittest.main()
