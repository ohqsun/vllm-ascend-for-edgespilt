# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
from html.parser import HTMLParser
from pathlib import Path

from examples.disaggregated.edge_cloud.trace_viewer.build_cut_placement import build


class ScriptBlocks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = {}
        self.current = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script":
            if "src" in attrs:
                raise AssertionError("standalone report requires an external script")
            self.current = attrs.get("id")

    def handle_data(self, data):
        if self.current:
            self.blocks[self.current] = data

    def handle_endtag(self, tag):
        if tag == "script":
            self.current = None


def test_two_run_blocks_keep_their_own_fingerprints_and_replay_ids():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        metrics = dict.fromkeys(
            ("ttft_p95_ms", "itl_p95_ms", "cloud_s", "wall_s", "arrival_p95_ms", "arrival_max_ms"), 1
        )
        rows = []
        for i, (condition, source, block, rep, pair) in enumerate(
            (
                ("single", "single-a", "a", 1, 1),
                ("hetero", "hetero-b", "b", 1, 3),
                ("native", "native1024", "history", 3, 3),
            )
        ):
            rows.append(
                {
                    **metrics,
                    "condition": condition,
                    "run": f"{source}/r{rep}",
                    "source": source,
                    "block": block,
                    "rep": rep,
                    "pair": pair,
                    "sha256": str(i),
                    "accuracy": {"exact_sequences": 64},
                    "eligible": True,
                }
            )
            (root / f"{source}-r{rep}.b64").write_text(str(i), encoding="ascii")
        summary = {
            "rounds": rows,
            "cases": {},
            "included_pairs": [3],
            "normalized_trace_sha256": "manifest",
            "native_archive": "../previous/raw/native1024.tar.gz",
        }
        (root / "summary.json").write_text(json.dumps(summary), encoding="utf8")
        (root / "schedule.log").write_text(
            "2026-11-26T10:00:00+08:00 START single-c\n"
            "2026-11-26T10:01:00+08:00 DONE single-c\n"
            "2026-11-26T10:02:00+08:00 START hetero-c\n",
            encoding="utf8",
        )
        build(root, root, root / "index.html")
        parser = ScriptBlocks()
        parser.feed((root / "index.html").read_text(encoding="utf8"))
        result = json.loads(parser.blocks["placement-data"])
        assert result["orderByBlock"] == {"c": ["single", "hetero"]}
        hetero, single, native = result["rows"]
        assert (hetero["round"], hetero["run"], hetero["selected"]) == (3, "hetero-b/r1", True)
        assert not single["selected"] and not native["selected"]
        assert native["archive"] == summary["native_archive"]
        assert result["resourceComparison"]["match"]["hetero"] == "single"
        for i, row in enumerate(result["rows"]):
            assert parser.blocks[f"resource-{i}"] == row["sha256"]
