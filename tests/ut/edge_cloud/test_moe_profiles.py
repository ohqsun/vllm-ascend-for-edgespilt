# SPDX-License-Identifier: Apache-2.0
"""All published 4+4 profiles should be accepted by the same service parser."""

import json
import runpy
from pathlib import Path

import msgspec

from vllm_ascend.edge_cloud.protocol import Layout


def test_moe_profiles():
    path = Path(__file__).resolve().parents[3] / "examples/disaggregated/edge_cloud/moe-cycles"
    profiles = runpy.run_path(str(path / "profiles.py"))
    catalog = json.loads((path / "profiles.json").read_text(encoding="utf-8"))
    for key, data in catalog["profiles"].items():
        result = profiles["resolve"](catalog, key)
        for role in ("cloud", "edge"):
            layout = msgspec.json.decode(msgspec.json.encode(result[role]), type=Layout)
            assert layout.cuts == (2, 4, 6, 8)
            assert layout.blocks == (1025 if role == "cloud" else 257)
            assert layout.decode_tokens == (16, 32, 48, 64)
        assert result["transport"].get("direct_tcp", False) == (key == "b24")
        if "parent" in data:
            parent = profiles["resolve"](catalog, data["parent"])
            diff = [(role, name) for role in result for name in result[role].keys() | parent[role].keys()
                    if result[role].get(name) != parent[role].get(name)]
            assert diff == [(data["role"], data["option"])]
