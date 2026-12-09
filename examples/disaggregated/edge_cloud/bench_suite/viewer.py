# SPDX-License-Identifier: Apache-2.0
"""Assemble the standalone HTML without embedding any measurements."""

from pathlib import Path

HERE = Path(__file__).resolve().parent


def build_viewer(target):
    template = (HERE / "view.html").read_text(encoding="utf-8")
    for marker, source in (("/* DEFAULT_CONFIG */", HERE / "default.json"),
                           ("/* TIMELINE */", HERE.parent / "trace_viewer/timeline.js"),
                           ("/* CONTROLS */", HERE / "view.js")):
        template = template.replace(marker, source.read_text(encoding="utf-8"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(template, encoding="utf-8")
