# SPDX-License-Identifier: Apache-2.0
"""Unified single-host Ascend benchmark and portable timeline CLI."""

import argparse
import json
from pathlib import Path

from .bench_suite.config import check_workload, validate
from .bench_suite.results import export_case
from .bench_suite.viewer import build_viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("run", "check"):
        p = sub.add_parser(name)
        p.add_argument("config", type=Path)
        p.add_argument("--model", help="override the local checkpoint path")
        if name == "run":
            p.add_argument("output", type=Path, help="new directory; existing runs are preserved")
    p = sub.add_parser("export", help="rebuild measured replays from suite or historical case logs")
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p = sub.add_parser("viewer", help="build the offline HTML")
    p.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.cmd == "viewer":
        build_viewer(args.output)
    elif args.cmd == "export":
        if (args.root / "design.json").exists():
            export_case(args.root, args.output)
        else:
            cases = json.loads((args.root / "config.json").read_bytes())["cases"]
            for case in cases:
                export_case(args.root / "cases" / case["id"], args.output)
    else:
        c = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if "trace_file" in c["workload"]:
            c["workload"]["trace_file"] = str((args.config.parent / c["workload"]["trace_file"]).resolve())
        if args.model:
            c["model"] = args.model
        validate(c)
        if args.cmd == "run":
            from .bench_suite.runner import run
            run(c, args.output.resolve())
            build_viewer(args.output / "results" / "timeline.html")
        else:
            trials = len(c["cases"]) * len(c["one_way_ms"]) * c["repeats"]
            print(f"{c['name']}: {check_workload(c)} requests per replay, "
                  f"{trials} measured replays, TP{len(c['cloud_devices'])}")


if __name__ == "__main__":
    main()
