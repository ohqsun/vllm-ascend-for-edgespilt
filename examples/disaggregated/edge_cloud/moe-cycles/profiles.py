# SPDX-License-Identifier: Apache-2.0
"""Materialize a matched pair of layouts without installing torch or vLLM."""

import argparse
import json
from pathlib import Path

CATALOG = Path(__file__).with_suffix(".json")


def resolve(catalog, key):
    active = set()
    chain = []
    current = key
    while current != "b00":
        if current in active:
            raise ValueError("cycle in the profile catalog")
        active.add(current)
        change = catalog["profiles"][current]
        chain.append(change)
        current = change["parent"]
    result = {role: dict(options) for role, options in catalog["base"].items()}
    result["transport"] = {}
    for change in reversed(chain):
        settings = result[change["role"]]
        option = change["option"]
        if change["enabled"]:
            if option in settings:
                raise ValueError(f"{option} already enabled")
            settings[option] = True
        else:
            settings.pop(option)
    return result


def main():
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    profiles = catalog["profiles"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", choices=list(profiles))
    parser.add_argument("--output", type=Path, help="a new, empty experiment directory")
    args = parser.parse_args()
    if not args.name:
        if args.output:
            parser.error("a profile is required with --output")
        for key, item in profiles.items():
            print(key, item.get("parent", "-"), item["title"], sep="\t")
        return
    result = resolve(catalog, args.name)
    meta = dict(profile=args.name, **profiles[args.name], direct_tcp=result["transport"].get("direct_tcp", False),
                ingress_batch=16, edge_prefix_batch=16, edge_tail_batch=16)
    if not args.output:
        print(json.dumps({**result, "meta": meta}, ensure_ascii=False, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    for title, data in [("cloud", result["cloud"]), ("edge", result["edge"]), ("profile", meta)]:
        (args.output / f"{title}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
