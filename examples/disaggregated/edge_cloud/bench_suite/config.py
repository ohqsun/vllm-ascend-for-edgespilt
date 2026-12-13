# SPDX-License-Identifier: Apache-2.0
"""Reproducible offered workload and single-host experiment configuration."""

import json
import math
import re
import shutil
from pathlib import Path

from ..network_workload import sequence_prompts


def fields(obj, required, optional=()):
    if not isinstance(obj, dict) or not set(required) <= obj.keys() <= set(required) | set(optional):
        raise ValueError(f"expected fields {required}, optional {optional}, got {list(obj)}")


def integer(value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected integer >= {minimum}, got {value}")


def number(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"expected finite nonnegative number, got {value}")


def validate(c):
    fields(c, "schema name model dtype memory_fraction client_cuts edge_groups cloud_devices layout workload one_way_ms warmup_tokens repeats timeout_s cases".split(),
           ["physical_cloud"])
    if c["schema"] != 1 or not all(isinstance(c[k], str) and c[k] for k in ("name", "model", "dtype")):
        raise ValueError("invalid schema, name, model, or dtype")
    number(c["memory_fraction"])
    if not 0 < c["memory_fraction"] <= 1:
        raise ValueError("memory_fraction must be in (0,1]")
    for key in ("repeats", "timeout_s", "warmup_tokens"):
        integer(c[key], 0 if key == "warmup_tokens" else 1)
    cuts = c["layout"]["cuts"]
    for cut in cuts:
        integer(cut)
    if not cuts or cuts != sorted(set(cuts)) or not c["client_cuts"] or not set(c["client_cuts"]) <= set(cuts):
        raise ValueError("invalid layout or client cuts")
    assigned, devices = [], list(c["cloud_devices"])
    if not devices:
        raise ValueError("cloud_devices is empty")
    if "physical_cloud" in c:
        physical = c["physical_cloud"]
        if len(set(physical)) != len(devices) or len(physical) != len(devices):
            raise ValueError("physical_cloud must name one distinct physical card per cloud rank")
        for card in physical:
            integer(card, 0)
    for g in c["edge_groups"]:
        fields(g, ["device", "cuts"])
        if not g["cuts"]:
            raise ValueError("empty edge group")
        assigned.extend(g["cuts"])
        devices.append(g["device"])
    for device in devices:
        integer(device, 0)
    native_only = all(case.get("backend") == "native" for case in c["cases"])
    if ((assigned or not native_only) and sorted(assigned) != cuts) or len(set(devices)) != len(devices):
        raise ValueError("assign each cut to one edge group and use distinct visible devices")
    def capacities(layout):
        for key in ("tokens", "sequences"):
            values = layout[key]
            if len(values) != len(cuts) or values != sorted(values):
                raise ValueError(f"{key} needs one nondecreasing limit per cut")
            for value in values:
                integer(value)
        if len(set(layout["tokens"])) != len(cuts):
            raise ValueError("stage token limits must strictly increase")
    capacities(c["layout"])
    delays = c["one_way_ms"]
    if not delays or len(set(delays)) != len(delays):
        raise ValueError("provide distinct one_way_ms values")
    for delay in delays:
        number(delay)
    check_workload(c)
    ids = set()
    for case in c["cases"]:
        backend = case["backend"]
        options = ["native_mode"] if backend == "native" else ["cloud_layout", "prefix_batch", "tail_batch", "ingress_batch", "prefill_chunk"]
        fields(case, ["id", "backend"], options)
        if backend not in ("native", "fixed-ab") or case.get("native_mode", "eager") not in ("eager", "graph"):
            raise ValueError("unsupported backend or native mode")
        name = case["id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or name.lower() in ids:
            raise ValueError(f"invalid or duplicate case id: {name}")
        ids.add(name.lower())
        for k in ("prefix_batch", "tail_batch", "ingress_batch", "prefill_chunk"):
            if k in case:
                integer(case[k])
        shared = {"cuts", "max_model_len", "block_size"}
        if shared.intersection(case.get("cloud_layout", {})):
            raise ValueError(f"set shared model dimensions in layout: {shared}")
        edge = c["layout"]
        cloud = edge | case.get("cloud_layout", {})
        capacities(cloud)
        if edge.get("upload_tokens", edge["tokens"]) != cloud.get("upload_tokens", cloud["tokens"]):
            raise ValueError("edge and cloud upload_tokens must match")
    if not ids:
        raise ValueError("at least one case is required")


def check_workload(c):
    w = c["workload"]
    if "trace_file" in w:
        fields(w, ["trace_file"])
        return len(custom_rows(c))
    fields(w, "requests_per_client prompt_tokens output_tokens wave_interval_ms slot_interval_ms".split())
    counts = w["requests_per_client"]
    if len(counts) != len(c["client_cuts"]) or not any(counts):
        raise ValueError("provide counts for all logical clients, including idle clients")
    for count in counts:
        integer(count, 0)
    for key in ("prompt_tokens", "output_tokens"):
        integer(w[key])
    for key in ("wave_interval_ms", "slot_interval_ms"):
        number(w[key])
    if w["prompt_tokens"] + max(w["output_tokens"], c["warmup_tokens"]) > c["layout"]["max_model_len"]:
        raise ValueError("prompt + generated tokens exceed max_model_len")
    return sum(counts)


def custom_rows(c):
    names, rows = set(), []
    cuts = {f"edge{i}": cut for i, cut in enumerate(c["client_cuts"], 1)}
    with Path(c["workload"]["trace_file"]).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            fields(row, ["request", "at_ms", "cut", "edge", "prompt_ids", "max_tokens", "ignore_eos"],
                   ["temperature", "seed", "ttft_ms", "itl_ms"])
            name = row["request"]
            if not isinstance(name, str) or not name or name in names or cuts.get(row["edge"]) != row["cut"]:
                raise ValueError(f"duplicate request or invalid route: {name}")
            if row["ignore_eos"] is not True or not isinstance(row["prompt_ids"], list) or not row["prompt_ids"]:
                raise ValueError("benchmark traces need prompt_ids and ignore_eos=true for fixed work")
            for token in row["prompt_ids"]:
                integer(token, 0)
            integer(row["max_tokens"])
            number(row["at_ms"])
            if len(row["prompt_ids"]) + max(row["max_tokens"], c["warmup_tokens"]) > c["layout"]["max_model_len"]:
                raise ValueError(f"context exceeds max_model_len: {name}")
            names.add(name)
            rows.append(row)
    if not rows:
        raise ValueError("empty workload")
    return rows


def make_workload(c, tokenizer, root):
    w = c["workload"]
    if "trace_file" in w:
        rows = custom_rows(c)
        shutil.copyfile(w["trace_file"], root / "trace.jsonl")
        first = {}
        for row in sorted(rows, key=lambda r: r["at_ms"]):
            first.setdefault(row["edge"], row)
        with (root / "warmup.jsonl").open("x", encoding="utf-8") as out:
            if c["warmup_tokens"]:
                for row in first.values():
                    out.write(json.dumps(dict(row, max_tokens=c["warmup_tokens"], at_ms=0)) + "\n")
        return dict.fromkeys(r["request"] for r in rows)
    prompts = sequence_prompts(tokenizer, w["prompt_tokens"])
    counts = w["requests_per_client"]
    rows, warmup, expected = [], [], {}
    for wave in range(max(counts)):
        for slot in range(len(counts)):
            edge = (wave + slot) % len(counts)
            if wave >= counts[edge]:
                continue
            index = (wave + 4 * edge) % len(prompts)
            prompt = prompts[index]
            name = f"edge{edge + 1}-task{index + 1:02d}"
            if wave >= len(prompts):
                name += f"-w{wave}"
            row = {"request": name, "at_ms": wave * w["wave_interval_ms"] + slot * w["slot_interval_ms"],
                   "edge": f"edge{edge + 1}", "cut": c["client_cuts"][edge],
                   "prompt_ids": prompt["prompt_ids"], "max_tokens": w["output_tokens"],
                   "temperature": 0, "seed": 0, "ignore_eos": True}
            expected[name] = prompt["next_integer"]
            rows.append(row)
            if wave == 0 and c["warmup_tokens"]:
                warmup.append(dict(row, max_tokens=c["warmup_tokens"]))
    for filename, data in (("trace.jsonl", rows), ("warmup.jsonl", warmup)):
        with (root / filename).open("x", encoding="utf-8", newline="\n") as out:
            for row in sorted(data, key=lambda r: r["at_ms"]):
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
    return expected
