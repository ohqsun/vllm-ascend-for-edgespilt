# SPDX-License-Identifier: Apache-2.0
"""Balanced arithmetic-sequence completions at two offered arrival rates."""

import json


WAVES = 16
OUTPUT_TOKENS = 8
WAVE_INTERVAL_MS = {"4rps": 1000, "40rps": 100}


def write_traces(directory, tokenizer, cuts):
    prompts = []
    for index in range(WAVES):
        start, stride = index + 1, 1 + index % 4
        text = ", ".join(str(start + i * stride) for i in range(4)) + ","
        prompts.append({"text": text, "prompt_ids": tokenizer.encode(text, add_special_tokens=False),
                        "next_integer": start + 4 * stride})
    traces, expected = {}, {}
    for rate, interval in WAVE_INTERVAL_MS.items():
        path = directory / f"trace-{rate}.jsonl"
        with path.open("x", encoding="utf-8") as file:
            for wave in range(WAVES):
                for slot in range(len(cuts)):
                    edge = (wave + slot) % len(cuts)
                    index = (wave + 4 * edge) % WAVES
                    prompt = prompts[index]
                    name = f"edge{edge + 1}-task{index + 1:02d}"
                    row = {"request": name, "at_ms": wave * interval + 2 * slot,
                           "edge": f"edge{edge + 1}", "cut": cuts[edge],
                           "prompt_ids": prompt["prompt_ids"], "max_tokens": OUTPUT_TOKENS,
                           "temperature": 0, "seed": 0, "ignore_eos": True}
                    file.write(json.dumps(row, separators=(",", ":")) + "\n")
                    expected[name] = prompt["next_integer"]
        traces[rate] = path
    (directory / "tasks.json").write_text(json.dumps(prompts, indent=2), encoding="utf-8")
    return traces, expected
