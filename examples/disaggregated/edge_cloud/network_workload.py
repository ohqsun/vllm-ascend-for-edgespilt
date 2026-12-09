# SPDX-License-Identifier: Apache-2.0
"""Balanced arithmetic-sequence completions at two offered arrival rates."""

import json


WAVES = 16
OUTPUT_TOKENS = 8
WAVE_INTERVAL_MS = {"4rps": 1000, "40rps": 100}


def sequence_prompts(tokenizer, prompt_tokens=None):
    prompts = []
    if prompt_tokens is not None:
        context = tokenizer.encode(
            "Each example is a sequence of integers with a constant difference. "
            "Read the final four numbers and continue the series, separated by commas. ",
            add_special_tokens=False)
    for index in range(WAVES):
        start, stride = index + 1, 1 + index % 4
        text = ", ".join(str(start + i * stride) for i in range(4)) + ","
        ids = tokenizer.encode(text, add_special_tokens=False)
        if prompt_tokens is not None:
            suffix = tokenizer.encode("\nContinue the sequence:\n" + text, add_special_tokens=False)
            remaining = prompt_tokens - len(suffix)
            if remaining < 0 or not context:
                raise ValueError("cannot fit the sequence prompt at the requested token length")
            ids = (context * (remaining // len(context) + 1))[:remaining] + suffix
            text = tokenizer.decode(ids)
        prompts.append({"text": text, "prompt_ids": ids, "next_integer": start + 4 * stride})
    return prompts


def write_traces(directory, tokenizer, cuts, *, prompt_tokens=None, output_tokens=OUTPUT_TOKENS, rates=None):
    prompts = sequence_prompts(tokenizer, prompt_tokens)
    traces, expected = {}, {}
    for rate in WAVE_INTERVAL_MS if rates is None else rates:
        interval = WAVE_INTERVAL_MS[rate]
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
                           "prompt_ids": prompt["prompt_ids"], "max_tokens": output_tokens,
                           "temperature": 0, "seed": 0, "ignore_eos": True}
                    file.write(json.dumps(row, separators=(",", ":")) + "\n")
                    expected[name] = prompt["next_integer"]
        traces[rate] = path
    (directory / "tasks.json").write_text(json.dumps(prompts, indent=2), encoding="utf-8")
    return traces, expected
