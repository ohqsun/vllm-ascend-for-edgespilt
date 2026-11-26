# SPDX-License-Identifier: Apache-2.0
import json
from collections import Counter

from examples.disaggregated.edge_cloud.network_workload import write_traces


def test_balanced_tasks_and_arrival_order(tmp_path):
    class Tokenizer:
        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return list(text.encode())

    cuts = [2, 4, 6, 8]
    traces, expected = write_traces(tmp_path, Tokenizer(), cuts)
    contents = []
    for rate, path in traces.items():
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert Counter(row["cut"] for row in rows) == {c: 16 for c in cuts}
        assert len(expected) == len({r["request"] for r in rows}) == 64
        assert [r["at_ms"] for r in rows] == sorted(r["at_ms"] for r in rows)
        assert rows[4]["at_ms"] == (1000 if rate == "4rps" else 100)
        assert Counter(r["cut"] for r in rows[::4]) == {c: 4 for c in cuts}
        for c in cuts:
            assert len({tuple(r["prompt_ids"]) for r in rows if r["cut"] == c}) == 16
        contents.append([{k: v for k, v in r.items() if k != "at_ms"} for r in rows])
    assert contents[0] == contents[1]


def test_fixed_input_and_output_lengths(tmp_path):
    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(text.encode())

        def decode(self, ids):
            return bytes(ids).decode()

    traces, _ = write_traces(tmp_path, Tokenizer(), [2, 4, 6, 8], prompt_tokens=128,
                            output_tokens=128, rates=["40rps"])
    rows = [json.loads(line) for line in traces["40rps"].read_text().splitlines()]
    assert len(rows) == 64 and all(len(r["prompt_ids"]) == r["max_tokens"] == 128 for r in rows)
    assert rows[-1]["at_ms"] == 1506 and rows[0]["prompt_ids"][-12:] == list(b"\n1, 2, 3, 4,")

    uniform = tmp_path / "uniform"
    uniform.mkdir()
    same, _ = write_traces(uniform, Tokenizer(), [2, 2, 2, 2], prompt_tokens=128,
                           output_tokens=128, rates=["40rps"])
    fixed = [json.loads(line) for line in same["40rps"].read_text().splitlines()]
    assert fixed == [{**r, "cut": 2} for r in rows]
    assert Counter(r["edge"] for r in fixed) == {f"edge{i}": 16 for i in range(1, 5)}
