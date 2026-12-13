# SPDX-License-Identifier: Apache-2.0
import os

import pytest


def pytest_addoption(parser):
    group = parser.getgroup("Ascend edge/cloud target")
    group.addoption("--edge-cloud-model", help="Local unquantized Qwen3 or Qwen3 MoE checkpoint on the target")
    group.addoption(
        "--edge-cloud-devices",
        help="Card ordinals accepted by ASCEND_RT_VISIBLE_DEVICES in this environment, edge first",
    )
    group.addoption("--edge-cloud-native-mode", choices=("eager", "graph"), default="eager",
                    help="Use eager or FULL_DECODE_ONLY for the native comparison")
    group.addoption("--edge-cloud-tp", type=int, help="Run eager, graph and native tests on this cloud TP group")
    group.addoption("--edge-cloud-dtype", choices=("bfloat16", "float16"), default="bfloat16",
                    help="Serving precision for both the split path and native baseline")
    group.addoption("--edge-cloud-network-experiment", action="store_true",
                    help="Run the four-edge network and offered-load benchmark")
    group.addoption("--edge-cloud-128-timeline", action="store_true",
                    help="Measure one 40 request/s trace per delay with 128 input and 128 output tokens")
    group.addoption("--edge-cloud-chunk-case",
                    choices=("native", "one-default", "one-24", "one-16",
                             "batch-default", "batch-64", "batch-24", "batch-16"),
                    help="Run one 128/128 chunk and ingress condition on a shared native comparison trace")
    group.addoption("--edge-cloud-one-way-ms", type=float, default=10.0,
                    help="Added delay in each direction for the nonzero-delay benchmark condition")
    group.addoption("--edge-cloud-repeats", type=int, default=3,
                    help="Measured replays per condition following a warm-up")
    group.addoption("--edge-cloud-prefix-batch", type=int, default=1, help="Maximum requests per edge prefix call")
    group.addoption("--edge-cloud-tail-batch", type=int, default=1, help="Maximum requests per edge final-layer call")
    group.addoption("--edge-cloud-stage-tokens", nargs="+", type=int,
                    help="Cloud-only aggregate token budgets for A1, A2, A3 and B")
    group.addoption("--edge-cloud-stage-sequences", nargs="+", type=int,
                    help="Cloud-only aggregate sequence budgets for A1, A2, A3 and B")
    group.addoption("--edge-cloud-kv-resident-sessions", type=int,
                    help="Minimum full-context KV capacity on both split executors")
    group.addoption("--edge-cloud-edge-sequence-limit", type=int,
                    help="Override the edge executor's batch-width limit, independent of cloud capacities")
    group.addoption("--edge-cloud-entry-tokens", nargs="+", type=int,
                    help="Edge entry token budgets advertised to the cloud for individual uploads")
    group.addoption("--edge-cloud-layout-dir", help="Replay a deployment's paired edge.json and cloud.json layouts")
    group.addoption("--edge-cloud-fill-single-decode", action="store_true",
                    help="Benchmark waiting for a full single-suffix decode batch, with a 100 ms deadline")
    group.addoption("--edge-cloud-client-cuts", nargs=4, type=int, metavar="DEPTH",
                    help="Assign one configured cut to each of the four logical clients; depths may repeat")


def pytest_generate_tests(metafunc):
    if "tp" not in metafunc.fixturenames:
        return
    tp = metafunc.config.getoption("--edge-cloud-tp")
    if tp is not None and tp < 1:
        raise pytest.UsageError("--edge-cloud-tp must be positive")
    if "graphs" in metafunc.fixturenames:
        cases = [(1, False), (1, True), (2, True)] if tp is None else [(tp, False), (tp, True)]
        metafunc.parametrize("tp,graphs", cases, ids=[f"tp{n}-{'graph' if g else 'eager'}" for n, g in cases])
    else:
        metafunc.parametrize("tp", [tp or 1], ids=[f"tp{tp or 1}"])


@pytest.fixture(scope="session")
def edge_cloud_dtype(pytestconfig):
    return pytestconfig.getoption("--edge-cloud-dtype")


@pytest.fixture(scope="session")
def edge_cloud_target(request):
    model = request.config.getoption("--edge-cloud-model")
    if not model:
        pytest.skip("supply --edge-cloud-model on an Ascend A2/A3 test host")
    selected = request.config.getoption("--edge-cloud-devices") or os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if selected:
        cards = [s.strip() for s in selected.split(",")]
    else:
        import torch
        import torch_npu  # noqa: F401
        cards = list(map(str, range(torch.npu.device_count())))
    if len(set(cards)) != len(cards) or any(not card.isdecimal() for card in cards):
        pytest.fail("supply distinct device ordinals for the edge and cloud ranks")
    tp = request.config.getoption("--edge-cloud-tp")
    if tp is not None and len(cards) < tp + 1:
        pytest.fail(f"requested TP{tp} needs one separate edge card and {tp} cloud cards")
    return model, cards
