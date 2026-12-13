# SPDX-License-Identifier: Apache-2.0
from vllm_ascend.edge_cloud.cli import parse_args


def test_cloud_and_edge_use_independent_endpoints_and_devices():
    cloud = parse_args(["cloud", "--layout", "layout.json", "--bind", "tcp://*:7000",
                               "--tensor-parallel-size", "2", "--device-memory-utilization", ".6"])
    edge = parse_args(["edge", "--layout", "layout.json", "--bind", "tcp://*:7100",
                              "--cloud", "tcp://cloud:7000", "--cuts", "4", "8"])
    assert (cloud.tensor_parallel_size, cloud.memory, cloud.lease_seconds) == (2, .6, 120)
    assert cloud.ingress_batch == 1
    assert edge.cuts == [4, 8] and edge.heartbeat_seconds == 10
    assert (edge.edge_prefix_batch, edge.edge_tail_batch) == (1, 1)
    assert edge.tensor_parallel_size == 1


def test_edge_group_can_override_its_tensor_parallel_size():
    edge = parse_args(["edge", "--layout", "layout.json", "--bind", "edge",
                       "--cloud", "cloud", "--cuts", "8", "--tensor-parallel-size", "4"])
    assert edge.tensor_parallel_size == 4


def test_edge_batching_switch_and_independent_override():
    edge = ["edge", "--layout", "layout.json", "--bind", "edge", "--cloud", "cloud", "--cuts", "2", "8"]
    both = parse_args([*edge, "--edge-batching"])
    assert (both.edge_prefix_batch, both.edge_tail_batch) == (16, 16)
    prefix_only = parse_args([*edge, "--edge-tail-batch", "1", "--edge-batching"])
    assert (prefix_only.edge_prefix_batch, prefix_only.edge_tail_batch) == (16, 1)
