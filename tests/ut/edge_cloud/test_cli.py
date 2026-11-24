# SPDX-License-Identifier: Apache-2.0
from vllm_ascend.edge_cloud.cli import build_parser


def test_cloud_and_edge_use_independent_endpoints_and_devices():
    parser = build_parser()
    cloud = parser.parse_args(["cloud", "--layout", "layout.json", "--bind", "tcp://*:7000",
                               "--tensor-parallel-size", "2", "--device-memory-utilization", ".6"])
    edge = parser.parse_args(["edge", "--layout", "layout.json", "--bind", "tcp://*:7100",
                              "--cloud", "tcp://cloud:7000", "--cuts", "4", "8"])
    assert (cloud.tensor_parallel_size, cloud.memory, cloud.lease_seconds) == (2, .6, 120)
    assert cloud.ingress_batch == 1
    assert edge.cuts == [4, 8] and edge.heartbeat_seconds == 10
    assert (edge.edge_prefix_batch, edge.edge_tail_batch) == (1, 1)
