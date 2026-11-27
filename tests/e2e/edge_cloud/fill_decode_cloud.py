# SPDX-License-Identifier: Apache-2.0
"""Single-suffix online comparison with bounded waiting for a full decode batch."""

import time
from unittest.mock import patch

from vllm_ascend.edge_cloud import cli, cloud


class FillDecodeCloud(cloud.Cloud):
    """Use the regular FCFS planner and the real worker. Only delay its dispatch."""

    wait_started = None
    max_wait_ns = 100_000_000

    def dispatch(self):
        if self.layout.b != 0:
            raise ValueError("the decode fill experiment needs a single cloud suffix")
        if len(self.inflight) >= self.layout.inflight:
            return
        queue = self.plan.queues[0]
        if not queue:
            self.wait_started = None
            return
        active = len(self.sessions) - len(self.cancelled.intersection(self.sessions))
        target = min(active, self.layout.sequences[0], self.layout.decode_limits[0])
        now = time.monotonic_ns()
        if any(unit.phase == "prefill" for _, _, unit in queue):
            reason = "prefill"
        elif len(queue) >= target:
            reason = "target"
        else:
            if self.wait_started is None:
                self.wait_started = now
            if now - self.wait_started < self.max_wait_ns:
                return
            reason = "timeout"
        cycle = self.plan.cycle
        ready = len(queue)
        waited = 0 if self.wait_started is None else now - self.wait_started
        super().dispatch()
        if self.plan.cycle != cycle:
            self.observe("decode_fill_release", cycle=cycle, target=target, ready=ready,
                         active_sessions=active, waited_ns=waited, reason=reason)
            self.wait_started = None


if __name__ == "__main__":
    with patch.object(cloud, "Cloud", FillDecodeCloud):
        cli.main()
