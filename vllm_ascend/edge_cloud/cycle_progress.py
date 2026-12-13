# SPDX-License-Identifier: Apache-2.0
"""A loopback wakeup for asynchronous TP graph completion.

The socket carries only an integer hint. Every completion and result still
comes from the ordered worker RPC and its download fence on each rank.
"""

import socket
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import zmq

_TRACE = struct.Struct("!QQQQ")


class FenceNotifier:
    """Wait for rank zero's D2H event without tying up the MP command reader."""

    def __init__(self, address, initializer, device, *, cooperative=False, trace=False):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.connect(address)
        self.sock.setblocking(False)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cycle-fence",
                                       initializer=initializer, initargs=(device,))
        self.futures = []
        self.lock = Lock()
        self.cooperative = cooperative
        self.trace = trace

    def notify(self, cycle, event):
        self.check()
        with self.lock:
            queued_ns = time.monotonic_ns() if self.trace else 0
            self.futures.append(self.pool.submit(self._send, cycle, event, queued_ns))

    def _send(self, cycle, event, queued_ns):
        entered_ns = time.monotonic_ns() if self.trace else 0
        if self.cooperative:
            # Only this auxiliary rank-zero thread backs off. The scheduler
            # continues to drain ingress, and the direct single-session path
            # does not use this thread. A hint never grants ownership of data.
            while not event.query():
                time.sleep(0.00005)
        else:
            event.synchronize()
        self.signal(cycle, queued_ns, entered_ns)

    def signal(self, cycle, queued_ns=0, entered_ns=0):
        try:
            data = (_TRACE.pack(cycle, queued_ns, entered_ns, time.monotonic_ns())
                    if self.trace else cycle.to_bytes(8, "big"))
            self.sock.send(data)
        except (BlockingIOError, ConnectionRefusedError):
            # A periodic probe also handles a full socket or a lost hint.
            pass

    def check(self):
        with self.lock:
            while self.futures and self.futures[0].done():
                self.futures.pop(0).result()

    def close(self):
        try:
            self.pool.shutdown(wait=True)
            self.check()
        finally:
            self.sock.close()


class CycleWaiter:
    """One socket owner. Incoming packets wake the same poll as the graph."""

    def __init__(self, data_socket, probe_ms=25, observe=None):
        self.data = data_socket
        self.observe = observe
        self.wake = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.wake.bind(("127.0.0.1", 0))
        self.wake.setblocking(False)
        self.waiter = zmq.Poller()
        self.waiter.register(self.data, zmq.POLLIN)
        self.waiter.register(self.wake.fileno(), zmq.POLLIN)
        self.peer = None
        self.probe_ms = probe_ms
        self.hint = -1
        self.head = None
        self.deadline = 0
        self.polls = self.wait_ns = self.fallbacks = self.notifications = 0
        self.pressure_probes = 0

    def close(self):
        self.wake.close()

    def poll(self, cycles, *, busy, partial, pressure=False):
        first = cycles[0][0][0]
        now = time.monotonic_ns()
        # Recover from a late fence hint promptly only when both slots are
        # occupied and independent work is already queued. An early status
        # probe still has to collect a real completion from every TP rank.
        urgent = pressure and len(cycles) >= 2
        interval_ns = (1 if urgent else self.probe_ms) * 1_000_000
        if self.head != first:
            self.head = first
            self.deadline = now + interval_ns
        elif urgent:
            self.deadline = min(self.deadline, now + interval_ns)
        wait = 0 if busy or partial or self.hint >= first else max(0, (self.deadline - now + 999_999) // 1_000_000)
        events = dict(self.waiter.poll(wait))
        stamp = time.monotonic_ns()
        self.polls += 1
        self.wait_ns += stamp - now
        if self.wake.fileno() in events:
            # At most three slots are live. Bound the work even on stale data.
            for _ in range(8):
                try:
                    raw, peer = self.wake.recvfrom(_TRACE.size + 1)
                except BlockingIOError:
                    break
                if peer != self.peer:
                    continue
                if self.observe is None and len(raw) == 8:
                    cycle = int.from_bytes(raw, "big")
                elif self.observe is not None and len(raw) == _TRACE.size:
                    cycle, submitted, entered, sent = _TRACE.unpack(raw)
                    self.observe("cycle_notification", cycle=cycle, waiting_for=first,
                                 fence_queued_ns=submitted, fence_entered_ns=entered, signal_ns=sent,
                                 poll_start_ns=now, poll_end_ns=stamp, received_ns=time.monotonic_ns())
                else:
                    continue
                if any(group[0][0] == cycle for group in cycles):
                    self.hint = max(self.hint, cycle)
                    self.notifications += 1
        check = partial or self.hint >= first
        if not check and stamp >= self.deadline:
            self.deadline = stamp + interval_ns
            self.fallbacks += 1
            self.pressure_probes += int(urgent)
            check = True
        return bool(events.get(self.data, 0) & zmq.POLLIN), check

    def counters(self):
        return dict(cycle_waits=self.polls, cycle_wait_ns=self.wait_ns,
                    cycle_probes=self.fallbacks, cycle_notifications=self.notifications,
                    cycle_pressure_probes=self.pressure_probes)
