"""CAMBR-DF316: the daemon dials the kernel through build_channel and closes every channel.

ADR-0130 D4: every kernel channel comes from ``build_channel``, which adds the agent's
credential and transport. ``start_daemon`` opens a new channel for each SignalStream
connection. It must dial with its own agent id every time, and close each channel when
the stream ends, including the one a reconnect replaces and the last one, so that a
flapping stream does not leave open channels behind.
"""

from __future__ import annotations

import contextlib
import queue
import sys
import threading

import grpc

from cambrian_agent_sdk import channel as channel_mod
from cambrian_agent_sdk import daemon as daemon_mod
from cambrian_agent_sdk._proto import cambrian_pb2_grpc


class _Agent:
    agent_id = "channel_probe"

    def __init__(self):
        self._signal_queue = queue.Queue()
        self.stream_id = ""
        self.params = {}

    def daemon_loop(self):
        return  # nothing to do; supervision ends on the clean return


class _Unavailable(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.UNAVAILABLE


def test_start_daemon_dials_through_build_channel_and_closes_every_channel(monkeypatch, record_property):
    record_property("work_item", "CAMBR-DF316")
    monkeypatch.setattr(sys, "argv", ["daemon"])  # no --agent-id: the agent keeps its own id

    dials = []
    channels = []

    class _Channel:
        def __init__(self):
            self.closed = 0

        def close(self):
            self.closed += 1

    def _build_channel(addr, options=None, agent_id=None, **_kw):
        dials.append((addr, agent_id))
        ch = _Channel()
        channels.append(ch)
        return ch

    connections = {"n": 0}

    class _Stub:
        def __init__(self, ch):
            assert ch is channels[-1], "the stub must use the channel build_channel returned"

        def SignalStream(self, _requests):  # noqa: N802 — mirrors the generated stub
            connections["n"] += 1
            if connections["n"] == 1:
                raise _Unavailable()  # the first stream drops: the daemon reconnects
            raise KeyboardInterrupt  # the second ends the daemon

    monkeypatch.setattr(channel_mod, "build_channel", _build_channel)
    monkeypatch.setattr(cambrian_pb2_grpc, "OrchestratorStub", _Stub)
    monkeypatch.setattr(daemon_mod, "_backoff_sleep", lambda _s: None)
    before = set(threading.enumerate())

    with contextlib.suppress(KeyboardInterrupt):
        daemon_mod.start_daemon(_Agent(), substrate_addr="127.0.0.1:1")
    for t in set(threading.enumerate()) - before:
        t.join(timeout=5)

    assert dials == [("127.0.0.1:1", "channel_probe"), ("127.0.0.1:1", "channel_probe")], dials
    assert [ch.closed for ch in channels] == [1, 1], "each channel must be closed once, the replaced one too"
