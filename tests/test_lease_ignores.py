"""The kernel names, on the handoff, the request options the generators serving a
lease cannot apply (``_lease_ignores``). The agent's first model call on that lease
already leaves them off, and the result and the run trace still record what was
asked for and that it was not applied (ADR-0195 D8, amendment 1)."""

import pytest

from cambrian_agent_sdk import SubstrateClient
from cambrian_agent_sdk._proto import cambrian_pb2 as pb
from cambrian_agent_sdk.run_trace import settings_attrs
from cambrian_agent_sdk.runtime import LEASE_IGNORES_KEY, TraitServicer


class _Stub:
    """A kernel that serves every call and reports nothing ignored (it was never sent)."""

    def __init__(self):
        self.stream_reqs = []

    def GenerateViaModelStream(self, req, timeout=None, metadata=None):
        self.stream_reqs.append(req)
        yield pb.GenerateChunk(text="ok", is_final=True, usage=pb.GenerateUsage(input_tokens=3, output_tokens=1),
                               stop_reason="end_turn", model="claude-haiku-5-5")


class _Ctx:
    def time_remaining(self):
        return None

    def set_code(self, code):
        self.code = code


class _Agent:
    """Asks for its default temperature on every call, like the ReAct loop does."""

    agent_id = "study-agent"

    def __init__(self, substrate):
        self.substrate = substrate
        self.results = []

    def run(self, task):
        for prompt in ("first", "second"):
            self.results.append(self.substrate.generate_request(
                task.session_token_id, prompt=prompt, temperature=0.7, max_tokens=64))
        return "done"


def _handoff(lease, ignores=None):
    meta = {"_session_token_id": lease}
    if ignores is not None:
        meta[LEASE_IGNORES_KEY] = ignores
    return pb.Handoff(id="h", payload=pb.Object(type="text", data=b"go"), metadata=meta)


def test_first_call_on_a_lease_the_kernel_marked_sends_no_temperature():
    stub = _Stub()
    agent = _Agent(SubstrateClient(stub=stub, agent_id="study-agent"))
    TraitServicer(agent).Execute(_handoff("lease-1", "temperature"), _Ctx())

    assert len(stub.stream_reqs) == 2
    assert not any(r.options.HasField("temperature") for r in stub.stream_reqs), \
        "no call on the lease, the first included, may ask for a temperature"
    assert all(r.options.max_tokens == 64 for r in stub.stream_reqs)
    first = agent.results[0]
    assert first.temperature_requested == pytest.approx(0.7)
    assert first.temperature_sent is None and first.temperature_applied is False
    attrs = settings_attrs(first)
    assert attrs["cambrian.request.temperature_requested"] == pytest.approx(0.7)
    assert attrs["cambrian.request.temperature_applied"] is False
    assert "gen_ai.request.temperature" not in attrs


def test_a_lease_without_the_key_still_sends_the_temperature():
    stub = _Stub()
    agent = _Agent(SubstrateClient(stub=stub, agent_id="worker"))
    TraitServicer(agent).Execute(_handoff("lease-2"), _Ctx())
    assert all(r.options.HasField("temperature") for r in stub.stream_reqs)
    assert agent.results[0].temperature_applied is True


def test_the_key_is_per_lease():
    stub = _Stub()
    c = SubstrateClient(stub=stub, agent_id="a")
    c.note_lease_ignores("lease-a", "temperature, stop")
    c.note_lease_ignores("lease-b", "stop")
    c.note_lease_ignores("", "temperature")
    c.generate_request("lease-a", prompt="x", temperature=0.5)
    c.generate_request("lease-b", prompt="x", temperature=0.5)
    assert not stub.stream_reqs[0].options.HasField("temperature")
    assert stub.stream_reqs[1].options.HasField("temperature")


def test_a_substrate_without_the_hook_is_left_alone():
    class _Plain:
        def generate_request(self, lease, **kw):
            raise AssertionError("not called")

    class _Quiet:
        agent_id = "quiet"
        substrate = _Plain()

        def run(self, task):
            return "ok"

    TraitServicer(_Quiet()).Execute(_handoff("lease-3", "temperature"), _Ctx())
