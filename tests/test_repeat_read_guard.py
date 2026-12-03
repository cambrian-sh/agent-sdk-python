"""ENG-3549: the success-dedup guard never blocks a repeated call of a tool its owner
declared read-only; it still blocks a repeated write.

Live E1 run 28: the answer gate told the study agent to follow its study with
get_study_record and wait true; the second identical call was answered "ALREADY
DONE" without running, while the study had moved from contracted to cancelled.
"""
import json
from concurrent import futures

import grpc

from cambrian_agent_sdk import AgentTask, CognitiveAgent, SubstrateClient
from cambrian_agent_sdk._proto import cambrian_pb2, cambrian_pb2_grpc
from cambrian_agent_sdk.react import run_think

_READ = {"name": "read_record", "description": "Read a record; wait until it settles.",
         "schema_json": '{"type":"object","properties":{"id":{"type":"string"},"wait":{"type":"boolean"}}}',
         "dangerous": False}
_WRITE = {"name": "file_record", "description": "File a record.",
          "schema_json": '{"type":"object","properties":{"id":{"type":"string"}}}',
          "dangerous": False}
_LANE = {"_lane": "single_agent", "_lane_max_tool_rounds": "50", "_lane_max_wall_seconds": "3600",
         "_lane_stuck_same_result": "4", "_lane_stuck_same_failure": "3"}


class Worker(CognitiveAgent):
    role = "a record follower"

    def run(self, task):
        return self.think(task)


class _Substrate:
    """The loop's kernel surface: a menu (read_record declared read-only when
    ``declared``), ExecuteTool, and a scripted model. Every action embeds alike,
    so only the guard's exemption lets a repeat through."""

    def __init__(self, plan, declared=True):
        self.plan = list(plan)
        self.declared = declared
        self.executed = []
        self.sent = []
        self.states = iter(["contracted", "cancelled", "cancelled", "cancelled", "cancelled"])

    def embed(self, text):
        return [1.0, 0.0, 0.0]

    def list_tools(self, *a, **kw):
        read = dict(_READ, read_only=True) if self.declared else dict(_READ)
        return [read, dict(_WRITE)]

    def execute_tool(self, name, args_json="", **kw):
        self.executed.append(name)
        body = ({"id": "S-1", "status": next(self.states)} if name == "read_record"
                else {"filed": True})
        return {"result_json": json.dumps(body), "result_cid": "", "denied": False,
                "deny_reason": "", "error": ""}

    def generate_with_tools(self, session_token_id=None, messages=None, tools=None, **kw):
        self.sent.append([dict(m) for m in (messages or [])])
        name, args = self.plan.pop(0) if self.plan else ("final_answer", {"answer": "done"})
        return ("", [{"id": f"c{len(self.sent)}", "name": name, "arguments": json.dumps(args)}],
                "tool_use")


def _run(sub):
    bot = Worker(agent_id="follower")
    bot.substrate = sub
    return run_think(bot, AgentTask(text="follow record S-1", context=dict(_LANE)))


def test_a_repeated_declared_read_runs_again_and_sees_the_new_state():
    wait = ("read_record", {"id": "S-1", "wait": True})
    sub = _Substrate([wait, wait])
    res = _run(sub)
    assert res.data == b"done"
    assert sub.executed == ["read_record", "read_record"]
    last_tool = [m for m in sub.sent[-1] if m.get("role") == "tool"][-1]["content"]
    assert "cancelled" in last_tool
    assert "ALREADY DONE" not in json.dumps(sub.sent[-1])


def test_a_repeated_write_is_still_blocked():
    write = ("file_record", {"id": "S-1"})
    sub = _Substrate([write, write])
    _run(sub)
    assert sub.executed == ["file_record"]
    assert "ALREADY DONE" in json.dumps(sub.sent[-1])


def test_an_undeclared_read_is_still_blocked():
    wait = ("read_record", {"id": "S-1", "wait": True})
    sub = _Substrate([wait, wait], declared=False)
    _run(sub)
    assert sub.executed == ["read_record"]


def test_a_read_that_keeps_returning_the_same_answer_is_stopped_by_the_lane():
    """No spin: the lane's stuck detector (same action, same result) still ends it."""
    wait = ("read_record", {"id": "S-1", "wait": True})
    sub = _Substrate([wait] * 12)
    sub.states = iter(["contracted"] * 20)
    _run(sub)
    assert len(sub.executed) < 12


def test_parallel_repeat_of_a_declared_read_runs():
    """The parallel path (several read-only calls in one turn) has the same exemption."""
    class _Par(_Substrate):
        def generate_with_tools(self, session_token_id=None, messages=None, tools=None, **kw):
            self.sent.append([dict(m) for m in (messages or [])])
            n = len(self.sent)
            if n in (1, 2):
                calls = [{"id": f"r{n}a", "name": "read_record",
                          "arguments": json.dumps({"id": "S-1", "wait": True})},
                         {"id": f"r{n}b", "name": "read_record",
                          "arguments": json.dumps({"id": "S-2"})}]
                return ("", calls, "tool_use")
            return ("", [{"id": "fa", "name": "final_answer",
                          "arguments": json.dumps({"answer": "done"})}], "tool_use")

    sub = _Par([])
    _run(sub)
    assert sub.executed.count("read_record") == 4
    assert "already succeeded" not in json.dumps(sub.sent[-1])


# -- e2e: the real SubstrateClient against a kernel stand-in over gRPC ---------


class _Kernel(cambrian_pb2_grpc.OrchestratorServicer):
    def __init__(self):
        self.executed = []
        self.requests = []
        self.states = iter(["contracted", "cancelled", "cancelled"])
        self.plan = [("get_study_record", {"study_id": "S-1", "wait": True})] * 2

    def ListTools(self, request, context):
        context.send_initial_metadata((("x-tool-read-only", "get_study_record"),))
        return cambrian_pb2.ListToolsResponse(tools=[cambrian_pb2.ToolDescriptor(
            name="get_study_record", description="Read the records of a study.",
            schema_json='{"type":"object","properties":{"study_id":{"type":"string"},'
                        '"wait":{"type":"boolean"}}}')])

    def ExecuteTool(self, request, context):
        self.executed.append(request.tool_name)
        return cambrian_pb2.ExecuteToolResponse(
            result_json=json.dumps({"study_id": "S-1", "status": next(self.states)}))

    def GenerateWithTools(self, request, context):
        self.requests.append([(m.role, m.content) for m in request.messages])
        name, args = self.plan.pop(0) if self.plan else ("final_answer", {"answer": "done"})
        resp = cambrian_pb2.GenerateWithToolsResponse(
            stop_reason="tool_use",
            tool_calls=[cambrian_pb2.ModelToolCallProto(
                id=f"c{len(self.requests)}", name=name, arguments_json=json.dumps(args))])
        resp.usage.input_tokens = 1
        return resp


def test_e2e_the_second_wait_call_reaches_the_kernel():
    kernel = _Kernel()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    cambrian_pb2_grpc.add_OrchestratorServicer_to_server(kernel, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        bot = Worker(agent_id="study-follower")
        bot.substrate = SubstrateClient(f"127.0.0.1:{port}", agent_id="study-follower")
        res = run_think(bot, AgentTask(text="follow study S-1", context=dict(_LANE)))
    finally:
        server.stop(grace=None)
    assert res.data == b"done"
    assert kernel.executed == ["get_study_record", "get_study_record"]
    last_tool = [c for role, c in kernel.requests[-1] if role == "tool"][-1]
    assert "cancelled" in last_tool and "ALREADY DONE" not in last_tool
