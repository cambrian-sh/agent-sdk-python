"""ENG-3548 end to end: a real SubstrateClient against an in-process kernel
stand-in over gRPC, through the real ReAct loop.

The kernel names its declared read-only tools in the ListTools x-tool-read-only
header. When the age trigger has cleared earlier outputs and the model repeats a
call, a read-only tool is RE-RUN (its state moved on), and a write tool is served
once from the engine. Either way the tool turn holds exactly one fence.
"""
import json
from concurrent import futures

import grpc

from cambrian_agent_sdk import AgentTask, CognitiveAgent, SubstrateClient
from cambrian_agent_sdk._proto import cambrian_pb2, cambrian_pb2_grpc
from cambrian_agent_sdk.react import run_think

_SCHEMA = '{"type":"object","properties":{"study_id":{"type":"string"}}}'
_NOTE_SCHEMA = '{"type":"object","properties":{"text":{"type":"string"}}}'


class _Kernel(cambrian_pb2_grpc.OrchestratorServicer):
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.executed = []
        self.state = iter(["contracted", "cancelled", "cancelled", "cancelled"])

    def ListTools(self, request, context):
        context.send_initial_metadata((("x-tool-read-only", "get_status"),))
        return cambrian_pb2.ListToolsResponse(tools=[
            cambrian_pb2.ToolDescriptor(name="get_status", description="Read a study's status.",
                                        schema_json=_SCHEMA),
            cambrian_pb2.ToolDescriptor(name="save_note", description="Save a note.",
                                        schema_json=_NOTE_SCHEMA),
        ])

    def ExecuteTool(self, request, context):
        self.executed.append(request.tool_name)
        if request.tool_name == "get_status":
            body = {"study": "S-1", "status": next(self.state), "detail": "d" * 300}
        else:
            body = {"saved": True, "detail": "n" * 300}
        return cambrian_pb2.ExecuteToolResponse(result_json=json.dumps(body))

    def GenerateWithTools(self, request, context):
        self.requests.append([(m.role, m.content) for m in request.messages])
        name, args = self.script.pop(0) if self.script else ("final_answer", {"answer": "done"})
        resp = cambrian_pb2.GenerateWithToolsResponse(
            stop_reason="tool_use",
            tool_calls=[cambrian_pb2.ModelToolCallProto(
                id=f"c{len(self.requests)}", name=name, arguments_json=json.dumps(args))])
        resp.usage.input_tokens = 1
        return resp


class Worker(CognitiveAgent):
    role = "a study follower"

    def run(self, task):
        return self.think(task)


def _run(script):
    kernel = _Kernel(script)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    cambrian_pb2_grpc.add_OrchestratorServicer_to_server(kernel, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        bot = Worker(agent_id="follower")
        bot.substrate = SubstrateClient(f"127.0.0.1:{port}", agent_id="follower")
        res = run_think(bot, AgentTask(text="follow study S-1"), context_config={
            "keep_recent_tool_results": 1, "tool_output_compact_chars": 100,
            "phase2_enabled": False})
    finally:
        server.stop(grace=None)
    return kernel, res


def _newest_tool_turn(request):
    return [c for role, c in request if role == "tool"][-1]


def test_a_repeated_read_only_call_is_rerun_and_fenced_once():
    status = ("get_status", {"study_id": "S-1"})
    note = ("save_note", {"text": "checked"})
    kernel, res = _run([status, note, status, note])
    assert res.data == b"done"
    # the read ran twice (fresh state), the write once (served the second time)
    assert kernel.executed == ["get_status", "save_note", "get_status"], kernel.executed
    # the request after each round carries that round's tool turn as its newest
    rerun, served = _newest_tool_turn(kernel.requests[3]), _newest_tool_turn(kernel.requests[4])
    assert "cancelled" in rerun, "the re-run read shows the new state"
    assert rerun.count("<untrusted_data") == 1
    assert served.count("<untrusted_data") == 1
    assert '\\"saved\\": true' in served or '"saved": true' in served
