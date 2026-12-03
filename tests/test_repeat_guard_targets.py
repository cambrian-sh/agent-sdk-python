"""End to end through the real ReAct loop: the repeat guard compares which target
a call names, so a call on another kind runs after failures on the first.

Live E1 run: list_objects on kind pcba was vetoed after two failed calls on kind
smt_line, because every list_objects call embedded within the threshold.
"""

import json

from cambrian_agent_sdk import AgentTask, CognitiveAgent, tool
from cambrian_agent_sdk.react import run_think


class CatalogueBot(CognitiveAgent):
    role = "a data reader"
    ran = []

    def run(self, task):
        return self.think(task)

    @tool
    def list_objects(self, kind: str, page_size: int = 5) -> str:
        """List objects of one kind."""
        CatalogueBot.ran.append(kind)
        if kind != "pcba":
            raise ValueError(f"{kind} is not a declared kind")
        return json.dumps({"kind": kind, "objects": [{"id": "p1"}]})


class _Model:
    """Every action embeds alike, so only the arguments tell calls apart. The model
    tries kind smt_line twice, then pcba, then pcba's smt_line again (a true repeat,
    which the guard must still stop), then answers."""

    def __init__(self):
        self.calls = []
        self.notes = []

    def embed(self, text):
        return [1.0, 0.0, 0.0]

    def generate(self, session_token_id=None, prompt="", **kw):
        return "smt_line is not a declared kind; use another kind."

    def generate_with_tools(self, session_token_id=None, messages=None, tools=None, **kw):
        text = json.dumps(messages or [])
        self.notes.append("VETOED" in text)
        plan = [("list_objects", {"kind": "smt_line", "page_size": 5}),
                ("list_objects", {"kind": "smt_line", "page_size": 10}),
                ("list_objects", {"kind": "pcba", "page_size": 5}),
                ("list_objects", {"kind": "smt_line", "page_size": 20})]
        if len(self.calls) < len(plan):
            name, args = plan[len(self.calls)]
            return self._emit(name, args)
        return self._emit("final_answer", {"answer": "pcba has object p1"})

    def _emit(self, name, args):
        self.calls.append((name, args))
        return ("", [{"id": f"c{len(self.calls)}", "name": name,
                      "arguments": json.dumps(args)}], "tool_use")


def test_a_call_on_another_kind_runs_after_failures_on_the_first():
    CatalogueBot.ran = []
    model = _Model()
    bot = CatalogueBot(agent_id="reader")
    bot.substrate = model
    task = AgentTask(text="What pcba objects exist?", context={
        "_lane": "single_agent", "_lane_max_tool_rounds": "50",
        "_lane_max_wall_seconds": "3600", "_lane_stuck_same_result": "4",
        "_lane_stuck_same_failure": "3"})
    res = run_think(bot, task, seed_system_tools=False)

    # the pcba call ran; the third smt_line call (a true repeat) was vetoed
    assert CatalogueBot.ran == ["smt_line", "smt_line", "pcba"]
    assert "p1" in res.data.decode()
