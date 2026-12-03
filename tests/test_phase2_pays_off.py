"""ENG-3547: phase 2 (a summariser model call) runs only when it pays off.

E1 run 28: the study agent's working floor (system tier, pinned skill, protected
tail) was above its 32k budget, so every round started over budget and phase 2
summarised one turn group (7-21 s per call) to save a few hundred tokens: about
574 of its 1,800 seconds. Now the summary runs when it brings the prompt under
budget or frees at least ``phase2_min_gain_pct`` percent of it.
"""
import json

from cambrian_agent_sdk import AgentTask, CognitiveAgent, tool
from cambrian_agent_sdk import context_engine as ce
from cambrian_agent_sdk.react import run_think


def _group(conv, i, chars):
    conv.append({"role": "assistant", "content": "",
                 "tool_calls": [{"id": f"c{i}", "name": "read", "arguments": "{}"}]})
    conv.append({"role": "tool", "tool_call_id": f"c{i}", "content": "r" * chars})


def test_a_floor_above_budget_does_not_summarise_every_round():
    calls = []
    eng = ce.DefaultContextEngine(ce.ContextConfig(budget_tokens=2000, protect_tail=3,
                                                   tool_output_compact_chars=100000),
                                  summariser=lambda prev, turns: calls.append(1) or "S")
    conv = [{"role": "user", "content": "TASK " + "t" * 12000}]  # ~3000 tokens: the floor
    for i in range(12):
        _group(conv, i, 400)
        eng.compact_conversation(conv, fixed_tokens=0)
    assert calls == [], "a summary of a few small turns never pays off"
    skipped = [e for e in eng.events if e.get("event") == "compaction_skipped"]
    assert skipped and all(e["gain"] < e["min_gain"] for e in skipped)


def test_a_summary_that_frees_a_share_of_the_budget_runs():
    calls = []
    eng = ce.DefaultContextEngine(ce.ContextConfig(budget_tokens=2000, protect_tail=1,
                                                   tool_output_compact_chars=100000,
                                                   summary_max_tokens=100),
                                  summariser=lambda prev, turns: calls.append(1) or "S")
    conv = [{"role": "user", "content": "TASK " + "t" * 12000}]
    for i in range(4):
        _group(conv, i, 1200)  # 300 tokens each: the middle frees ~800 >= 25% of 2000
    eng.compact_conversation(conv, fixed_tokens=0)
    assert calls == [1]


def test_a_summary_that_brings_the_prompt_under_budget_runs():
    calls = []
    eng = ce.DefaultContextEngine(ce.ContextConfig(budget_tokens=2000, protect_tail=1,
                                                   tool_output_compact_chars=100000,
                                                   summary_max_tokens=50,
                                                   phase2_min_gain_pct=90),
                                  summariser=lambda prev, turns: calls.append(1) or "S")
    conv = [{"role": "user", "content": "TASK"}]
    for i in range(3):
        _group(conv, i, 2400)  # 600 tokens each, the prompt ~1800 + tail: just over
    eng.compact_conversation(conv, fixed_tokens=600)
    assert calls == [1], "it fits after the summary, so it runs below the share"


def test_the_text_path_has_the_same_rule():
    calls = []
    eng = ce.DefaultContextEngine(ce.ContextConfig(budget_tokens=2000, protect_tail=3,
                                                   tool_output_compact_chars=100000),
                                  summariser=lambda prev, turns: calls.append(1) or "S")
    for i in range(3):
        eng.record_tool_call(ce.ToolCard(tool="fetch", args={"k": i}, status="ok", summary="s"),
                             "q" * 400)
        eng.compact_prompt(3000)  # the floor alone is over budget
    assert calls == []


def test_the_threshold_is_config():
    cfg = ce.ContextConfig.resolve(explicit={"phase2_min_gain_pct": 5})
    assert cfg.phase2_min_gain_pct == 5
    cfg = ce.ContextConfig.from_handoff({"_context_phase2_min_gain_pct": "40"}, ce.ContextConfig())
    assert cfg.phase2_min_gain_pct == 40


# -- through the real loop ----------------------------------------------------


class Reader(CognitiveAgent):
    role = "a reader"

    @tool
    def read(self, part: int) -> str:
        """Read one part."""
        return f"part {part}: " + "p" * 400

    def run(self, task):
        return self.think(task)


class _Substrate:
    """A model that reads twelve parts, then answers. generate_request is the
    summariser's model call: it is counted."""

    def __init__(self):
        self.turn = 0
        self.summaries = 0

    def generate_with_tools(self, session_token_id=None, messages=None, tools=None, **kw):
        self.turn += 1
        if self.turn <= 12:
            return ("", [{"id": f"c{self.turn}", "name": "read",
                          "arguments": json.dumps({"part": self.turn})}], "tool_use")
        return ("", [{"id": "fa", "name": "final_answer",
                      "arguments": json.dumps({"answer": "read all"})}], "tool_use")

    def generate_request(self, *a, **kw):
        self.summaries += 1
        return "SUMMARY"


def test_the_loop_makes_no_summary_call_while_the_floor_is_over_budget():
    sub = _Substrate()
    bot = Reader(agent_id="reader")
    bot.substrate = sub
    # The task alone (~3000 tokens) is over the 2000-token budget: the working floor.
    task = AgentTask(text="Read every part. " + "Context. " * 1300)
    res = run_think(bot, task, seed_system_tools=False,
                    context_config={"budget_tokens": 2000, "tool_output_compact_chars": 100000})
    assert res.data == b"read all"
    assert sub.summaries == 0, f"{sub.summaries} summary calls for a floor over budget"


def test_the_loop_summarised_every_round_under_the_old_rule():
    """The same run with a summary forced on any gain: the ENG-3547 behaviour."""
    sub = _Substrate()
    bot = Reader(agent_id="reader")
    bot.substrate = sub
    task = AgentTask(text="Read every part. " + "Context. " * 1300)
    run_think(bot, task, seed_system_tools=False,
              context_config={"budget_tokens": 2000, "tool_output_compact_chars": 100000,
                              "summary_max_tokens": 10, "phase2_min_gain_pct": 0})
    assert sub.summaries >= 5
