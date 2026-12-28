"""CAMBR-DF324: a corrected call is not a repeat of the failed one.

ADR-0413 blocks a third failed call that is the same action as two earlier failures,
counted by exact match or by embedding similarity. A call that adds, removes or moves a
key inside a structured argument changes what the tool receives: it is a correction,
not a repeat, however close the two calls embed. A call that changes only a number,
some wording or the order of items is still a repeat and stays blocked.
"""

import json

import pytest

from cambrian_agent_sdk import AgentTask, CognitiveAgent
from cambrian_agent_sdk.react import run_think
from cambrian_agent_sdk.recurrence import count_failed_duplicates
from cambrian_agent_sdk.working_memory import ToolCard

VEC = [1.0, 0.0]  # every call embeds alike: only the shape rule can tell them apart


@pytest.fixture(autouse=True)
def _work_item(record_property):
    record_property("work_item", "CAMBR-DF324")


def _failed(args, error="refused"):
    c = ToolCard.from_result("save_plan", args, {"error": error})
    c.action_vec = VEC
    return c


def _plan(**extra):
    plan = {"steps": [{"name": "collect", "days": 2}, {"name": "review", "days": 1}],
            "owner": "team one"}
    plan.update(extra)
    return plan


FIRST = {"title": "spring plan", "plan": _plan()}
SECOND = {"title": "spring plan", "plan": _plan(checks=[{"step": "review", "by": "lead"}],
                                                 note="adds the checks")}


def _two_failures():
    return [_failed(FIRST, "plan has no checks"),
            _failed(SECOND, "plan: key note not allowed here")]


def test_a_moved_nested_key_is_not_a_repeat():
    moved = {"title": "spring plan", "note": "adds the checks",
             "plan": _plan(checks=[{"step": "review", "by": "lead"}])}
    assert count_failed_duplicates("save_plan", moved, VEC, _two_failures()) == 0


def test_an_added_or_removed_nested_key_is_not_a_repeat():
    failed = [_failed(FIRST)] * 2
    added = {"title": "spring plan", "plan": _plan(budget=3)}
    assert count_failed_duplicates("save_plan", added, VEC, failed) == 0
    removed = {"title": "spring plan", "plan": {"steps": FIRST["plan"]["steps"]}}
    assert count_failed_duplicates("save_plan", removed, VEC, failed) == 0
    item_key = {"title": "spring plan",
                "plan": _plan(steps=[{"name": "collect", "days": 2, "after": "start"}])}
    assert count_failed_duplicates("save_plan", item_key, VEC, failed) == 0


def test_a_number_wording_or_order_change_is_still_a_repeat():
    failed = [_failed(FIRST)] * 2
    unchanged = json.loads(json.dumps(FIRST))
    number = {"title": "spring plan",
              "plan": _plan(steps=[{"name": "collect", "days": 3}, {"name": "review", "days": 1}])}
    wording = {"title": "the spring plan", "plan": _plan(owner="the first team")}
    order = {"title": "spring plan",
             "plan": _plan(steps=[{"name": "review", "days": 1}, {"name": "collect", "days": 2}])}
    for args in (unchanged, number, wording, order):
        assert count_failed_duplicates("save_plan", args, VEC, failed) == 2, args


def test_a_new_order_of_unlike_items_is_still_a_repeat():
    """Items with different keys in a new order: the shape has no index, so the same."""
    mixed = {"title": "spring plan",
             "plan": _plan(steps=[{"name": "collect", "days": 2}, {"name": "review", "after": "collect"}])}
    failed = [_failed(mixed)] * 2
    swapped = json.loads(json.dumps(mixed))
    swapped["plan"]["steps"].reverse()
    assert count_failed_duplicates("save_plan", swapped, VEC, failed) == 2


# ── end to end through the real loop ───────────────────────────────────────────


class _Bot(CognitiveAgent):
    role = "a careful planning assistant"

    def run(self, task):
        return self.think(task)


class _Substrate:
    """Replays the model's turns; the tool refuses until the plan has checks and no
    nested note; every action embeds to the same vector."""

    def __init__(self, turns):
        self._turns = list(turns)
        self.executed = []

    def generate(self, session_token_id=None, prompt="", **kw):
        # After the scripted calls the model answers; a veto re-prompts it.
        return self._turns.pop(0) if self._turns else _DONE

    def embed(self, text):
        return list(VEC)

    def execute_tool(self, tool_name, args_json="", **_kw):
        args = json.loads(args_json or "{}")
        self.executed.append(args)
        plan = args.get("plan", {})
        error = ("plan has no checks" if "checks" not in plan
                 else "plan: key note not allowed here" if "note" in plan else "")
        body = {"saved": True} if not error else {}
        return {"result_json": json.dumps(body), "result_cid": "", "denied": False,
                "deny_reason": "", "error": error, "arg_hash": "", "result_hash": ""}


_DONE = json.dumps({"action": "final_answer", "answer": "done", "type": "text"})


def _call(args):
    return json.dumps({"action": "tool_call", "tool": "save_plan", "args": args})


def _run(*calls):
    sub = _Substrate([_call(c) for c in calls])
    bot = _Bot(agent_id="planner")
    bot.substrate = sub
    run_think(bot, AgentTask(text="save the spring plan"))
    return sub


def test_the_loop_runs_a_call_that_corrects_both_named_errors():
    """Two refusals for two different reasons; the third call moves the key the second
    refusal named. It must reach the tool, and the tool accepts it."""
    corrected = {"title": "spring plan", "note": "adds the checks",
                 "plan": _plan(checks=[{"step": "review", "by": "lead"}])}
    sub = _run(FIRST, SECOND, corrected)
    assert len(sub.executed) == 3, sub.executed
    assert sub.executed[-1] == corrected


def _days(n):
    args = json.loads(json.dumps(FIRST))
    args["plan"]["steps"][0]["days"] = n
    return args


def test_the_loop_still_blocks_a_retry_that_changes_only_a_number():
    """Two refusals of the same shape (ADR-0413: two failed duplicates); a third call
    that changes only a number is blocked and never reaches the tool."""
    sub = _run(_days(2), _days(3), _days(5))
    assert len(sub.executed) == 2, sub.executed
