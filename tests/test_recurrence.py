"""ADR-0041 D4: the recurrent reconciliation gate detection logic."""

import json

from cambrian_agent_sdk import AgentTask, CognitiveAgent
from cambrian_agent_sdk.react import run_think
from cambrian_agent_sdk.recurrence import (
    count_failed_duplicates,
    count_successful_duplicates,
)
from cambrian_agent_sdk.working_memory import ToolCard


def _failed(tool, args, action_vec=None):
    c = ToolCard.from_result(tool, args, {"error": "DEADLINE_EXCEEDED"})
    c.action_vec = action_vec
    return c


def _ok(tool, args, action_vec=None):
    c = ToolCard.from_result(tool, args, {"content": "ok"})  # status ok
    c.action_vec = action_vec
    return c


def test_exact_arg_duplicate_of_failure_counts():
    cards = [_failed("execute_command", {"command": "find . -size +1M"})]
    assert count_failed_duplicates("execute_command", {"command": "find . -size +1M"}, None, cards) == 1


def test_success_is_not_a_duplicate():
    ok = ToolCard.from_result("execute_command", {"command": "ls"}, {"out": "files"})  # status ok
    assert count_failed_duplicates("execute_command", {"command": "ls"}, None, [ok]) == 0


def test_different_tool_is_not_a_duplicate():
    cards = [_failed("read_file", {"path": "/x"})]
    assert count_failed_duplicates("write_file", {"path": "/x"}, None, cards) == 0


def test_novel_action_is_zero():
    cards = [_failed("execute_command", {"command": "find . -size +1M"})]
    assert count_failed_duplicates("execute_command", {"command": "ls -la"}, None, cards) == 0


def test_semantic_near_duplicate_detected_not_just_hash():
    """`+1048576` vs `+1M`: different arg strings (exact-hash MISSES) but a
    near-identical action — caught semantically via the cached action embeddings."""
    prior = _failed("execute_command", {"command": "find . -size +1048576"}, action_vec=[1.0, 0.0])
    proposed_vec = [0.99, 0.01]  # ~same direction
    n = count_failed_duplicates(
        "execute_command", {"command": "find . -size +1M"}, proposed_vec, [prior], threshold=0.85,
    )
    assert n == 1


def test_semantic_below_threshold_not_a_duplicate():
    prior = _failed("execute_command", {"command": "find . -size +1M"}, action_vec=[1.0, 0.0])
    orthogonal = [0.0, 1.0]  # cosine 0 < threshold
    assert count_failed_duplicates("execute_command", {"command": "grep x"}, orthogonal, [prior]) == 0


# ── count_successful_duplicates: the symmetric guard ───────────────────────────


def test_repeated_successful_action_is_a_duplicate():
    """The loop bug: same tool + same args already succeeded → idempotent no-op."""
    cards = [_ok("mcp:filesystem/write_file", {"path": "hello.txt", "content": "hi"})]
    assert count_successful_duplicates(
        "mcp:filesystem/write_file", {"path": "hello.txt", "content": "hi"}, None, cards
    ) == 1


def test_distinct_successful_calls_are_not_duplicates():
    """A real multi-step plan: writing a DIFFERENT file must never trip the guard."""
    cards = [_ok("mcp:filesystem/write_file", {"path": "a.txt", "content": "hi"})]
    assert count_successful_duplicates(
        "mcp:filesystem/write_file", {"path": "b.txt", "content": "hi"}, None, cards
    ) == 0


def test_failure_is_not_a_successful_duplicate():
    """A prior FAILURE of the same action is the other gate's business, not this one."""
    cards = [_failed("write_file", {"path": "x"})]
    assert count_successful_duplicates("write_file", {"path": "x"}, None, cards) == 0


def test_successful_semantic_near_duplicate_detected():
    prior = _ok("write_file", {"path": "hello.txt", "content": "hi"}, action_vec=[1.0, 0.0])
    proposed_vec = [0.99, 0.01]
    assert count_successful_duplicates(
        "write_file", {"path": "hello.txt", "content": "hi "}, proposed_vec, [prior], threshold=0.85
    ) == 1


# ── which target a call names (live run: kind pcba vetoed after kind smt_line) ──


def test_a_call_on_another_kind_is_not_a_repeat_of_a_failed_call():
    """Two failed list_objects calls on kind smt_line must not veto kind pcba,
    even when every call embeds alike."""
    vec = [1.0, 0.0]
    failed = [_failed("list_objects", {"kind": "smt_line", "fields": ["id"], "page_size": 5}, vec),
              _failed("list_objects", {"kind": "smt_line", "page_size": 5}, vec)]
    pcba = {"kind": "pcba", "fields": ["id", "line"], "page_size": 5}
    assert count_failed_duplicates("list_objects", pcba, vec, failed) == 0


def test_a_true_repeat_on_the_same_kind_is_still_counted():
    vec = [1.0, 0.0]
    failed = [_failed("list_objects", {"kind": "smt_line", "page_size": 5}, vec)] * 2
    # same kind, cosmetic changes: a number and the case of the name
    assert count_failed_duplicates("list_objects", {"kind": "smt_line", "page_size": 10},
                                   vec, failed) == 2
    assert count_failed_duplicates("list_objects", {"kind": "SMT_LINE", "page_size": 5},
                                   vec, failed) == 2
    # an exact repeat is counted whatever the embedding
    assert count_failed_duplicates("list_objects", {"kind": "smt_line", "page_size": 5},
                                   None, failed) == 2


def test_another_path_or_object_name_is_a_new_target():
    vec = [1.0, 0.0]
    failed = [_failed("read_file", {"path": "/data/a.csv"}, vec)] * 2
    assert count_failed_duplicates("read_file", {"path": "/data/b.csv"}, vec, failed) == 0


def test_free_text_and_numbers_stay_semantic():
    """Magnitudes and sentences are not names: a cosmetic change is still a repeat."""
    vec = [1.0, 0.0]
    failed = [_failed("find", {"size": "+1048576", "note": "big files"}, vec)] * 2
    assert count_failed_duplicates("find", {"size": "+1M", "note": "the big files"},
                                   vec, failed) == 2


def test_already_done_guard_uses_the_same_target_identity():
    """A successful call on one kind or id does not mark another as already done."""
    vec = [1.0, 0.0]
    ok = [_ok("list_objects", {"kind": "smt_line", "page_size": 5}, vec)]
    assert count_successful_duplicates("list_objects", {"kind": "pcba", "page_size": 5},
                                       vec, ok) == 0
    assert count_successful_duplicates("get", {"id": "2"}, vec, [_ok("get", {"id": "1"}, vec)]) == 0
    assert count_successful_duplicates("list_objects", {"kind": "smt_line", "page_size": 6},
                                       vec, ok) == 1


def test_cambr_tk353_a_missing_none_or_number_is_not_a_name_for_the_target_rule():
    """CAMBR-TK353: the name rule compares two values only when both are name-like
    text. A missing argument, None or a number on one side must not crash, and must
    not make the calls different targets; the semantic match decides as before. A
    change of case only is still the same target; two different names are not.
    Behaviour is unchanged by TK353 (only the type of _is_name_token): this test
    passes on the code before it too."""
    vec = [1.0, 0.0]
    for failed_args, now_args in [
        ({"kind": "smt_line", "page_size": 5}, {"page_size": 5}),           # missing now
        ({"page_size": 5}, {"kind": "smt_line", "page_size": 5}),           # missing before
        ({"kind": "smt_line", "page_size": 5}, {"kind": None, "page_size": 5}),
        ({"kind": None, "page_size": 5}, {"kind": "smt_line", "page_size": 5}),
        ({"kind": "smt_line", "page_size": 5}, {"kind": 7, "page_size": 5}),
        ({"kind": 7, "page_size": 5}, {"kind": "smt_line", "page_size": 5}),
    ]:
        failed = [_failed("list_objects", failed_args, vec)] * 2
        assert count_failed_duplicates("list_objects", now_args, vec, failed) == 2, (failed_args, now_args)
    failed = [_failed("list_objects", {"kind": "smt_line"}, vec)] * 2
    assert count_failed_duplicates("list_objects", {"kind": "Smt_Line"}, vec, failed) == 2
    assert count_failed_duplicates("list_objects", {"kind": "pcba"}, vec, failed) == 0


# ── CAMBR-DF324: a changed name inside a structured argument is a correction ───
#
# At the top level a changed name-like value already makes a new target. Inside an
# object or a list it must too: a call that changes one item's mode from ``final`` to
# ``draft`` is the change a tool asked for, not a repeat of the refused call. The same
# names in a new order, or in another case, are still a repeat.

_DF324_VEC = [1.0, 0.0]  # every call embeds alike: only the target rules tell them apart


def _df324_routes(*modes):
    items = [{"name": n, "mode": m, "weight": 1}
             for n, m in zip(("north", "south"), modes, strict=True)]
    return {"title": "route list", "routes": {"items": items, "owner": "team one"}}


def _df324_failed(args):
    c = ToolCard.from_result("save_routes", args, {"error": "item north may not be final yet"})
    c.action_vec = _DF324_VEC
    return c


def test_a_changed_nested_name_is_not_a_repeat(record_property):
    record_property("work_item", "CAMBR-DF324")
    failed = [_df324_failed(_df324_routes("final", "draft"))] * 2
    assert count_failed_duplicates("save_routes", _df324_routes("draft", "draft"), _DF324_VEC, failed) == 0


def test_the_same_nested_names_in_a_new_order_are_a_repeat(record_property):
    record_property("work_item", "CAMBR-DF324")
    failed = [_df324_failed(_df324_routes("final", "draft"))] * 2
    swapped = json.loads(json.dumps(_df324_routes("final", "draft")))
    swapped["routes"]["items"].reverse()
    assert count_failed_duplicates("save_routes", swapped, _DF324_VEC, failed) == 2


def test_a_nested_change_of_case_only_is_a_repeat(record_property):
    record_property("work_item", "CAMBR-DF324")
    failed = [_df324_failed(_df324_routes("final", "draft"))] * 2
    assert count_failed_duplicates("save_routes", _df324_routes("FINAL", "Draft"), _DF324_VEC, failed) == 2


_DF324_DONE = json.dumps({"action": "final_answer", "answer": "done", "type": "text"})


class _DF324Bot(CognitiveAgent):
    role = "a careful planning assistant"

    def run(self, task):
        return self.think(task)


class _DF324Substrate:
    """The tool refuses while item north is final; every action embeds alike."""

    def __init__(self, calls):
        self._turns = [json.dumps({"action": "tool_call", "tool": "save_routes", "args": c})
                       for c in calls]
        self.executed = []

    def generate(self, session_token_id=None, prompt="", **kw):
        return self._turns.pop(0) if self._turns else _DF324_DONE

    def embed(self, text):
        return list(_DF324_VEC)

    def execute_tool(self, tool_name, args_json="", **_kw):
        args = json.loads(args_json or "{}")
        self.executed.append(args)
        north = next(i for i in args["routes"]["items"] if i["name"] == "north")
        error = "item north may not be final yet" if north["mode"] == "final" else ""
        return {"result_json": json.dumps({} if error else {"saved": True}), "result_cid": "",
                "denied": False, "deny_reason": "", "error": error, "arg_hash": "",
                "result_hash": ""}


def test_the_loop_runs_a_call_that_changes_the_named_nested_value(record_property):
    """Two refusals; the third call changes the one name the refusal pointed at."""
    record_property("work_item", "CAMBR-DF324")
    first = _df324_routes("final", "draft")
    second = json.loads(json.dumps(first))
    second["routes"]["items"][0]["weight"] = 2
    sub = _DF324Substrate([first, second, _df324_routes("draft", "draft")])
    bot = _DF324Bot(agent_id="planner")
    bot.substrate = sub
    run_think(bot, AgentTask(text="save the route list"))
    assert len(sub.executed) == 3, sub.executed
    assert sub.executed[-1]["routes"]["items"][0]["mode"] == "draft"
