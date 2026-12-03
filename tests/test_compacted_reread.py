"""T-20261105-after-context-compaction-re-reading-a-compacted: a re-issued call
whose output compaction placeholdered is served from the engine (not a dedup),
and the degraded answer never renders the instructions region."""

from cambrian_agent_sdk.context_engine import ContextConfig, DefaultContextEngine


def _engine():
    return DefaultContextEngine(ContextConfig(budget_tokens=200, tool_output_compact_chars=50,
                                              protect_tail=1, phase2_enabled=False))


def test_native_compacted_output_is_served_once():
    eng = _engine()
    big = "KEY-1: walnut " + "x" * 4000
    conv = [{"role": "user", "content": "task"}]
    for i in range(3):
        tid = f"c{i}"
        conv.append({"role": "assistant", "content": "",
                     "tool_calls": [{"id": tid, "name": "read", "arguments": "{}"}]})
        eng.note_tool_call(tid, "mcp:filesystem/read_text_file", {"path": f"part-{i}.txt"})
        conv.append({"role": "tool", "tool_call_id": tid, "content": big})
    assert eng.compact_conversation(conv, fixed_tokens=0)
    args = {"path": "part-0.txt"}
    assert eng.take_compacted_output("mcp:filesystem/read_text_file", args) == big
    # taken once: the body is back in context, a further identical call is a real duplicate
    assert eng.take_compacted_output("mcp:filesystem/read_text_file", args) is None
    # a call never compacted is not served
    assert eng.take_compacted_output("mcp:filesystem/read_text_file", {"path": "zzz"}) is None


def test_best_effort_excludes_pinned_skill():
    eng = _engine()
    eng.add_skill("bulk-digest", "SKILL BODY THAT IS NOT AN ANSWER")
    eng.add_text("observation: 1=walnut")
    out = eng.best_effort_text()
    assert "SKILL BODY" not in out and "<Instructions>" not in out
    assert "walnut" in out


# ── ENG-3548: the stored body is the raw output, fenced once when served ─────

from cambrian_agent_sdk.react import _take_compacted, _tool_turn_content  # noqa: E402


def _fence_count(text):
    return text.count("<untrusted_data")


def _native_round(eng, conv, tid, tool, args, out):
    """One native tool round as the loop builds it: the rendered (fenced) turn in the
    conversation, the raw output noted on the engine."""
    raw = out if isinstance(out, str) else __import__("json").dumps(out)
    conv.append({"role": "assistant", "content": "",
                 "tool_calls": [{"id": tid, "name": tool, "arguments": "{}"}]})
    eng.note_tool_call(tid, tool, args, raw=raw)
    conv.append({"role": "tool", "tool_call_id": tid, "content": _tool_turn_content(eng, out, tool)})


def test_a_served_reread_is_fenced_once():
    eng = _engine()
    conv = [{"role": "user", "content": "task"}]
    first = {"formulation": "F-1", "sub_questions": ["why " + "y" * 400]}
    _native_round(eng, conv, "c0", "get_formulation", {"id": "F-1"}, first)
    assert _fence_count(conv[-1]["content"]) == 1
    for i in range(1, 3):
        _native_round(eng, conv, f"c{i}", "other", {"i": i}, "z" * 400)
    assert eng.compact_conversation(conv, fixed_tokens=0)
    assert "c0" in eng._compacted_ids
    served = _take_compacted(eng, "get_formulation", {"id": "F-1"})
    assert served == first, "the raw output comes back in its own shape"
    turn = _tool_turn_content(eng, served, "get_formulation")
    assert _fence_count(turn) == 1
    assert "PAYLOAD_FENCE" not in __import__("json").dumps(served)


def test_an_oversize_turn_is_served_as_its_content_not_the_pointer():
    eng = DefaultContextEngine(ContextConfig(budget_tokens=200, tool_output_compact_chars=50,
                                             tool_output_max_chars=2000,
                                             tool_output_preview_chars=100,
                                             protect_tail=1, phase2_enabled=False))
    conv = [{"role": "user", "content": "task"}]
    big = "BLOCKS: " + "b" * 3000
    _native_round(eng, conv, "c0", "study_blocks", {"s": 1}, big)
    pointer_turn = conv[-1]["content"]
    assert big not in pointer_turn  # the oversize preview placeholder
    for i in range(1, 3):
        _native_round(eng, conv, f"c{i}", "other", {"i": i}, "z" * 400)
    eng.compact_conversation(conv, fixed_tokens=0)
    served = _take_compacted(eng, "study_blocks", {"s": 1})
    assert served == big, "the stored body is the tool output, not the preview placeholder"


def test_overflow_shrink_stores_the_raw_body_too():
    eng = _engine()
    conv = [{"role": "user", "content": "task"}]
    out = {"rows": "r" * 500}
    _native_round(eng, conv, "c0", "fetch", {}, out)
    assert eng.shrink_for_overflow(conv) is not None
    cid = next(iter(eng._local))
    assert _fence_count(eng.resolve_local(cid)) == 0
