"""A vetoed call tells the agent how to go on, and ask_person says what may be asked.

T-20261201-a-blocked-study-agent-asks-the-person-to (owner decision 2026-12-01,
option a): in a live run a study agent whose design call the recurrence veto
blocked asked the person how to unblock the platform. The fix is generic: the
veto note says what the agent can change (a new id, the arguments that caused
the failure, another tool), the gate treats a call with a new id as a new action,
and the ask_person tool text limits questions to what the person knows.
"""
import json

from cambrian_agent_sdk import AgentTask, CognitiveAgent, react, tool
from cambrian_agent_sdk import prompt_library as pl
from cambrian_agent_sdk.react import _KERNEL_VERB_DEFS, build_tool_definitions, run_think
from cambrian_agent_sdk.recurrence import count_failed_duplicates
from cambrian_agent_sdk.working_memory import ToolCard

# ── unit: the tool text ─────────────────────────────────────────────────────

def test_ask_person_tool_text_states_what_may_be_asked():
    desc = _KERNEL_VERB_DEFS["ask_person"]["description"]
    for phrase in ("what the person knows", "dates, goals, domain facts and decisions",
                   "Never ask about the platform", "ids, blocks, operators, tool errors",
                   "Never ask which method, design or tool to use", "You decide those yourself"):
        assert phrase in desc, phrase
    for section in ("ask-person-text", "ask-person-native"):
        body = pl.fragment("react-control-verbs", section).body
        assert "never about platform internals or method choices" in body, section


def test_control_verbs_v3_changes_only_the_ask_person_sections():
    v2 = pl.sections(pl.get_version("react-control-verbs", 2))
    v3 = pl.sections(pl.get_version("react-control-verbs", 3))
    assert set(v2) == set(v3)
    changed = {n for n in v2 if v2[n].body != v3[n].body}
    assert changed == {"ask-person", "ask-person-text", "ask-person-native"}
    assert pl.get("react-control-verbs").version == 3


def test_ask_person_definition_reaches_the_offered_tools():
    class Plain(CognitiveAgent):
        role = "r"

    defs, _ = build_tool_definitions(Plain(agent_id="a"), [], include_final=True,
                                     kernel_verbs=["ask_person"])
    ask = next(d for d in defs if d["name"] == "ask_person")
    assert "Never ask about the platform" in ask["description"]


# ── unit: the veto message ──────────────────────────────────────────────────

def test_veto_note_says_what_the_agent_can_change():
    note = react._nudge("vetoed", tool="'design_study'", count=2)
    assert note.startswith("<note>VETOED: 'design_study' already failed 2 times")
    for phrase in ("was not run", "a new id", "corrected arguments", "a different design",
                   "use another tool", "do not ask the person"):
        assert phrase in note, phrase
    assert "study" not in note.replace("design_study", ""), "the note is generic"


def test_nudges_v7_changes_only_the_vetoed_section():
    v6 = pl.sections(pl.get_version("react-nudges", 6))
    v7 = pl.sections(pl.get_version("react-nudges", 7))
    assert set(v6) == set(v7)
    assert {n for n in v6 if v6[n].body != v7[n].body} == {"vetoed"}
    # react-nudges v8 (ENG-3419) rewrites retry-once and lane-stuck; vetoed is unchanged.
    assert pl.get("react-nudges").version >= 7
    assert pl.fragment("react-nudges", "vetoed").body == v7["vetoed"].body


def _failed(tool_name, args, vec):
    card = ToolCard(tool=tool_name, args=args, status="error", summary="boom")
    card.action_vec = vec
    return card


def test_gate_counts_a_new_id_as_a_new_action():
    """Semantic near-duplicates still count, unless the calls name different ids."""
    vec = [1.0, 0.0]
    cards = [_failed("make", {"thing_id": "a", "spec": "x"}, vec)] * 2
    assert count_failed_duplicates("make", {"thing_id": "a", "spec": "x "}, vec, cards) == 2
    assert count_failed_duplicates("make", {"thing_id": "b", "spec": "x"}, vec, cards) == 0
    cards_id = [_failed("get", {"id": "1"}, vec)] * 2
    assert count_failed_duplicates("get", {"id": "2"}, vec, cards_id) == 0
    # A call that adds an id the failed one lacked names a different thing too.
    assert count_failed_duplicates("make", {"thing_id": "a", "spec": "x", "parent_id": "p"},
                                   vec, cards) == 0
    # Exact repeats are vetoed whatever their keys.
    assert count_failed_duplicates("get", {"id": "1"}, None, cards_id) == 2


# ── end to end through the real loop ────────────────────────────────────────

class StudyBot(CognitiveAgent):
    role = "a study designer"
    ran = []

    def run(self, task):
        return self.think(task)

    @tool
    def design_study(self, study_id: str, question: str) -> str:
        """Design and start a study."""
        StudyBot.ran.append(study_id)
        if study_id == "s1":
            raise ValueError("invalid: study s1 already exists")
        return json.dumps({"study": study_id, "started": True})


class _FollowsTheNote:
    """A fake model that does what the latest loop note tells it: a stand-in for the
    model's judgement, so the test fails when the note gives it nothing to change.

    It retries the same design until the loop vetoes it. Then, if the veto note
    names a new id as a way on, it calls the tool again with a new id; otherwise
    it does what the live agent did and asks the person.
    """

    def __init__(self):
        self.tools_offered = []
        self.calls = []
        self.saw_veto = ""

    def embed(self, text):
        return [1.0, 0.0, 0.0]  # every call embeds alike: only ids tell them apart

    def generate(self, session_token_id=None, prompt="", **kw):
        return "The study id is taken; use a new one."  # the reflection call

    def generate_with_tools(self, session_token_id=None, messages=None, tools=None, **kw):
        self.tools_offered = [t["name"] for t in (tools or [])]
        text = json.dumps(messages or [])
        if "VETOED" in text and not self.saw_veto:
            i = text.index("VETOED")
            self.saw_veto = json.loads('"' + text[i:text.index("</note>", i)] + '"')
        if any(c[0] == "design_study" and c[1].get("study_id") == "s2" for c in self.calls):
            return self._emit("final_answer", {"answer": "study s2 started"})
        if self.saw_veto:
            if "a new id" in self.saw_veto:
                return self._emit("design_study", {"study_id": "s2", "question": "why late?"})
            return self._emit("ask_person", {"questions": ["Can the operator reset the block?"],
                                             "reason": "the design call is vetoed"})
        return self._emit("design_study", {"study_id": "s1", "question": "why late?"})

    def _emit(self, name, args):
        self.calls.append((name, args))
        return ("", [{"id": f"c{len(self.calls)}", "name": name,
                      "arguments": json.dumps(args)}], "tool_use")


def _lane_task():
    return AgentTask(text="Why are deliveries late?", context={
        "_lane": "single_agent", "_lane_max_tool_rounds": "50", "_lane_max_wall_seconds": "3600",
        "_lane_stuck_same_result": "4", "_lane_stuck_same_failure": "3"})


def test_after_a_vetoed_call_the_next_step_is_a_platform_action():
    StudyBot.ran = []
    model = _FollowsTheNote()
    bot = StudyBot(agent_id="study-designer")
    bot.substrate = model
    res = run_think(bot, _lane_task(), seed_system_tools=False)

    assert "ask_person" in model.tools_offered, "the lane's top-level agent may ask"
    assert model.saw_veto, "the third identical call was vetoed"
    names = [n for n, _ in model.calls]
    veto_at = 2  # calls 0 and 1 ran and failed; call 2 was vetoed unexecuted
    assert names[:3] == ["design_study"] * 3
    assert names[veto_at + 1] == "design_study" and model.calls[veto_at + 1][1]["study_id"] == "s2"
    assert "ask_person" not in names
    assert StudyBot.ran == ["s1", "s1", "s2"], "the vetoed call never ran; the new id did"
    assert res.type != "input_required"
    assert "s2" in res.data.decode()


def test_the_old_veto_note_left_the_agent_asking_the_person(monkeypatch):
    """The same run with the v6 note: the agent finds nothing to change and asks."""
    old = pl.fragment("react-nudges", "vetoed", version=6)
    monkeypatch.setattr(react, "_nudge", lambda section, **v: (
        old.render(v) if section == "vetoed" else pl.fragment("react-nudges", section).render(v)))
    StudyBot.ran = []
    model = _FollowsTheNote()
    bot = StudyBot(agent_id="study-designer")
    bot.substrate = model
    res = run_think(bot, _lane_task(), seed_system_tools=False)
    assert res.type == "input_required"
