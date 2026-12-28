"""ADR-0041 D4: the recurrent reconciliation gate.

The flat ReAct loop is a pure *feedforward sweep* (Recurrent Processing Theory):
it proposes an action and runs it, with no reentrant check against what already
happened — so it re-issues a failing call with cosmetic variations (the canonical
``find … -size +1048576`` then ``find … -size +1M``, both timing out).

This module is the *reentrant* pass: before a ``tool_call`` is committed, it
reconciles the proposed action against the episodic buffer and counts how many
prior **failed** cards it near-duplicates. The loop (``react.py``) turns that count
into a local escalation ladder (soft nudge → hard veto → escalate), mirroring the
kernel's FailureEscalationLadder (ADR-0037 D3) at Local-RP scale. It is *local
active inference*: act to reduce expected surprise rather than repeat it.

Detection combines an **exact** arg match (identical retries) with a **semantic**
cosine over the cached action embeddings (cosmetic-variation retries) — the latter
is why exact hashing alone is insufficient.
"""

from __future__ import annotations

import re
from typing import List, Optional, TypeGuard

from .working_memory import ToolCard, _cosine, action_text

# Cosine at/above which two same-tool actions are "the same action" (a deferred
# estimator — tuned in practice, not a calibrated constant).
DEFAULT_THRESHOLD = 0.85


def _is_id_key(key) -> bool:
    k = str(key).lower()
    return k == "id" or k.endswith("_id")


# A name-like value: one token with no whitespace that starts like a name, a path
# or a file name (``pcba``, ``smt_line``, ``/data/a.csv``, ``hello.txt``). It names
# WHICH thing a call acts on. Numbers and magnitudes (``1M``, ``+1048576``) and
# free text are left to the semantic match: changing them is a cosmetic variation.
_NAME_TOKEN = re.compile(r"[A-Za-z_/.~][\w./:@~-]*")


def _is_name_token(v) -> TypeGuard[str]:
    return isinstance(v, str) and len(v) <= 256 and _NAME_TOKEN.fullmatch(v) is not None


def _nested_shape(args) -> frozenset:
    """The key paths inside the structured arguments of a call, values left out.

    A dict key adds ``parent.key``; a list adds ``parent[]`` with no index, so a new
    order of items is the same shape. Top-level names are not paths of their own:
    a missing or extra top-level argument stays with the semantic match
    (CAMBR-TK353), only what lies inside an object or list argument counts.
    """
    paths = set()

    def walk(value, prefix):
        if isinstance(value, dict):
            for k, v in value.items():
                p = f"{prefix}.{k}"
                paths.add(p)
                walk(v, p)
        elif isinstance(value, list):
            for v in value:
                walk(v, prefix + "[]")

    if isinstance(args, dict):
        for k, v in args.items():
            walk(v, str(k))
    return frozenset(paths)


def _nested_names(args) -> tuple:
    """The name-like values inside the structured arguments of a call, by key path.

    Each name-like token (:func:`_is_name_token`) below the top level gives one
    ``(path, token)`` pair, case folded, with lists unindexed as in
    :func:`_nested_shape`. The pairs are sorted, so the result is a multiset: a new
    order of items or a change of case is the same, a changed name is not. Numbers
    and free text are left out; they stay with the semantic match. Top-level values
    are compared by :func:`_targets_differ` itself.
    """
    pairs = []

    def walk(value, prefix):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, f"{prefix}.{k}")
        elif isinstance(value, list):
            for v in value:
                walk(v, prefix + "[]")
        elif _is_name_token(value):
            pairs.append((prefix, value.casefold()))

    if isinstance(args, dict):
        for k, v in args.items():
            if isinstance(v, (dict, list)):
                walk(v, str(k))
    return tuple(sorted(pairs))


def _targets_differ(a, b) -> bool:
    """True when two calls name different targets, so they are not the same action
    however close their arguments embed.

    Two calls name different targets when:

    - an argument called ``id`` or ending in ``_id`` is present in either call with
      a different value (a design retried under a new study id is a new action);
    - an argument holds a name-like token in both calls and the tokens differ
      (``list_objects`` on kind ``pcba`` is not a retry of a failed call on kind
      ``smt_line``: in a live run the semantic match vetoed the working call);
    - the key paths inside their object or list arguments differ (CAMBR-DF324): a
      call that adds, removes or moves a key inside a structured argument corrects
      what the tool refused. In a live run the semantic match vetoed a call that
      moved one key the tool had named, so the agent never saw the next error;
    - a name-like value inside their object or list arguments differs, as a
      multiset per key path without case (CAMBR-DF324): a sub-item's ``mode``
      changed from ``confirmatory`` to ``exploratory`` is the change the tool asked
      for, as a changed name at the top level already is.

    Free text, numbers and the order of list items still go to the semantic match,
    so ``find -size +1048576`` then ``find -size +1M`` stays a repeat. Keyed on
    argument names, key paths and values only, never on a tool name.
    """
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    if _nested_shape(a) != _nested_shape(b):
        return True
    if _nested_names(a) != _nested_names(b):
        return True
    for k in set(a) | set(b):
        va, vb = a.get(k), b.get(k)
        if va == vb:
            continue
        if _is_id_key(k):
            return True
        # A change of case only (``PCBA`` for ``pcba``) is cosmetic: same target.
        if _is_name_token(va) and _is_name_token(vb) and va.casefold() != vb.casefold():
            return True
    return False


def count_failed_duplicates(
    tool: str,
    args,
    action_vec: Optional[List[float]],
    cards: List[ToolCard],
    threshold: float = DEFAULT_THRESHOLD,
) -> int:
    """Number of prior **failed** cards that near-duplicate this action.

    A prior card counts when it is a failure (``status`` error/denied), names the
    **same tool**, and matches the proposed action either **exactly** (identical
    canonical args) or **semantically** (``cosine(action embeddings) >= threshold``).
    A semantic match does not count when the two calls name different targets
    (:func:`_targets_differ`). ``0`` means a novel action — the gate lets it through.
    """
    sig = action_text(tool, args)
    n = 0
    for c in cards:
        if c.status not in ("error", "denied") or c.tool != tool:
            continue
        if action_text(c.tool, c.args) == sig:
            n += 1
        elif (action_vec and c.action_vec and not _targets_differ(args, c.args)
              and _cosine(action_vec, c.action_vec) >= threshold):
            n += 1
    return n


def count_successful_duplicates(
    tool: str,
    args,
    action_vec: Optional[List[float]],
    cards: List[ToolCard],
    threshold: float = DEFAULT_THRESHOLD,
) -> int:
    """Number of prior **successful** cards that near-duplicate this action.

    The symmetric twin of :func:`count_failed_duplicates`: where that gate stops
    the loop re-issuing a *failing* call, this one detects re-issuing an action
    that **already succeeded** — an idempotent no-op spin (e.g. writing the same
    file with the same content turn after turn).

    A prior card counts when it succeeded (``status`` ``"ok"``), names the **same
    tool**, and matches the proposed action either **exactly** (identical canonical
    args) or **semantically** (``cosine >= threshold``), unless the two calls name
    different targets (:func:`_targets_differ`). It is **content-keyed, not
    count-keyed**: a multi-step plan of *distinct* successful calls never trips it —
    only re-running the *same* call does. ``0`` means a genuinely new action.
    """
    sig = action_text(tool, args)
    n = 0
    for c in cards:
        if c.status != "ok" or c.tool != tool:
            continue
        if action_text(c.tool, c.args) == sig:
            n += 1
        elif (action_vec and c.action_vec and not _targets_differ(args, c.args)
              and _cosine(action_vec, c.action_vec) >= threshold):
            n += 1
    return n
