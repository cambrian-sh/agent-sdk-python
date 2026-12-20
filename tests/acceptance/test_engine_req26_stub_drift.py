"""Acceptance test for ENGINE-REQ-26: SDK proto stubs equal the core proto.

Scenario: ENGINE-REQ-26 Stub drift fails CI
  Given a core proto change that is not regenerated into the SDK stubs
  When CI runs
  Then the proto-sync check fails

The check is the one CI runs (``tests/test_proto_stub_parity.py`` with
``CAMBRIAN_SDK_REQUIRE_CORE_PROTO=1``, ``.github/workflows/ci.yml``). This test
copies core's ``api/proto`` into a temporary folder, adds a field to a message
there (a core change nobody regenerated), points the check at the copy and runs
it. The check must fail and name the new field. On the real core proto the same
check must pass, so the failure comes from the drift and not from the set-up.
"""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
from pathlib import Path

import pytest

pytest.importorskip("grpc_tools.protoc")

_TESTS = Path(__file__).resolve().parents[1]
# Core is found as the parity tests find it (tests/core_checkout.py, CAMBR-DF192):
# CAMBRIAN_CORE_DIR, which the HQ gates set to an export of core main, else the
# sibling ../cambrian-core checkout.
_CORE_ROOT = os.environ.get("CAMBRIAN_CORE_DIR", "").strip()
_CORE_PROTO = (
    Path(_CORE_ROOT) if _CORE_ROOT else Path(__file__).resolve().parents[3] / "cambrian-core"
) / "api" / "proto"


def _load_ci_check():
    spec = importlib.util.spec_from_file_location(
        "ci_proto_stub_parity", _TESTS / "test_proto_stub_parity.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_engine_req26_stub_drift_fails_ci(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_property
) -> None:
    record_property("scenarios", "Scenario: ENGINE-REQ-26 Stub drift fails CI")
    if not (_CORE_PROTO / "cambrian.proto").is_file():
        pytest.fail(f"core proto not found at {_CORE_PROTO}")
    check = _load_ci_check()
    monkeypatch.setattr(check, "_REQUIRED", True)

    # The stubs as shipped match the core proto: the check passes.
    monkeypatch.setattr(check, "_CORE_PROTO", _CORE_PROTO)
    (tmp_path / "clean").mkdir()
    check.test_vendored_cambrian_stub_matches_core_proto(tmp_path / "clean")

    # Given a core proto change that is not regenerated into the SDK stubs.
    changed = tmp_path / "core-proto"
    shutil.copytree(_CORE_PROTO, changed)
    proto = changed / "cambrian.proto"
    text = proto.read_text(encoding="utf-8")
    text, n = re.subn(
        r"(message Handoff \{)", r"\1\n  string acceptance_drift_probe = 9901;", text, count=1
    )
    assert n == 1, "message Handoff not found in core's cambrian.proto"
    proto.write_text(text, encoding="utf-8")

    # When CI runs the proto-sync check, then it fails and names the change.
    monkeypatch.setattr(check, "_CORE_PROTO", changed)
    (tmp_path / "drift").mkdir()
    with pytest.raises(AssertionError) as failed:
        check.test_vendored_cambrian_stub_matches_core_proto(tmp_path / "drift")
    assert "acceptance_drift_probe" in str(failed.value)
    assert "stale" in str(failed.value)
