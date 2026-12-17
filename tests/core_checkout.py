"""Where the SDK's parity tests find cambrian-core (CAMBR-DF192).

The parity tests compare the SDK with core main: the proto, the prompt library, the
payload fence, the profile and skill-summary fixtures and the shipped profiles. They read
core from:

- ``CAMBRIAN_CORE_DIR`` when it is set: the HQ gates export a clean copy of one core main
  commit there (``.hq-gates/sdk-with-core.sh``) and name the commit in
  ``CAMBRIAN_CORE_COMMIT``. HQ's own multi-repository gate (HQ-DF324) will set the same
  variable, so the name stays fixed.
- else the sibling ``../cambrian-core`` checkout, the workspace layout on a developer's
  machine and in the GitHub CI job.

``CAMBRIAN_REQUIRE_CORE=1`` (set by the HQ gates) makes a missing core a failure, not a
skip: a parity check that quietly does not run is worse than none. Without it, a missing
core skips the parity tests, which keeps a standalone SDK checkout green on a laptop.

Contract order: a change that touches core and the SDK together (a proto change, a prompt,
a fixture) merges in core first, because the SDK's gate compares with core main.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

CORE_DIR_ENV = "CAMBRIAN_CORE_DIR"
CORE_COMMIT_ENV = "CAMBRIAN_CORE_COMMIT"
REQUIRE_ENV = "CAMBRIAN_REQUIRE_CORE"

_SIBLING = Path(__file__).resolve().parents[2] / "cambrian-core"


def required() -> bool:
    """True when a missing core must fail the run (the HQ gates)."""
    return os.environ.get(REQUIRE_ENV, "").strip() not in ("", "0")


def root() -> Path:
    """The core checkout the parity tests read."""
    raw = os.environ.get(CORE_DIR_ENV, "").strip()
    return Path(raw) if raw else _SIBLING


def commit() -> str:
    """The core commit the tests run against, when the gate names it."""
    return os.environ.get(CORE_COMMIT_ENV, "").strip()


def problem() -> str:
    """Why the core checkout cannot be used, or "" when it can."""
    if required() and not os.environ.get(CORE_DIR_ENV, "").strip():
        return f"{REQUIRE_ENV} is set but {CORE_DIR_ENV} is not"
    r = root()
    if not r.is_dir():
        return f"no cambrian-core checkout at {r}"
    if not (r / "api" / "proto" / "cambrian.proto").is_file():
        return f"{r} holds no cambrian-core checkout (api/proto/cambrian.proto is missing)"
    return ""


def missing(path: Path) -> bool:
    """Skip condition for one core file: never true when core is required, so a
    missing file then fails the test that reads it."""
    return not path.exists() and not required()


SKIP_REASON = f"cambrian-core not found: set {CORE_DIR_ENV} or check core out beside sdk/ (CAMBR-DF192)"


def needs(path: Path) -> pytest.MarkDecorator:
    """The skip mark for a test that reads ``path`` in core."""
    return pytest.mark.skipif(missing(path), reason=SKIP_REASON)
