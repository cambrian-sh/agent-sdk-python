"""The parity tests find core where the gate puts it, and fail there without it (CAMBR-DF192).

The HQ gates test sdk alone: they export one core main commit into a temporary folder and
set CAMBRIAN_CORE_DIR, CAMBRIAN_CORE_COMMIT and CAMBRIAN_REQUIRE_CORE=1. Before this, every
parity test read ../cambrian-core only, so in the gate all of them skipped.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import core_checkout


def _fake_core(root: Path) -> Path:
    (root / "api" / "proto").mkdir(parents=True)
    (root / "api" / "proto" / "cambrian.proto").write_text('syntax = "proto3";\n', encoding="utf-8")
    return root


def test_the_gate_copy_wins_over_the_sibling(tmp_path, monkeypatch):
    core = _fake_core(tmp_path / "core-main")
    monkeypatch.setenv(core_checkout.CORE_DIR_ENV, str(core))
    monkeypatch.setenv(core_checkout.CORE_COMMIT_ENV, "9ec150df8903")
    assert core_checkout.root() == core
    assert core_checkout.commit() == "9ec150df8903"
    assert core_checkout.problem() == ""


def test_without_the_variable_a_local_run_uses_the_sibling(monkeypatch):
    monkeypatch.delenv(core_checkout.CORE_DIR_ENV, raising=False)
    monkeypatch.delenv(core_checkout.REQUIRE_ENV, raising=False)
    assert core_checkout.root() == Path(core_checkout.__file__).resolve().parents[2] / "cambrian-core"


def test_required_without_the_variable_is_a_problem(tmp_path, monkeypatch):
    monkeypatch.setenv(core_checkout.REQUIRE_ENV, "1")
    monkeypatch.delenv(core_checkout.CORE_DIR_ENV, raising=False)
    assert "CAMBRIAN_CORE_DIR" in core_checkout.problem()


def test_required_with_an_empty_folder_is_a_problem(tmp_path, monkeypatch):
    monkeypatch.setenv(core_checkout.REQUIRE_ENV, "1")
    monkeypatch.setenv(core_checkout.CORE_DIR_ENV, str(tmp_path))
    assert "cambrian.proto" in core_checkout.problem()


def test_required_never_skips_a_missing_core_file(tmp_path, monkeypatch):
    monkeypatch.setenv(core_checkout.REQUIRE_ENV, "1")
    assert core_checkout.missing(tmp_path / "absent.json") is False
    monkeypatch.setenv(core_checkout.REQUIRE_ENV, "0")
    assert core_checkout.missing(tmp_path / "absent.json") is True


def test_a_required_run_stops_before_any_test_without_core(tmp_path, monkeypatch):
    """The conftest refuses to start: no test can skip silently in the gate."""
    here = Path(__file__).parent
    (tmp_path / "conftest.py").write_text((here / "conftest.py").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "core_checkout.py").write_text((here / "core_checkout.py").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "test_x.py").write_text("def test_x():\n    pass\n", encoding="utf-8")
    env = dict(os.environ)
    env[core_checkout.REQUIRE_ENV] = "1"
    env.pop(core_checkout.CORE_DIR_ENV, None)
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode != 0
    assert "cambrian-core is required here" in run.stdout + run.stderr
