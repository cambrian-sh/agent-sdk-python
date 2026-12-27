"""CAMBR-DF316: the Linux capped runner caps memory in use, not reserved address space.

scripts/pytest_capped.sh falls back to a ulimit when systemd-run is missing (containers,
most CI machines). The fallback was ``ulimit -v``, an address-space cap. A full run
reserves about 1.98 GB of address space (8 MB stack and up to 64 MB malloc arena per
thread) while it uses about 0.3 GB, so at the 2048 MB cap a late gRPC test could not
start a thread and failed or hung, about 3 runs in 107.

Both checks run the real script on a small cap, so they are cheap and do not depend on
how many threads the rest of the suite left behind:
- address space that is reserved but not written must not count against the cap;
- memory that is written must still be stopped at the cap (the runner exists for the
  CPython 3.13.1 recursion memory bomb, ENG-1604), and the runner must report it as 137.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("bash") is None or shutil.which("timeout") is None,
    reason="scripts/pytest_capped.sh is the Linux runner; Windows uses pytest_capped.ps1."
    " A Linux commit gate for these tests: CAMBR-TK356",
)

RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "pytest_capped.sh"
CAP_MB = 256

_RESERVE = """
import mmap

def test_reserve_without_writing():
    # 1 GiB of read-only anonymous address space: reserved, never written, never
    # committed. A malloc arena reserves its 64 MB the same way.
    m = mmap.mmap(-1, 1 << 30, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, prot=mmap.PROT_READ)
    m.close()
"""

_RUNAWAY = """
def test_runaway_allocation():
    held = []
    for _ in range(64):  # up to 4 GiB in 64 MiB steps, every page written
        held.append(bytearray(b"x") * (64 << 20))
"""


def _run(tmp_path: Path, name: str, body: str) -> subprocess.CompletedProcess:
    test = tmp_path / f"test_{name}.py"
    test.write_text(body, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "CAMBRIAN_PYTEST_"))}
    env["PYTEST_CAPPED_PYTHON"] = sys.executable
    return subprocess.run(
        ["bash", str(RUNNER), "--memory-mb", str(CAP_MB), "--timeout-sec", "60", "--",
         str(test), "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=90,
        preexec_fn=_lift_inherited_data_limit,
    )


def _lift_inherited_data_limit() -> None:
    # tests/conftest.py lowers this process's RLIMIT_DATA, and a child inherits it.
    # Lift it in the child so the runner's own cap is the only one that applies.
    import resource

    _soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
    resource.setrlimit(resource.RLIMIT_DATA, (hard, hard))


def test_reserved_address_space_does_not_count_against_the_cap(tmp_path, record_property):
    record_property("work_item", "CAMBR-DF316")
    proc = _run(tmp_path, "reserve", _RESERVE)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_written_memory_is_still_stopped_at_the_cap(tmp_path, record_property):
    record_property("work_item", "CAMBR-DF316")
    proc = _run(tmp_path, "runaway", _RUNAWAY)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 137, out
    assert "KILLED at the memory cap" in out, out
