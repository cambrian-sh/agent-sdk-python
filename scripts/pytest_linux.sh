#!/usr/bin/env bash
# Run the SDK's Linux-only tests in a Linux container and write their JUnit report
# (CAMBR-TK356). The sdk commit gate runs on a Windows machine, where these tests skip;
# .hq/repo.yaml runs this script as its own test entry, so they pass or fail for real.
#
# Usage: scripts/pytest_linux.sh [repo root]     (default: this script's repository)
# Writes .hq/out/junit-linux.xml. Exit 0 only when every test ran and passed.
#
# Every sdk gate on this machine needs Docker running. The script fails, never passes,
# when Docker is down, the image is missing, pip fails, no test runs or a test skips.
#
# What enters the container: only the files the tests read, each mounted read-only, and
# a fresh folder for the report. No other repository file (no .env), no host environment
# variable, no capability. The container has a memory limit and a time limit, and it is
# removed on every way out of this script.
set -u
export MSYS_NO_PATHCONV=1  # Git Bash: hand docker the paths as written

# python:3.13-slim, pinned by digest: the image must already be on the machine.
IMAGE="python@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f"
# The versions uv.lock resolves for the dev extra; --no-deps installs exactly these.
PINS="pytest==9.1.1 pluggy==1.6.0 iniconfig==2.3.0 packaging==26.3 pygments==2.20.0"
TESTS="tests/test_pytest_capped_runner.py"
# Read by the tests: pytest settings, the session guard and its core-checkout helper,
# the runner under test.
MOUNTS="pyproject.toml tests/conftest.py tests/core_checkout.py scripts/pytest_capped.sh $TESTS"
PIP_FAILED=97     # the container's exit status when pip fails; pytest uses 1-5
MEMORY="1g"       # the runaway test caps itself at 256 MB inside this
TIME_LIMIT=300    # seconds, for the whole container run

fail() { echo "pytest-linux: $*" >&2; exit 1; }

repo="$(cd "${1:-$(dirname "$0")/..}" && pwd)" || fail "no repository at ${1:-}"
out_dir="$repo/.hq/out"
report="$out_dir/junit-linux.xml"
mkdir -p "$out_dir" || fail "cannot make $out_dir"
# An old report must never be read as this run's result.
rm -f -- "$report"
[ ! -e "$report" ] || fail "cannot delete the old report $report"

winpath() { (cd "$1" && { pwd -W 2>/dev/null || pwd; }); }

command -v docker >/dev/null 2>&1 || fail "the docker command is missing; every sdk gate on this machine needs Docker"
docker info >/dev/null 2>&1 || fail "Docker is not running or not reachable (docker info failed); every sdk gate on this machine needs Docker"
docker image inspect "$IMAGE" >/dev/null 2>&1 || fail "image $IMAGE is not on this machine; pull it by that digest first"

args=()
for f in $MOUNTS; do
  [ -f "$repo/$f" ] || fail "missing file $f"
  args+=(-v "$(winpath "$(dirname "$repo/$f")")/$(basename "$f"):/src/$f:ro")
done

tmp="$(mktemp -d)" || fail "cannot make a temporary folder"
name="hq-pytest-linux-$$-$RANDOM"
cleanup() { docker rm -f "$name" >/dev/null 2>&1; rm -rf -- "${tmp:?}"; }
trap cleanup EXIT

start=$(date +%s)
timeout --kill-after=10 "$TIME_LIMIT" docker run --rm --name "$name" \
  --memory "$MEMORY" --memory-swap "$MEMORY" --pids-limit 256 \
  --cap-drop ALL --security-opt no-new-privileges \
  "${args[@]}" -v "$(winpath "$tmp"):/out" \
  "$IMAGE" sh -c '
    set -e
    pip install --no-deps --disable-pip-version-check --no-cache-dir --root-user-action=ignore -q '"$PINS"' \
      || { echo "pytest-linux: pip install failed" >&2; exit '"$PIP_FAILED"'; }
    cp -r /src /work && cd /work
    python -m pytest '"$TESTS"' -p no:cacheprovider -rs -o junit_family=xunit1 \
      --junitxml=/out/junit-linux.xml
  '
code=$?
elapsed=$(( $(date +%s) - start ))
if [ "$code" -eq 124 ] || [ "$code" -eq 137 ] && [ "$elapsed" -ge "$TIME_LIMIT" ]; then
  fail "the container run passed its time limit (${TIME_LIMIT} s) and was removed"
fi
[ "$code" -ne "$PIP_FAILED" ] || fail "pip could not install $PINS"
[ -s "$tmp/junit-linux.xml" ] || fail "the run wrote no JUnit report (exit $code)"
cp -- "$tmp/junit-linux.xml" "$report" || fail "cannot write $report"

# The suite line: <testsuite ... errors="E" failures="F" skipped="S" tests="T" ...>
suite="$(grep -o '<testsuite [^>]*>' "$report" | head -1)"
attr() { printf '%s' "$suite" | grep -o " $1=\"[0-9]*\"" | grep -o '[0-9][0-9]*'; }
tests="$(attr tests)"; skipped="$(attr skipped)"
[ -n "$tests" ] && [ "$tests" -gt 0 ] || fail "no test ran"
[ "${skipped:-0}" -eq 0 ] || fail "$skipped test(s) skipped; on Linux every test here must run"
[ "$code" -eq 0 ] || fail "pytest exited $code"
echo "pytest-linux: $tests passed in ${elapsed} s"
