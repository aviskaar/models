#!/bin/sh
# Task 2 gate on an Apple Silicon Mac: can it train Qwen4?
#
#   sh cyber/gate_train.sh /Volumes/<ssd>/cyber-data
#
# Downloads about 31 GB into that folder (more if it falls back), trains 50 steps,
# serves the adapter, and prints a result table to send back.
set -eu
ZORP_SHA=839fa35b3d549bc4bdc53be39d626b826dc81e48

[ $# -ge 1 ] || { echo "usage: sh cyber/gate_train.sh /Volumes/<ssd>/cyber-data" >&2; exit 2; }
ROOT=$1; shift
[ "$(uname -m)" = arm64 ] || { echo "needs an Apple Silicon Mac" >&2; exit 2; }
command -v uv >/dev/null || { echo "install uv first: brew install uv" >&2; exit 2; }
command -v git >/dev/null || { echo "install git first: xcode-select --install" >&2; exit 2; }
mkdir -p "$ROOT"
ROOT=$(cd "$ROOT" && pwd)
free=$(df -g "$ROOT" | awk 'NR==2 {print $4}')
[ "$free" -ge 60 ] || { echo "need 60 GB free in $ROOT, have $free" >&2; exit 2; }

REPO=$(cd "$(dirname "$0")/.." && pwd)
if [ -z "${ZORP_DIR:-}" ]; then
    ZORP_DIR=$ROOT/zorp
    [ -d "$ZORP_DIR/.git" ] || git clone --filter=blob:none --no-checkout https://github.com/aviskaar/zorp "$ZORP_DIR"
    git -C "$ZORP_DIR" fetch -q origin "$ZORP_SHA"
    git -C "$ZORP_DIR" sparse-checkout set zorp-train/python
    git -C "$ZORP_DIR" checkout -q "$ZORP_SHA"
fi

# The venv stays on the internal disk: an external drive may not allow symlinks.
VENV=${CYBER_VENV:-$HOME/.cyber-venv}
[ -x "$VENV/bin/python" ] || uv venv -q -p 3.12 "$VENV"
uv pip install -q -p "$VENV/bin/python" -r "$REPO/cyber/requirements.txt"

export HF_HOME=${HF_HOME:-$ROOT/hf}
mkdir -p "$ROOT/gate"
cd "$REPO"
# caffeinate keeps the Mac awake for the download and the run.
exec caffeinate -i "$VENV/bin/python" -m cyber.gate_train --zorp "$ZORP_DIR" --out "$ROOT/gate" "$@"
