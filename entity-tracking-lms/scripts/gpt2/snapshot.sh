#!/usr/bin/env bash
set -eu
snap="${OUT:-outputs/gpt2-medium}/run_snapshot"
mkdir -p "$snap/src" "$snap/scripts"
cp -R src/gpt2 "$snap/src/"
cp -R scripts/gpt2 "$snap/scripts/"
"${PYTHON:-python3}" -m pip freeze > "$snap/pip_freeze.txt"
git rev-parse HEAD > "$snap/upstream_repo_commit.txt"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi > "$snap/nvidia_smi.txt"
fi
