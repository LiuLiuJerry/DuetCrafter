#!/usr/bin/env bash
# Use the same scratch directory and run path for all invocations of a project.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="${DUET_SCRATCH:-/tmp/duet-$(id -u)}"
mkdir -p -m 700 "$TMPDIR"
if [[ ! -O "$TMPDIR" || -L "$TMPDIR" || ${#TMPDIR} -gt 68 ]]; then
    echo 'Use a short, owned, local DUET_SCRATCH directory for Blender and checkpoints.' >&2
    exit 1
fi
export DUET_RETRY_BUSY_GPU=1
cmd="$1"
shift
case "$cmd" in
  new) set -- "$@" --graph-policy "$root/scripts/fast_policy.json" ;;
  mcp|run|start|session)
    gpu="${DUET_GPU:?Set DUET_GPU to the full UUID from nvidia-smi}"
    [[ "$gpu" =~ ^GPU-[0-9a-fA-F-]{36}$ ]] || exit 2
    export CUDA_VISIBLE_DEVICES="$gpu"
    export DUETCRAFTER_RESOURCE_DIR="${HOME}/.cache/duetcrafter/by-gpu/$gpu"
    set -- "$@" --gpu "$gpu" ;;
esac
exec "${DUET_PYTHON:-python}" "$root/run_harness.py" "$cmd" "$@"
