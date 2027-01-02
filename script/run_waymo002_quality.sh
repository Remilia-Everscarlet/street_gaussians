#!/usr/bin/env bash
# Waymo 002 quality training for the public fork (vanilla StreetGaussians).
# Hyper-parameters vs default S1:
#   model.gaussian.sh_degree: 1 -> 2
#   optim.densify_until_iter: 25000 -> 30000
#
# Usage:
#   DATA=/path/to/waymo/training/002 INIT=/path/to/init_model bash script/run_waymo002_quality.sh full
#   DATA=/path/to/waymo/training/002 INIT=/path/to/init_model bash script/run_waymo002_quality.sh smoke
#   bash script/run_waymo002_quality.sh eval <RUN_DIR>
#   Expandable segments default to on for CUDA and ROCm training.
#   Pass --no-expandable-segments to disable them for full or smoke.
#
# Environment:
#   DATA       Waymo 002 data directory (default: <repo>/data/waymo/training/002)
#   INIT       Optional init model dir containing input_ply/ and colmap/.
#              If empty, fall back to fork default point-cloud generation.
#   OUT_ROOT   Output root (default: <repo>/output/fork_quality)
#   PYTHON     Python executable (default: python)
#   ROCM_HOME  Optional; auto-detected for /opt/rocm/core-10.1 or /opt/rocm if unset.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
DATA="${DATA:-$REPO/data/waymo/training/002}"
INIT="${INIT:-}"
OUT_ROOT="${OUT_ROOT:-$REPO/output/fork_quality}"
PYTHON="${PYTHON:-python}"

if [ ! -d "$DATA" ]; then
  echo "ERROR: DATA directory not found: $DATA" >&2
  echo "Set DATA=/path/to/waymo/training/002" >&2
  exit 1
fi

if [ -z "${ROCM_HOME:-}" ]; then
  if [ -d /opt/rocm/core-10.1 ]; then ROCM_HOME=/opt/rocm/core-10.1
  elif [ -d /opt/rocm ]; then ROCM_HOME=/opt/rocm; fi
fi
if [ -n "${ROCM_HOME:-}" ]; then
  export ROCM_HOME ROCM_PATH="$ROCM_HOME" HIP_PATH="$ROCM_HOME"
  export PATH="$ROCM_HOME/bin:$ROCM_HOME/lib/llvm/bin:$PATH"
  export LD_LIBRARY_PATH="$ROCM_HOME/lib:$ROCM_HOME/lib/llvm/lib:${LD_LIBRARY_PATH:-}"
fi
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"
export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx1100}"
export PYTHONUNBUFFERED=1
unset CUDA_HOME CUDA_VISIBLE_DEVICES || true

cd "$REPO"

common_opts() {
  local run_dir="$1"
  local args=(
    exp_name "$(basename "$run_dir")"
    model_path "$run_dir/model"
    record_dir "$run_dir/record"
    source_path "$DATA"
    resume False
    to_cuda False
  )
  if [ -n "$INIT" ]; then
    if [ ! -d "$INIT/input_ply" ] || [ ! -d "$INIT/colmap" ]; then
      echo "ERROR: INIT must contain input_ply/ and colmap/: $INIT" >&2
      exit 1
    fi
    args+=(data.load_pcd_from "$INIT" data.regenerate_pcd False)
  else
    echo "WARN: INIT is not set; fork will build the initialization point cloud from DATA." >&2
  fi
  printf '%s\0' "${args[@]}"
}

run_train() {
  local config="$1" variant="$2"
  local stamp run_dir
  # PyTorch uses the last value, so a flag overrides only this option.
  local allocator
  for allocator in PYTORCH_CUDA_ALLOC_CONF PYTORCH_HIP_ALLOC_CONF PYTORCH_ALLOC_CONF; do
    [[ -v $allocator ]] && break
  done
  local conf=${!allocator-}
  case "${*:3}" in
    "") [[ $conf == *expandable_segments:* ]] || export "$allocator=${conf:+$conf,}expandable_segments:True" ;;
    --no-expandable-segments) export "$allocator=${conf:+$conf,}expandable_segments:False" ;;
    *) echo "Expected [--no-expandable-segments]" >&2; exit 2 ;;
  esac

  stamp="$(date +%Y%m%d-%H%M%S)"
  run_dir="$OUT_ROOT/${stamp}_${variant}"
  mkdir -p "$run_dir/model" "$run_dir/record"
  echo "Run directory: $run_dir"
  mapfile -d '' -t opts < <(common_opts "$run_dir")
  "$PYTHON" train.py --config "$config" "${opts[@]}" | tee "$run_dir/train.log"
  echo "RUN_DIR=$run_dir"
}

if [[ ${1:-} == --no-expandable-segments ]]; then
  set -- "${2:-full}" "$1" "${@:3}"
fi
case "${1:-full}" in
  smoke)
    run_train "configs/example/s0_waymo002_smoke_1000.yaml" "fork_s0_smoke_1000" "${@:2}"
    ;;
  full)
    run_train "configs/example/quality_s1_waymo002_sh2_dense30k_50000.yaml" "fork_s1_quality_sh2_dense30k_full50k" "${@:2}"
    ;;
  eval)
    [[ $# == 2 && $2 != --* ]] || { echo "Usage: bash $0 eval <RUN_DIR>" >&2; exit 2; }
    RUN="${2:?usage: bash script/run_waymo002_quality.sh eval <RUN_DIR>}"
    CFG="$RUN/model/configs/config_000000.yaml"
    mapfile -d '' -t opts < <(common_opts "$RUN")
    "$PYTHON" render.py --config "$CFG" mode evaluate "${opts[@]}" \
      eval.skip_train True eval.skip_test False | tee "$RUN/render.log"
    "$PYTHON" metrics.py --config "$CFG" mode evaluate "${opts[@]}" \
      eval.eval_train False eval.eval_test True | tee "$RUN/metrics.log"
    cat "$RUN/model/results_test.json"
    ;;
  *)
    echo "Usage: bash $0 [smoke|full] [--no-expandable-segments] or eval <RUN_DIR>" >&2
    exit 2
    ;;
esac
