#!/usr/bin/env bash
# One GPU per run. Select it with CUDA_VISIBLE_DEVICES before invoking this file.
set -euo pipefail
cd "$(dirname "$0")/.."
usage='Usage: benchmark/run.sh a800|rtx4060|pro6000|dual [--config FILE] [--quick] [--check-only] [--warmup N] [--repeats N] [--samples N]'
for arg in "$@"; do
    if [[ $arg == --help ]]; then echo "$usage"; exit 0; fi
done
case "${1:-}" in
    a800|rtx4060|pro6000|dual) preset=$1; shift ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
build="build/$preset"
cmake --preset "$preset" "-DCUTLASS_ROOT=${CUTLASS_ROOT:-}"
cmake --build "$build" --parallel "${JOBS:-2}"
ctest --test-dir "$build" -L cpu --output-on-failure
mkdir -p benchmark/results
out=$(mktemp -d "benchmark/results/$preset-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Output directory: $out"
{
    git rev-parse HEAD 2>/dev/null || true
    git status --short 2>/dev/null || true
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-default}"
    printf 'args: %s\n' "$*"
    if command -v nvidia-smi >/dev/null; then nvidia-smi || true; fi
    grep -E '^(CMAKE_CUDA_|CUTLASS_ROOT|CUOPS_)' "$build/CMakeCache.txt" || true
    if [[ -n "${CUTLASS_ROOT:-}" ]]; then git -C "$CUTLASS_ROOT" rev-parse HEAD || true; fi
} > "$out/config.txt"
# Capture the exact input files, including overrides outside the repository.
cp setting/kernels.yaml "$out/kernels.yaml"
cp "$build/generated/cuops/kernels.hpp" "$out/kernels.hpp"
for key in DEVICE RUNTIME; do
    path=$(sed -n "s/^CUOPS_${key}_CONFIG:FILEPATH=//p" "$build/CMakeCache.txt")
    cp -- "$path" "$out/$key.yaml"
done
check_only=0
for ((i=1; i<=$#; i++)); do
    if [[ ${!i} == --check-only ]]; then check_only=1; fi
    if [[ ${!i} == --config ]]; then
        ((i < $#)) || { echo "$usage" >&2; exit 2; }
        i=$((i+1))
        cp -- "${!i}" "$out/override.yaml"
    fi
done
suites=(linear pointwise attention quant mma decoder)
if grep -q '^CUOPS_SM120A_FP4:BOOL=ON$' "$build/CMakeCache.txt"; then
    suites+=(fp4_sm120a)
fi
for suite in "${suites[@]}"; do
    echo "Running $suite"
    output="$out/$suite.part"
    if ((check_only)); then output=/dev/null; fi
    if ! "$build/benchmark/bench_$suite" "$@" > "$output" 2> "$out/$suite.log"; then
        tail -20 "$out/$suite.log" >&2
        exit 1
    fi
    if ((!check_only)); then mv "$output" "$out/$suite.csv"; fi
done
if ((check_only)); then echo "Checks passed. Logs in $out"; exit 0; fi
# Publish the combined table only after every correctness check has succeeded.
awk 'NR==1 || FNR!=1' "$out"/*.csv > "$out/all.tmp"
mv "$out/all.tmp" "$out/all.csv"
echo "Load $out/all.csv in docs/transformer.html"
