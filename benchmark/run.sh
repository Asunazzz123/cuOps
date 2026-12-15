#!/usr/bin/env bash
# One GPU per run. Select it with CUDA_VISIBLE_DEVICES before invoking this file.
set -euo pipefail
cd "$(dirname "$0")/.."
usage='Usage: benchmark/run.sh a800|pro6000|dual [--quick] [--warmup N] [--repeats N] [--samples N]'
for arg in "$@"; do
    if [[ $arg == --help ]]; then echo "$usage"; exit 0; fi
done
case "${1:-}" in
    a800|pro6000|dual) preset=$1; shift ;;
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
suites=(linear pointwise attention quant mma decoder)
if grep -q '^CUOPS_SM120A_FP4:BOOL=ON$' "$build/CMakeCache.txt"; then
    suites+=(fp4_sm120a)
fi
for suite in "${suites[@]}"; do
    echo "Running $suite"
    if ! "$build/benchmark/bench_$suite" "$@" > "$out/$suite.part" 2> "$out/$suite.log"; then
        tail -20 "$out/$suite.log" >&2
        exit 1
    fi
    mv "$out/$suite.part" "$out/$suite.csv"
done
# Publish the combined table only after every correctness check has succeeded.
awk 'NR==1 || FNR!=1' "$out"/*.csv > "$out/all.tmp"
mv "$out/all.tmp" "$out/all.csv"
echo "Load $out/all.csv in docs/transformer.html"
