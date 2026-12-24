"""Summarize bench_attention CUDA event runs and the timed Nsight Systems launches."""

import argparse
import csv
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median


def write(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(fields)
        out.writerows(rows)


def summarize_events(paths, output):
    runs = []
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as f:
            run = {}
            for r in csv.DictReader(f):
                key = (r["op"], r["shape"], r["variant"])
                if key in run:
                    raise ValueError(f"Duplicate benchmark {key} in {path}")
                run[key] = r
            if not run or (runs and run.keys() != runs[0].keys()):
                raise ValueError(f"Missing or inconsistent benchmark cases in {path}")
            runs.append(run)
    rows = []
    for key in runs[0]:
        config = ("gpu", "sm", "runtime", "driver", "warmup", "repeats", "samples")
        if any(len({run[key][field] for run in runs}) != 1 for field in config):
            raise ValueError(f"Inconsistent device or timing options for {key}")
        times = [float(run[key]["median_us"]) for run in runs]
        p90 = median(float(run[key]["p90_us"]) for run in runs)
        rows.append((*key, len(runs), median(times), min(times), max(times), p90))
    write(output, "op shape variant runs median_us min_run_us max_run_us p90_us".split(), rows)


# CPU NVTX ranges enclose the launch API, not necessarily GPU execution.
# QK and PV can have the same short kernel name, hence the inner range.
QUERY = """
SELECT p.text AS label, coalesce(g.text, n.value) AS stage, n.value AS kernel,
       printf('%dx%dx%d', k.gridX,k.gridY,k.gridZ) AS grid,
       printf('%dx%dx%d', k.blockX,k.blockY,k.blockZ) AS block,
       k.registersPerThread, k.staticSharedMemory, k.dynamicSharedMemory,
       k.localMemoryPerThread, k.localMemoryTotal, k.sharedMemoryExecuted,
       k.streamId, k.correlationId, k.start AS start_ns, k.end AS end_ns,
       (k.start-r.start)/1000.0 AS launch_to_start_us, (k.end-k.start)/1000.0 AS duration_us
FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN StringIds n ON n.id=k.shortName
JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=k.correlationId
JOIN NVTX_EVENTS t ON t.globalTid=r.globalTid AND t.text='timed' AND r.start BETWEEN t.start AND t.end
JOIN NVTX_EVENTS p ON p.globalTid=r.globalTid AND t.start BETWEEN p.start AND p.end
    AND (p.text LIKE 'attention/%' OR p.text LIKE 'rope_kv/%' OR p.text LIKE 'softmax/%')
LEFT JOIN NVTX_EVENTS g ON g.globalTid=r.globalTid
    AND g.text IN ('cuBLAS/QK', 'cuBLAS/PV', 'custom_gemm/QK', 'custom_gemm/PV')
    AND r.start BETWEEN g.start AND g.end
ORDER BY k.start
"""


def summarize_trace(db, output):
    cursor = db.execute(QUERY)
    fields = ["op", "variant", "shape"] + [col[0] for col in cursor.description[1:]]
    launches = []
    timings = defaultdict(list)
    for label, *data in cursor:
        row = (*label.split("/", 2), *data)
        launches.append(row)
        timings[row[:fields.index("streamId")]].append(row[-1])
    if not launches:
        raise ValueError("No timed launches found. Enable both cuda and nvtx in nsys profile.")
    write(output / "launches.csv", fields, launches)
    write(output / "kernels.csv", fields[:fields.index("streamId")] + ["launches", "median_us"],
          [(*key, len(ts), round(median(ts), 4)) for key, ts in timings.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Nsight Systems SQLite export")
    parser.add_argument("runs", type=Path, nargs="*", help="Unprofiled bench_attention CSV files")
    args = parser.parse_args()
    directory = args.trace.parent
    with sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        summarize_trace(db, directory)
    if args.runs:
        summarize_events(args.runs, directory / "attention_summary.csv")
