#!/usr/bin/env python3
"""Wave 3 benchmark orchestrator for SwiftSci 4.0.0 baseline.

Executes each Wave 3 trial in a fresh isolated `SwiftSciBenchmarkWorker --wave3-trial`
process so peak physical footprint (`ledger_phys_footprint_peak`), `ru_maxrss`, and
`MLX.Memory.peakMemory` belong strictly to that trial.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys

ALL_TRIALS = [
    "worker-scaling",
    "cpu-gpu-crossover",
    "kv-cache-stress",
    "memory-scaling",
    "yolox-training",
    "concurrent-inference",
    "dataframe-scaling",
    "serialization",
    "visualization",
]


def sysctl_value(key):
    proc = subprocess.run(
        ["sysctl", "-n", key], capture_output=True, text=True, check=False
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def git_commit(root):
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, check=False
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def collect_host_info(root):
    mem_bytes = sysctl_value("hw.memsize")
    try:
        mem_gb = round(int(mem_bytes) / (1024 ** 3), 1)
    except ValueError:
        mem_gb = None
    return {
        "cpu_brand": sysctl_value("machdep.cpu.brand_string"),
        "logical_cpus": sysctl_value("hw.logicalcpu"),
        "physical_cpus": sysctl_value("hw.physicalcpu"),
        "memory_gb": mem_gb,
        "macos_version": platform.mac_ver()[0],
        "machine": platform.machine(),
        "commit": git_commit(root),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path, help="Path to Release SwiftSciBenchmarkWorker")
    parser.add_argument("--output", required=True, type=Path, help="Output directory for Wave 3 results")
    parser.add_argument(
        "--trials",
        default=",".join(ALL_TRIALS),
        help="Comma-separated list of trials to run (default: all 9)",
    )
    parser.add_argument("--quick", action="store_true", help="Run reduced-size smoke variant")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    worker = args.worker.resolve()
    if not worker.is_file():
        print(f"ERROR: worker not found at {worker}", file=sys.stderr)
        return 2

    trials = [t.strip() for t in args.trials.split(",") if t.strip()]
    unknown = [t for t in trials if t not in ALL_TRIALS]
    if unknown:
        print(f"ERROR: unknown trial(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "schema_version": 1,
        "suite": "swiftsci-4.0-wave3",
        "quick": args.quick,
        "worker": str(worker),
        "host": collect_host_info(root),
        "trials": {},
        "all_passed": True,
    }

    for trial in trials:
        req_path = out_dir / f"{trial}.request.json"
        resp_path = out_dir / f"{trial}.response.json"
        req_path.write_text(json.dumps({"trial": trial, "quick": args.quick}, indent=2))
        print(f"[wave3] running {trial}...", flush=True)
        proc = subprocess.run(
            [str(worker), "--wave3-trial", str(req_path), str(resp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if resp_path.is_file():
            data = json.loads(resp_path.read_text())
        else:
            data = {
                "schema_version": 1,
                "trial": trial,
                "status": "failed",
                "error": f"worker exited {proc.returncode} without writing response: {proc.stderr.strip()}",
            }
        summary["trials"][trial] = data
        if proc.returncode != 0 or data.get("status") != "passed":
            summary["all_passed"] = False
            print(f"[wave3] FAIL {trial}: {data.get('error') or proc.stderr.strip()}", file=sys.stderr)
        else:
            print(
                f"[wave3] PASS {trial} ({data.get('elapsed_seconds')}s, "
                f"peak_footprint={data['memory_after']['phys_footprint_peak_mb']} MB, "
                f"mlx_peak={data['memory_after']['mlx_peak_mb']} MB)",
                flush=True,
            )

    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(summary, indent=2))
    print(f"[wave3] wrote {results_path} (all_passed={summary['all_passed']})", flush=True)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
