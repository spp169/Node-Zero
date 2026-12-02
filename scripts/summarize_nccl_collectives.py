"""Summarize independent NCCL collective benchmark outputs.

Usage:
    python scripts/summarize_nccl_collectives.py --inputs /path/to/nccl_*gpu_*.json --out results/nccl_summary.csv

Each JSON file represents a separate Slurm job. No GPU or third-party modules needed.
"""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    seen = set()
    for path in args.inputs:
        data = json.loads(path.read_text())
        if "all_reduce" not in data.get("method", ""):
            raise ValueError(f"Not an all-reduce benchmark: {path}")
        job_id = str(data.get("slurm_job_id") or path.stem)
        gpus = int(data["gpu_count"])
        for sample in data["results"]:
            size = int(sample["message_mib"])
            key = (job_id, size)
            if key in seen:
                raise ValueError(f"Repeated job/size in inputs: {key}")
            seen.add(key)
            trials = sample["per_trial_ms_per_collective"]
            if len(trials) != int(data["trials"]):
                raise ValueError(f"Trial count mismatch: {path}")
            rows.append({
                "slurm_job_id": job_id,
                "gpus": gpus,
                "message_mib": size,
                "trials": data["trials"],
                "iterations_per_trial": data["iterations_per_trial"],
                "mean_ms_per_collective": f'{float(sample["mean_ms_per_collective"]):.6f}',
                "sample_sd_ms": (f'{float(sample["sample_sd_ms"]):.6f}'
                                 if sample.get("sample_sd_ms") is not None else ""),
                "payload_gib_per_s": f'{float(sample["payload_gib_per_s"]):.6f}',
                "source_json": str(path),
            })

    if not rows:
        raise ValueError("No measurements found")
    rows.sort(key=lambda r: (r["gpus"], r["message_mib"], r["slurm_job_id"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} benchmark rows to {args.out}")
    for row in rows:
        print(f'{row["gpus"]:>2} GPU | {row["message_mib"]:>3} MiB | '
              f'{row["mean_ms_per_collective"]:>12} ms | job {row["slurm_job_id"]}')
    print("NOTE: Payload GiB/s is payload divided by all-reduce time, not NCCL bus bandwidth.")


if __name__ == "__main__":
    main()
