"""Summarize across-job variability in independent NCCL all-reduce experiments.

Each JSON file represents a separate completed Slurm run; per-trial values
within one run are not counted as independent job-level observations.

Example:
  python scripts/summarize_nccl_repeatability.py \
    --inputs /pscratch/.../nccl_repeat_4gpu_*.json \
    --out results/tirth_nccl/nccl_repeatability.csv
"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def summarize(paths):
    if not paths:
        raise ValueError("No input JSON files were provided")
    samples = {}
    job_ids = set()
    reference = None
    for path in paths:
        data = json.loads(Path(path).read_text())
        if "all_reduce" not in data.get("method", ""):
            raise ValueError(f"Not an all-reduce result: {path}")
        job_id = str(data.get("slurm_job_id") or "").strip()
        if not job_id:
            raise ValueError(f"Missing Slurm job identifier: {path}")
        if job_id in job_ids:
            raise ValueError(f"Repeated Slurm job: {job_id}")
        job_ids.add(job_id)
        gpus = int(data["gpu_count"])
        cfg = (gpus, int(data["warmup"]), int(data["iterations_per_trial"]),
               int(data["trials"]), str(data.get("pytorch", "")),
               str(data.get("cuda", "")))
        if reference is None:
            reference = cfg
        elif cfg != reference:
            raise ValueError("Different GPU counts, timing settings, or software versions")
        seen_sizes = set()
        for sample in data["results"]:
            size = int(sample["message_mib"])
            if size in seen_sizes:
                raise ValueError(f"Duplicate message size in {path}: {size}")
            seen_sizes.add(size)
            trials = [float(v) for v in sample["per_trial_ms_per_collective"]]
            if len(trials) != cfg[3] or not all(math.isfinite(v) and v > 0 for v in trials):
                raise ValueError(f"Invalid trial data: {path}, {size} MiB")
            mean = statistics.mean(trials)
            saved_mean = float(sample["mean_ms_per_collective"])
            if not math.isclose(mean, saved_mean, rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(f"Inconsistent stored mean: {path}, {size} MiB")
            samples.setdefault(size, []).append((job_id, mean))
    counts = {size: len(values) for size, values in samples.items()}
    if any(n != len(paths) for n in counts.values()):
        raise ValueError("Message sizes do not match across the submitted jobs")
    rows = []
    for size, values in sorted(samples.items()):
        means = [mean for _, mean in values]
        rows.append({
            "gpus": reference[0],
            "message_mib": size,
            "independent_jobs": len(means),
            "job_ids": "|".join(sorted(job_id for job_id, _ in values)),
            "mean_of_job_means_ms": f"{statistics.mean(means):.6f}",
            "between_job_sample_sd_ms": (
                f"{statistics.stdev(means):.6f}" if len(means) > 1 else ""
            ),
            "min_job_mean_ms": f"{min(means):.6f}",
            "max_job_mean_ms": f"{max(means):.6f}",
            "trials_per_job": reference[3],
            "iterations_per_trial": reference[2],
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(args.inputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} message-size rows across {rows[0]['independent_jobs']} independent jobs")
    print("Between-job SD treats each Slurm job mean as one independent observation.")


if __name__ == "__main__":
    main()
