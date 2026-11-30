from pathlib import Path
from statistics import mean, stdev
import csv
import json

rows = []

for seed in [7, 123, 2026]:
    for gpus in [4, 8, 16]:
        paths = list(Path("runs").glob(
            f"v7_fixedbatch_repeat_{gpus}gpu_seed{seed}_*/metrics.jsonl"
        ))

        if not paths:
            print(f"Missing: seed={seed}, GPUs={gpus}")
            continue

        path = max(paths, key=lambda p: p.stat().st_mtime)
        history = [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]

        if len(history) != 12:
            print(f"Incomplete: {path} ({len(history)} epochs)")
            continue

        measured = history[2:]

        examples = sum(
            r["train_date_examples"] for r in measured
        )
        seconds = sum(
            r["train_epoch_seconds"] for r in measured
        )

        rows.append({
            "seed": seed,
            "gpus": gpus,
            "global_batch": 16,
            "measured_epochs": len(measured),
            "dates_per_second": examples / seconds,
            "peak_memory_gib": max(
                r["peak_gpu_memory_gb"] for r in measured
            ),
            "source": str(path),
        })

out = Path("results/v7_scaling")
out.mkdir(parents=True, exist_ok=True)

assert rows, "No complete repeated runs"

with (out / "fixed_batch_repeated_runs.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = []

for gpus in [4, 8, 16]:
    group = [
        r["dates_per_second"]
        for r in rows if r["gpus"] == gpus
    ]
    if not group:
        continue

    summary.append({
        "gpus": gpus,
        "completed_runs": len(group),
        "mean_dates_per_second": mean(group),
        "sd_dates_per_second": (
            stdev(group) if len(group) > 1 else 0
        ),
    })

with (out / "fixed_batch_repeated_summary.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

print("\nREPEATED FIXED-GLOBAL-BATCH RESULTS")
for r in summary:
    print(r)

print(f"\nCompleted runs: {len(rows)}/9")
