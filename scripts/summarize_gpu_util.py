import csv
import glob
import os
import statistics
import sys
from collections import defaultdict

if len(sys.argv) != 2:
    sys.exit("Usage: python scripts/summarize_gpu_util.py DIRECTORY")

folder = sys.argv[1]
files = sorted(glob.glob(os.path.join(folder, "*_gpu*_rank*.csv")))

if not files:
    sys.exit("ERROR: No GPU monitoring files found.")

gpu_data = defaultdict(list)
gpu_memory = defaultdict(list)
gpu_files = defaultdict(set)

for filename in files:
    with open(filename, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 5:
                continue
            try:
                uuid = row[2].strip()
                util = float(row[3].strip().replace("%", ""))
                memory = float(row[4].strip())

                if not uuid.startswith("GPU-"):
                    continue
                if not (0 <= util <= 100 and memory >= 0):
                    continue

                gpu_data[uuid].append(util)
                gpu_memory[uuid].append(memory)
                gpu_files[uuid].add(filename)
            except ValueError:
                continue

print("=== NODE ZERO GPU UTILIZATION REPORT ===")

gpu_means = []

for i, uuid in enumerate(sorted(gpu_data), 1):
    readings = gpu_data[uuid]
    mean = statistics.mean(readings)
    gpu_means.append(mean)

    print(
        f"GPU {i:02d} | "
        f"UUID={uuid} | "
        f"Samples={len(readings)} | "
        f"Average={mean:.2f}% | "
        f"Peak memory={max(gpu_memory[uuid]):.0f} MiB"
    )

print()
print(f"Unique GPUs: {len(gpu_data)}")
print(f"Monitoring files: {len(files)}")
print(f"Total valid samples: {sum(map(len, gpu_data.values()))}")

if gpu_means:
    print(f"Mean GPU utilization: {statistics.mean(gpu_means):.2f}%")
    print(f"Minimum GPU mean: {min(gpu_means):.2f}%")
    print(f"Maximum GPU mean: {max(gpu_means):.2f}%")

problems = []

if len(gpu_data) != 16:
    problems.append(f"Expected 16 unique GPUs, found {len(gpu_data)}")

if len(files) != 16:
    problems.append(f"Expected 16 monitoring files, found {len(files)}")

for uuid, paths in gpu_files.items():
    if len(paths) != 1:
        problems.append(f"GPU {uuid} appears in {len(paths)} files")

if gpu_data:
    counts = [len(v) for v in gpu_data.values()]
    if min(counts) < 5:
        problems.append("At least one GPU has fewer than 5 samples")
    if max(counts) - min(counts) > 2:
        problems.append("GPU sample counts differ by more than 2")

if problems:
    print("\nVALIDATION FAILED:")
    for problem in problems:
        print(" -", problem)
    sys.exit(1)

print("\nVALIDATION PASSED: 16 unique GPUs monitored.")

# Determine the common training window across all distributed ranks.
from datetime import datetime, timezone
from collections import defaultdict

phase_files = sorted(glob.glob(
    os.path.join(folder, "phase_rank*.csv")
))

if not phase_files:
    print("TRAINING-ONLY UTILIZATION: Not available (no phase files)")
    sys.exit(0)

if len(phase_files) != 16:
    sys.exit(
        f"ERROR: Expected 16 phase files, found {len(phase_files)}"
    )

phases = defaultdict(dict)
rank_ids = set()

for filename in phase_files:
    with open(filename, newline="") as f:
        for row in csv.reader(f):
            if len(row) != 4:
                continue
            timestamp, rank, epoch, event = row
            key = (int(rank), int(epoch))
            if event not in ("start", "end"):
                continue
            if event in phases[key]:
                sys.exit(f"ERROR: Duplicate phase marker: {key} {event}")
            phases[key][event] = float(timestamp)
            rank_ids.add(int(rank))

if rank_ids != set(range(16)):
    sys.exit("ERROR: Missing or unexpected training ranks")

epochs = sorted({epoch for rank, epoch in phases})

windows = []
for epoch in epochs:
    starts = []
    ends = []
    for rank in range(16):
        markers = phases.get((rank, epoch), {})
        if "start" not in markers or "end" not in markers:
            sys.exit(f"ERROR: Missing markers: rank {rank}, epoch {epoch}")
        starts.append(markers["start"])
        ends.append(markers["end"])

    start = max(starts)
    end = min(ends)

    if end <= start:
        sys.exit(f"ERROR: No shared training interval, epoch {epoch}")

    windows.append((start, end))

training_samples = defaultdict(list)

for filename in files:
    with open(filename, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 5:
                continue
            try:
                timestamp = datetime.strptime(
                    row[0].strip(),
                    "%Y/%m/%d %H:%M:%S.%f"
                ).replace(tzinfo=timezone.utc).timestamp()

                uuid = row[2].strip()
                utilization = float(row[3].strip())

                if uuid not in gpu_data:
                    continue

                if any(start <= timestamp <= end
                       for start, end in windows):
                    training_samples[uuid].append(utilization)
            except (ValueError, OverflowError):
                continue

if set(training_samples) != set(gpu_data):
    sys.exit("ERROR: Training samples missing for one or more GPUs")

if min(map(len, training_samples.values())) < 5:
    sys.exit("ERROR: Insufficient training-phase samples")

training_means = [
    statistics.mean(training_samples[uuid])
    for uuid in sorted(training_samples)
]

print()
print("=== TRAINING-ONLY GPU UTILIZATION ===")
print(f"Training epochs: {len(windows)}")
print(f"GPUs monitored: {len(training_samples)}")
print(f"Valid training samples: {sum(map(len, training_samples.values()))}")
print(f"Average training GPU utilization: {statistics.mean(training_means):.2f}%")
print(f"Minimum GPU average: {min(training_means):.2f}%")
print(f"Maximum GPU average: {max(training_means):.2f}%")
print(f"Common training duration: {sum(e-s for s,e in windows):.2f} seconds")
print("TRAINING-PHASE VALIDATION PASSED")

