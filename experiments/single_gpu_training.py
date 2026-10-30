import csv
import time
from pathlib import Path

import torch
import torch.nn as nn


if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is required for this benchmark.")

# Reproducibility
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

device = torch.device("cuda")

# Benchmark configuration
INPUT_SIZE = 1024
HIDDEN_SIZE = 2048
NUM_CLASSES = 10
BATCH_SIZE = 512
WARMUP_STEPS = 20
BENCHMARK_STEPS = 200
LEARNING_RATE = 1e-3

# Model
model = nn.Sequential(
    nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
    nn.GELU(),
    nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
    nn.GELU(),
    nn.Linear(HIDDEN_SIZE, NUM_CLASSES),
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss()


def train_step():
    # Fresh synthetic inputs and labels on every step
    x = torch.randn(BATCH_SIZE, INPUT_SIZE, device=device)
    y = torch.randint(0, NUM_CLASSES, (BATCH_SIZE,), device=device)

    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    optimizer.step()

    return loss


model.train()

print("Running warmup...")
for _ in range(WARMUP_STEPS):
    train_step()

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

print("Running measured benchmark...")
step_times_ms = []
start_time = time.perf_counter()

for _ in range(BENCHMARK_STEPS):
    step_start = time.perf_counter()
    loss = train_step()
    torch.cuda.synchronize()
    step_times_ms.append((time.perf_counter() - step_start) * 1000)

torch.cuda.synchronize()
total_elapsed = time.perf_counter() - start_time

# Metrics
total_samples = BATCH_SIZE * BENCHMARK_STEPS
throughput = total_samples / total_elapsed
avg_step_ms = sum(step_times_ms) / len(step_times_ms)
sorted_times = sorted(step_times_ms)
median_step_ms = sorted_times[len(sorted_times) // 2]
peak_memory_gib = torch.cuda.max_memory_allocated() / (1024**3)

# Save results
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)
output_file = results_dir / "single_gpu_training_baseline.csv"

with output_file.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "device",
        "batch_size",
        "warmup_steps",
        "benchmark_steps",
        "total_elapsed_seconds",
        "average_step_ms",
        "median_step_ms",
        "throughput_samples_per_second",
        "peak_memory_gib",
        "final_loss",
    ])
    writer.writerow([
        torch.cuda.get_device_name(0),
        BATCH_SIZE,
        WARMUP_STEPS,
        BENCHMARK_STEPS,
        total_elapsed,
        avg_step_ms,
        median_step_ms,
        throughput,
        peak_memory_gib,
        loss.item(),
    ])

print("\n===== SINGLE GPU TRAINING BASELINE =====")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Warmup steps: {WARMUP_STEPS}")
print(f"Measured steps: {BENCHMARK_STEPS}")
print(f"Total elapsed: {total_elapsed:.4f} seconds")
print(f"Average step time: {avg_step_ms:.3f} ms")
print(f"Median step time: {median_step_ms:.3f} ms")
print(f"Throughput: {throughput:,.2f} samples/second")
print(f"Peak GPU memory: {peak_memory_gib:.3f} GiB")
print(f"Final loss: {loss.item():.6f}")
print(f"Results saved to: {output_file}")
