import time
import torch
import torch.nn as nn

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

device = torch.device("cuda")
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

# Benchmark configuration
INPUT_SIZE = 1024
HIDDEN_SIZE = 2048
NUM_CLASSES = 10
BATCH_SIZE = 512
WARMUP_STEPS = 10
BENCHMARK_STEPS = 50

# Synthetic classification data
x = torch.randn(BATCH_SIZE, INPUT_SIZE, device=device)
y = torch.randint(0, NUM_CLASSES, (BATCH_SIZE,), device=device)

# Simple multilayer perceptron
model = nn.Sequential(
    nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
    nn.GELU(),
    nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
    nn.GELU(),
    nn.Linear(HIDDEN_SIZE, NUM_CLASSES),
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

def train_step():
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    optimizer.step()
    return loss

# Warmup
model.train()
for _ in range(WARMUP_STEPS):
    train_step()

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

# Timed benchmark
start = time.perf_counter()

for _ in range(BENCHMARK_STEPS):
    loss = train_step()

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

total_samples = BATCH_SIZE * BENCHMARK_STEPS
throughput = total_samples / elapsed
avg_step_ms = elapsed * 1000 / BENCHMARK_STEPS
peak_memory_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

print("=" * 55)
print("NODE ZERO: SINGLE-GPU TRAINING BENCHMARK")
print("=" * 55)
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"PyTorch: {torch.__version__}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Input size: {INPUT_SIZE}")
print(f"Hidden size: {HIDDEN_SIZE}")
print(f"Warmup steps: {WARMUP_STEPS}")
print(f"Benchmark steps: {BENCHMARK_STEPS}")
print(f"Final loss: {loss.item():.6f}")
print(f"Total benchmark time: {elapsed:.4f} seconds")
print(f"Average step time: {avg_step_ms:.2f} ms")
print(f"Training throughput: {throughput:.2f} samples/sec")
print(f"Peak allocated GPU memory: {peak_memory_gib:.3f} GiB")
print("=" * 55)
