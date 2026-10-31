
import os
import sys
import time
import platform

print("=" * 60)
print("NODE ZERO: GPU ENVIRONMENT DIAGNOSTICS")
print("=" * 60)

print(f"Python version: {sys.version}")
print(f"Platform: {platform.platform()}")

try:
    import torch

    print(f"\nPyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"PyTorch CUDA version: {torch.version.cuda}")

    if not torch.cuda.is_available():
        print("No CUDA GPU visible. Run this script inside a GPU allocation.")
        sys.exit(0)

    gpu_count = torch.cuda.device_count()
    print(f"Visible GPU count: {gpu_count}")

    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)
        print(f"\nGPU {i}: {props.name}")
        print(f"Total memory: {props.total_memory / 1024**3:.2f} GiB")

    print(f"\nNCCL available: {torch.distributed.is_nccl_available()}")

    # Benchmark on the first visible GPU
    device = torch.device("cuda:0")
    size = 4096

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()

    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    # Warmup
    for _ in range(5):
        c = torch.matmul(a, b)

    torch.cuda.synchronize()
    start = time.perf_counter()

    iterations = 20
    for _ in range(iterations):
        c = torch.matmul(a, b)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    peak_memory = torch.cuda.max_memory_allocated(device) / 1024**3

    print("\nGPU MATRIX MULTIPLICATION BENCHMARK")
    print(f"Matrix size: {size} x {size}")
    print(f"Iterations: {iterations}")
    print(f"Total time: {elapsed:.4f} seconds")
    print(f"Average iteration: {elapsed / iterations * 1000:.2f} ms")
    print(f"Peak allocated GPU memory: {peak_memory:.2f} GiB")

    print("\nDiagnostics completed successfully.")

except ImportError:
    print("PyTorch is not installed in this Python environment.")
except Exception as error:
    print(f"Diagnostic failed: {error}")
    raise
