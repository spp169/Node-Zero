import csv
import os
import socket
import time
from pathlib import Path

import torch

rank = int(os.environ["SLURM_PROCID"])
local_rank = int(os.environ["SLURM_LOCALID"])
folder = Path(os.environ["NZ_MONITOR_DIR"])

torch.cuda.set_device(0)

props = torch.cuda.get_device_properties(0)
uuid = str(props.uuid)

print(
    f"SMOKE START rank={rank} node={socket.gethostname()} "
    f"local_rank={local_rank} cuda_uuid={uuid}",
    flush=True,
)

# Initialize CUDA before starting the measurement.
a = torch.randn(4096, 4096, device="cuda")
torch.cuda.synchronize()

phase_path = folder / f"phase_rank{rank}.csv"

# Record the beginning and end of actual GPU computation.
with phase_path.open("x", newline="") as f:
    writer = csv.writer(f)

    start = time.time()
    writer.writerow([start, rank, 0, "start"])
    f.flush()

    begin = time.monotonic()

    while time.monotonic() - begin < 20:
        torch.mm(a, a)

    torch.cuda.synchronize()

    end = time.time()
    writer.writerow([end, rank, 0, "end"])
    f.flush()

print(
    f"SMOKE DONE rank={rank} duration={end-start:.2f}s",
    flush=True,
)
