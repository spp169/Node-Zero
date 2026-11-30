import os
import socket
import subprocess
import torch

rank = int(os.environ["SLURM_PROCID"])
local = int(os.environ["SLURM_LOCALID"])
visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")

result = subprocess.run(
    [
        "nvidia-smi",
        "-i", str(local),
        "--query-gpu=index,uuid,pci.bus_id,name",
        "--format=csv,noheader",
    ],
    capture_output=True,
    text=True,
    check=True,
)

count = torch.cuda.device_count()

if count != 1:
    raise RuntimeError(
        f"Rank {rank}: expected 1 visible CUDA GPU, got {count}"
    )

torch.cuda.set_device(0)
torch.cuda.init()
props = torch.cuda.get_device_properties(0)

print(
    f"NODE={socket.gethostname()} "
    f"RANK={rank} "
    f"LOCAL_RANK={local} "
    f"CUDA_VISIBLE_DEVICES={visible} "
    f"CUDA_COUNT={count} "
    f"TORCH_GPU={props.name} "
    f"NVIDIA_SMI={result.stdout.strip()}",
    flush=True,
)
