"""Start one process per GPU, each on its own CPU cores."""
import datetime
import os
import socket
import subprocess
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

CORES_PER_GPU = 8  # guppy: 32 cores for 4 GPUs


def _process(rank, function, gpus, port, args):
    os.sched_setaffinity(0, set(range(rank * CORES_PER_GPU, (rank + 1) * CORES_PER_GPU)) & os.sched_getaffinity(0))
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(gpus), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    if gpus > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=datetime.timedelta(minutes=5))
    try:
        function(rank, gpus, *args)
    finally:
        if gpus > 1:
            dist.destroy_process_group()


def launch(function, gpus, *args):
    """Run function(rank, gpus, *args) on GPUs 0..gpus-1 and wait. Raises if any of them fails."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_process, args=(function, gpus, port, args), nprocs=gpus, join=True)


def busy_gpus():
    """Processes on any GPU, as text. The meter covers the whole server, so all four must be free for a measurement."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,process_name,used_memory",
                          "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
    return out


def require_free_gpus():
    if busy := busy_gpus():
        sys.exit("GPUs are in use, not starting:\n" + busy)
