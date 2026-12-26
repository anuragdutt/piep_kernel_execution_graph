"""Start one process per GPU, each on its own CPU cores."""
import datetime
import os
import subprocess
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

CORES_PER_GPU = 8  # guppy: 32 cores for 4 GPUs
TIMEOUT = datetime.timedelta(minutes=5)


def _process(rank, function, gpus, port, args):
    os.sched_setaffinity(0, set(range(rank * CORES_PER_GPU, (rank + 1) * CORES_PER_GPU)) & os.sched_getaffinity(0))
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    os.environ["NCCL_ALGO"] = "Ring"  # the paper's volume formula (Eq. 2) holds only for a ring; NCCL would choose itself
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(gpus), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    if gpus > 1:
        store = dist.TCPStore("127.0.0.1", port, gpus, is_master=False, timeout=TIMEOUT)
        dist.init_process_group("nccl", store=store, rank=rank, world_size=gpus, timeout=TIMEOUT,
                                device_id=torch.device("cuda", rank))
    try:
        function(rank, gpus, *args)
    finally:
        if gpus > 1:
            dist.destroy_process_group()


def launch(function, gpus, *args):
    """Run function(rank, gpus, *args) on GPUs 0..gpus-1 and wait. Raises if any of them fails."""
    # The GPU processes find each other through this store. The parent opens it on a free port and keeps it open, so no
    # other program can take the port in between.
    store = dist.TCPStore("127.0.0.1", 0, None, is_master=True, timeout=TIMEOUT, wait_for_workers=False)
    mp.spawn(_process, args=(function, gpus, store.port, args), nprocs=gpus, join=True)


def busy_gpus():
    """Processes on any GPU, as text. The meter covers the whole server, so all four must be free for a measurement."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,process_name,used_memory",
                          "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
    return out


def require_free_gpus():
    if busy := busy_gpus():
        sys.exit("GPUs are in use, not starting:\n" + busy)
