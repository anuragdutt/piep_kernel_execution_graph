"""Start one process per GPU, each on its own CPU cores."""
import atexit
import datetime
import os
import subprocess
import sys
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

CORES_PER_GPU = 8  # guppy: 32 cores for 4 GPUs
TIMEOUT = datetime.timedelta(minutes=5)
# Without it, PyTorch can end up with its free GPU memory in pieces that are too small to use, and settings that nearly
# fill a GPU fail. It changes how memory is reserved, not what the GPU computes.
MEMORY_SETTING = "expandable_segments:True"


def memory_setting():
    """For PyTorch's GPU memory. PYTORCH_CUDA_ALLOC_CONF in the environment goes first; run.json records what was used."""
    return os.environ.get("PYTORCH_CUDA_ALLOC_CONF", MEMORY_SETTING)


def _process(rank, function, gpus, port, args):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = memory_setting()  # PyTorch reads it when it first uses the GPU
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
    except BaseException:
        # Say so now: if another GPU then gives up waiting, launch() reports only that one. And end this process without
        # PyTorch's clean-up, which waits for the other GPUs while they wait for this one: both would hang.
        print(f"GPU {rank} failed:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        atexit.register(os._exit, 1)  # runs after launch() has been given the error, and before the clean-up
        raise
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
