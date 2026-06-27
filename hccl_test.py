#!/usr/bin/env python3
"""HCCL allreduce test script — runs inside docker on each NPU node."""
import os, sys, time, torch
import torch.distributed as dist
import torch_npu

rank = int(os.environ.get("RANK", 0))
world_size = int(os.environ.get("WORLD_SIZE", 1))
local_rank = int(os.environ.get("LOCAL_RANK", 0))

def log(msg):
    print(f"[rank {rank}/{world_size}] {time.strftime('%H:%M:%S')} {msg}", flush=True)

log(f"PID={os.getpid()} local_rank={local_rank}")
torch.npu.set_device(local_rank)
log(f"device set: NPU{local_rank}")

dist.init_process_group(backend='hccl')
log("init_process_group DONE")

t = torch.tensor([float(rank)], device='npu', dtype=torch.float32)
log(f"tensor value={t.item()}")

# allreduce sum: expected = 0+1+...+(world_size-1)
dist.all_reduce(t)
expected = sum(range(world_size))
log(f"all_reduce DONE: result={t.item()} expected={expected}")

dist.barrier()
if rank == 0:
    ok = abs(t.item() - expected) < 0.01
    status = "SUCCESS" if ok else "FAIL"
    log(f"===== {status} ===== allreduce={t.item()} expected={expected}")
dist.destroy_process_group()
log("destroy_process_group DONE")
