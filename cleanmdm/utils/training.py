import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist


def set_seed(seed, rank=0):
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)


def init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
    return world_size, rank, local_rank


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def reduce_sum(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def update_ema(model, ema_model, decay):
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)


def set_requires_grad(module, requires_grad):
    modules = module if isinstance(module, (list, tuple)) else [module]
    for item in modules:
        if item is None:
            continue
        for param in item.parameters():
            param.requires_grad = requires_grad


def save_checkpoint(path, epoch, model, optimizer, scheduler, total_it, ema_model=None):
    state = {
        "cleanmdm": model.state_dict(),
        "optimizer_cleanmdm": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "total_it": total_it,
    }
    if ema_model is not None:
        state["ema_cleanmdm"] = ema_model.state_dict()
    torch.save(state, path)


def load_model_state(path, model, key="cleanmdm", strict=True):
    checkpoint = torch.load(path, map_location="cpu")
    if key not in checkpoint:
        raise KeyError(f"checkpoint does not contain key '{key}'")
    model.load_state_dict(checkpoint[key], strict=strict)
    return checkpoint


def format_losses(start_time, iteration, total_iterations, losses, epoch=None, inner_iter=None):
    def as_minutes(seconds):
        minutes = math.floor(seconds / 60)
        seconds -= minutes * 60
        return f"{minutes}m {int(seconds)}s"

    elapsed = time.time() - start_time
    percent = max(iteration / max(total_iterations, 1), 1e-8)
    remaining = elapsed / percent - elapsed
    prefix = ""
    if epoch is not None and inner_iter is not None:
        prefix = f"ep/it:{epoch:03d}-{inner_iter:04d} niter:{iteration:06d} "
    msg = f"{prefix}{as_minutes(elapsed)} (- {as_minutes(remaining)}) {percent * 100:5.1f}%"
    for name, value in losses.items():
        msg += f" {name}: {value:.4f}"
    return msg
