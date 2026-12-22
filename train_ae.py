import argparse
import os
import time
from collections import OrderedDict, defaultdict
from os.path import join as pjoin

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from cleanmdm.data import AEMotionDataset
from cleanmdm.models import AE_MODELS
from cleanmdm.utils.training import format_losses, set_seed


def default_loss_value():
    return 0.0


def update_lr_warmup(iteration, warmup_iters, optimizer, base_lr):
    lr = base_lr * iteration / max(warmup_iters, 1)
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def make_loader(args, split, mean, std, shuffle):
    dataset = AEMotionDataset(
        mean=mean,
        std=std,
        split_file=pjoin(args.data_root, f"{split}.txt"),
        motion_dir=pjoin(args.data_root, "new_joints"),
        window_size=args.window_size,
        max_motion_length=args.max_motion_length,
        body_model_dir=args.body_model_dir,
        gender=args.smpl_gender,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )


def build_autoencoder(args):
    key = "AE_Model" if args.is_ae else "VAE_Model"
    return AE_MODELS[key](input_width=3)


def save_ae_checkpoint(path, epoch, ae, optimizer, scheduler, total_it):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "ae": ae.state_dict(),
            "optimizer_ae": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "total_it": total_it,
        },
        path,
    )


def compute_loss(args, ae, motions, criterion):
    if args.is_ae:
        pred = ae(motions)
        loss = criterion(pred, motions)
        return loss, {"loss": loss}
    pred, loss_dict = ae(motions, need_loss=True)
    loss_recon = loss_dict["rec"]
    loss_kl = loss_dict["kl"] * args.kl_penalty
    return loss_recon + loss_kl, {"loss_recon": loss_recon, "loss_kl": loss_kl}


def validate(args, ae, loader, device, criterion):
    ae.eval()
    losses = []
    with torch.no_grad():
        for motions, _, _ in loader:
            motions = motions.float().to(device)
            loss, _ = compute_loss(args, ae, motions, criterion)
            losses.append(loss.detach())
    if not losses:
        return 0.0
    return torch.stack(losses).mean().item()


@torch.no_grad()
def compute_latent_stats(args, ae, mean, std, device, output_dir):
    dataset = AEMotionDataset(
        mean=mean,
        std=std,
        split_file=pjoin(args.data_root, "train.txt"),
        motion_dir=pjoin(args.data_root, "new_joints"),
        window_size=args.max_motion_length,
        max_motion_length=args.max_motion_length,
        body_model_dir=args.body_model_dir,
        gender=args.smpl_gender,
        random_crop=False,
    )
    loader = DataLoader(dataset, batch_size=args.stats_batch_size, shuffle=False, num_workers=args.num_workers)
    channel_sum = None
    channel_sq_sum = None
    count = 0
    ae.eval()
    for motions, lengths, _ in loader:
        motions = motions.float().to(device)
        lengths = lengths.long().to(device)
        latents = ae.encode(motions)
        for latent, length in zip(latents, lengths):
            latent_length = max(int(length.item()) // 4, 1)
            valid = latent[:, :latent_length]
            flat = valid.reshape(valid.shape[0], -1)
            if channel_sum is None:
                channel_sum = flat.sum(dim=1)
                channel_sq_sum = (flat**2).sum(dim=1)
            else:
                channel_sum += flat.sum(dim=1)
                channel_sq_sum += (flat**2).sum(dim=1)
            count += flat.shape[1]
    if count == 0:
        raise RuntimeError("cannot compute latent statistics from an empty dataset")
    latent_mean = (channel_sum / count).detach().cpu().numpy()
    latent_var = (channel_sq_sum / count).detach().cpu().numpy() - latent_mean**2
    latent_std = np.sqrt(np.maximum(latent_var, 1e-12))
    prefix = "AE" if args.is_ae else "VAE"
    np.save(pjoin(output_dir, f"{prefix}_2D_Causal_Post_Mean.npy"), latent_mean.astype(np.float32))
    np.save(pjoin(output_dir, f"{prefix}_2D_Causal_Post_Std.npy"), latent_std.astype(np.float32))


def main(args):
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    mean = np.load(pjoin(args.data_root, "Mean_22x3.npy"))
    std = np.load(pjoin(args.data_root, "Std_22x3.npy"))
    train_loader = make_loader(args, "train", mean, std, shuffle=True)
    val_loader = make_loader(args, "val", mean, std, shuffle=False)

    ae = build_autoencoder(args).to(device)
    model_dir = pjoin(args.output_dir, "checkpoints", args.run_name)
    os.makedirs(model_dir, exist_ok=True)
    writer = SummaryWriter(model_dir)
    with open(pjoin(model_dir, "args.txt"), "w", encoding="utf-8") as f:
        for key, value in sorted(vars(args).items()):
            f.write(f"{key}: {value}\n")

    criterion = nn.SmoothL1Loss() if args.reconstruction_loss == "smooth_l1" else nn.MSELoss()
    optimizer = optim.AdamW(ae.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=args.lr_decay)

    start_epoch = 0
    iteration = 0
    if args.resume:
        checkpoint_path = args.resume if args.resume != "latest" else pjoin(model_dir, "latest.tar")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        ae.load_state_dict(checkpoint["ae"])
        optimizer.load_state_dict(checkpoint["optimizer_ae"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        iteration = int(checkpoint["total_it"])

    total_iters = args.epochs * len(train_loader)
    logs = defaultdict(default_loss_value, OrderedDict())
    start_time = time.time()

    for epoch in range(start_epoch, args.epochs):
        ae.train()
        for inner_iter, (motions, _, _) in enumerate(train_loader):
            iteration += 1
            if iteration < args.warmup_iters:
                update_lr_warmup(iteration, args.warmup_iters, optimizer, args.lr)

            motions = motions.float().to(device)
            optimizer.zero_grad(set_to_none=True)
            micro_batches = torch.chunk(motions, max(args.accumulation_steps, 1), dim=0)
            for micro in micro_batches:
                loss, loss_dict = compute_loss(args, ae, micro, criterion)
                for key, value in loss_dict.items():
                    logs[key] += value.item() / len(micro_batches)
                (loss / len(micro_batches)).backward()
            if not args.is_ae:
                torch.nn.utils.clip_grad_norm_(ae.parameters(), max_norm=1.0)
            optimizer.step()
            if iteration >= args.warmup_iters:
                scheduler.step()
            logs["lr"] += optimizer.param_groups[0]["lr"]

            if iteration % args.log_every == 0:
                mean_losses = OrderedDict((key, value / args.log_every) for key, value in logs.items())
                for key, value in mean_losses.items():
                    writer.add_scalar(f"train/{key}", value, iteration)
                print(format_losses(start_time, iteration, total_iters, mean_losses, epoch=epoch, inner_iter=inner_iter))
                logs = defaultdict(default_loss_value, OrderedDict())

        val_loss = validate(args, ae, val_loader, device, criterion)
        writer.add_scalar("val/loss", val_loss, epoch)
        print(f"Validation epoch {epoch}: loss={val_loss:.5f}")
        save_ae_checkpoint(pjoin(model_dir, "latest.tar"), epoch, ae, optimizer, scheduler, iteration)
        if (epoch + 1) % args.save_every == 0:
            save_ae_checkpoint(pjoin(model_dir, f"epoch_{epoch + 1}.tar"), epoch, ae, optimizer, scheduler, iteration)

    if not args.skip_latent_stats:
        compute_latent_stats(args, ae, mean, std, device, model_dir)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="AE_2D_Causal")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--body-model-dir", default=None)
    parser.add_argument("--output-dir", default="./outputs")
    parser.add_argument("--smpl-gender", default="male")
    parser.add_argument("--is-ae", dest="is_ae", action="store_true", default=True)
    parser.add_argument("--use-vae", dest="is_ae", action="store_false")
    parser.add_argument("--max-motion-length", type=int, default=196)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--warmup-iters", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--milestones", nargs="+", type=int, default=[150000, 250000])
    parser.add_argument("--lr-decay", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--kl-penalty", type=float, default=1e-2)
    parser.add_argument("--reconstruction-loss", choices=["smooth_l1", "mse"], default="smooth_l1")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--stats-batch-size", type=int, default=64)
    parser.add_argument("--skip-latent-stats", action="store_true")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
