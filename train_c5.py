import argparse
import copy
import os
import time
from collections import OrderedDict, defaultdict
from os.path import join as pjoin

import clip
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from cleanmdm.data import MultimodalMotionDataset, collate_fn
from cleanmdm.models import AE_MODELS, CLEANMDM_MODELS, MotionDiscriminator
from cleanmdm.models.discriminator import mask_and_flatten_for_discriminator
from cleanmdm.utils.conditions import build_c5_conditions, latent_stats_for_btjc
from cleanmdm.utils.masks import lengths_to_mask
from cleanmdm.utils.training import (
    cleanup_distributed,
    format_losses,
    init_distributed,
    is_main_process,
    reduce_sum,
    save_checkpoint,
    set_requires_grad,
    set_seed,
    update_ema,
)


def unwrap(module):
    return module.module if hasattr(module, "module") else module


def default_loss_value():
    return 0.0


def load_autoencoder(args, device):
    ae = AE_MODELS["AE_Model" if args.is_ae else "VAE_Model"](input_width=3)
    checkpoint = torch.load(args.ae_checkpoint, map_location="cpu")
    ae.load_state_dict(checkpoint["ae"])
    ae.to(device).eval()
    for param in ae.parameters():
        param.requires_grad_(False)
    return ae


def make_loader(args, split, mean, std, world_size, rank):
    dataset = MultimodalMotionDataset(
        mean=mean,
        std=std,
        split_file=pjoin(args.data_root, f"{split}.txt"),
        motion_dir=pjoin(args.data_root, "new_joints"),
        body_model_dir=args.body_model_dir,
        unit_length=args.unit_length,
        max_motion_length=args.max_motion_length,
        evaluation=False,
        add_noise=True,
        gender=args.smpl_gender,
    )
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=(split == "train")) if world_size > 1 else None
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sampler=sampler,
        shuffle=(sampler is None and split == "train"),
        drop_last=True,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )


def prepare_batch(batch, device):
    noisy_motion, motion, keypoints_2d, det_mask, clean_mask, keypoints_2d_mask, names, text_tokens, lengths = batch
    return {
        "noisy_motion": noisy_motion.detach().float().to(device),
        "motion": motion.detach().float().to(device),
        "keypoints_2d": keypoints_2d.detach().float().to(device),
        "det_mask": det_mask.detach().float().to(device),
        "clean_mask": clean_mask.detach().float().to(device),
        "keypoints_2d_mask": keypoints_2d_mask.detach().float().to(device),
        "names": names,
        "text_tokens": text_tokens.detach().long().to(device),
        "lengths": lengths.detach().long().to(device),
    }


def apply_half_mask(det_mask):
    batch = det_mask.shape[0]
    count = batch // 2
    if count > 0:
        indices = torch.randperm(batch, device=det_mask.device)[:count]
        det_mask = det_mask.clone()
        det_mask[indices] = 0
    return det_mask


@torch.no_grad()
def build_training_state(args, ae, clip_model, latent_mean, latent_std, batch, device, use_half_mask):
    batch = prepare_batch(batch, device)
    det_mask = apply_half_mask(batch["det_mask"]) if use_half_mask else batch["det_mask"]
    real_latent = ae.encode(batch["motion"]).permute(0, 2, 3, 1)
    real_latent_norm = (real_latent - latent_mean) / latent_std
    conditions = build_c5_conditions(
        ae,
        clip_model,
        batch["motion"],
        batch["noisy_motion"],
        batch["keypoints_2d"],
        det_mask,
        batch["clean_mask"],
        batch["keypoints_2d_mask"],
        batch["text_tokens"],
        latent_mean,
        latent_std,
    )
    latent_lengths = batch["lengths"] // args.unit_length
    valid_mask = lengths_to_mask(latent_lengths, real_latent_norm.shape[1])
    return real_latent_norm, conditions, latent_lengths, valid_mask


def predict_fake_latent(model_ref, real_latent_norm, conditions, valid_mask):
    t, x0, x1 = model_ref.train_diffusion.sample(real_latent_norm)
    t, xt, _ = model_ref.train_diffusion.path_sampler.plan(t, x0, x1)
    attention_mask = valid_mask.unsqueeze(-1).repeat(1, 1, model_ref.patches_per_frame).flatten(1).unsqueeze(1).unsqueeze(1)
    velocity = model_ref.forward_velocity(xt.permute(0, 3, 1, 2), t, conditions, attention_mask)
    return x0 + velocity.permute(0, 2, 3, 1)


def generator_losses(args, model, discriminator, real_latent_norm, conditions, latent_lengths, valid_mask, use_adversarial):
    model_ref = unwrap(model)
    loss_flow = model(real_latent_norm.permute(0, 3, 1, 2), conditions, latent_lengths)
    fake_latent = predict_fake_latent(model_ref, real_latent_norm, conditions, valid_mask)
    fake_logits = discriminator(mask_and_flatten_for_discriminator(fake_latent, valid_mask))
    loss_adv = F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))
    loss_g = loss_flow + args.lambda_adv * loss_adv if use_adversarial else loss_flow
    return loss_flow, loss_adv, loss_g, fake_latent


def discriminator_losses(discriminator, real_latent_norm, fake_latent, valid_mask):
    real_logits = discriminator(mask_and_flatten_for_discriminator(real_latent_norm, valid_mask))
    fake_logits = discriminator(mask_and_flatten_for_discriminator(fake_latent.detach(), valid_mask))
    loss_real = F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
    loss_fake = F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
    return 0.5 * (loss_real + loss_fake), loss_real, loss_fake


def maybe_resume(args, model, ema_model, discriminator, optimizer_g, scheduler_g, optimizer_d, scheduler_d, model_dir, device):
    start_epoch = 0
    iteration = 0
    if not args.resume:
        return start_epoch, iteration

    checkpoint_path = args.resume if args.resume != "latest" else pjoin(model_dir, "latest.tar")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    unwrap(model).load_state_dict(checkpoint["cleanmdm"])
    optimizer_g.load_state_dict(checkpoint["optimizer_cleanmdm"])
    scheduler_g.load_state_dict(checkpoint["scheduler"])
    if ema_model is not None and "ema_cleanmdm" in checkpoint:
        ema_model.load_state_dict(checkpoint["ema_cleanmdm"])
    start_epoch = int(checkpoint["epoch"]) + 1
    iteration = int(checkpoint["total_it"])

    discriminator_path = pjoin(model_dir, "discriminator_latest.pth")
    if os.path.exists(discriminator_path):
        disc_checkpoint = torch.load(discriminator_path, map_location=device)
        unwrap(discriminator).load_state_dict(disc_checkpoint["discriminator"])
        optimizer_d.load_state_dict(disc_checkpoint["optimizer_d"])
        scheduler_d.load_state_dict(disc_checkpoint["scheduler_d"])
    return start_epoch, iteration


def main(args):
    world_size, rank, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    set_seed(args.seed, rank)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    mean = np.load(pjoin(args.data_root, "Mean_22x3.npy"))
    std = np.load(pjoin(args.data_root, "Std_22x3.npy"))
    train_loader = make_loader(args, "train", mean, std, world_size, rank)
    val_loader = make_loader(args, "val", mean, std, world_size, rank)

    ae = load_autoencoder(args, device)
    latent_mean_np = np.load(args.latent_mean)
    latent_std_np = np.load(args.latent_std)
    latent_mean, latent_std = latent_stats_for_btjc(latent_mean_np, latent_std_np, device)

    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False, download_root=args.clip_cache_dir)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad_(False)

    model = CLEANMDM_MODELS[args.model](input_dim=ae.output_emb_width, feat2d_dim=22 * 2, cond_drop_prob=args.cond_drop_prob).to(device)
    ema_model = copy.deepcopy(model).eval() if is_main_process() else None
    if ema_model is not None:
        for param in ema_model.parameters():
            param.requires_grad_(False)
        ema_model.to(device)

    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank]} if torch.cuda.is_available() else {}
        model = DDP(model, find_unused_parameters=True, **ddp_kwargs)

    discriminator_input_dim = ae.output_emb_width * (args.max_motion_length // args.unit_length) * 22
    discriminator = MotionDiscriminator(discriminator_input_dim).to(device)
    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank]} if torch.cuda.is_available() else {}
        discriminator = DDP(discriminator, **ddp_kwargs)

    optimizer_g = optim.AdamW(model.parameters(), betas=(0.9, 0.99), lr=args.lr, weight_decay=args.weight_decay)
    optimizer_d = optim.AdamW(discriminator.parameters(), betas=(0.9, 0.99), lr=args.lr_d, weight_decay=args.weight_decay)
    scheduler_g = torch.optim.lr_scheduler.MultiStepLR(optimizer_g, milestones=args.milestones, gamma=args.lr_decay)
    scheduler_d = torch.optim.lr_scheduler.MultiStepLR(optimizer_d, milestones=args.milestones, gamma=args.lr_decay)

    model_dir = pjoin(args.output_dir, "checkpoints", args.run_name)
    if is_main_process():
        os.makedirs(model_dir, exist_ok=True)
        writer = SummaryWriter(model_dir)
        with open(pjoin(model_dir, "args.txt"), "w", encoding="utf-8") as f:
            for key, value in sorted(vars(args).items()):
                f.write(f"{key}: {value}\n")
    else:
        writer = None

    start_epoch, iteration = maybe_resume(
        args,
        model,
        ema_model,
        discriminator,
        optimizer_g,
        scheduler_g,
        optimizer_d,
        scheduler_d,
        model_dir,
        device,
    )

    total_iters = args.epochs * len(train_loader)
    start_time = time.time()
    logs = defaultdict(default_loss_value, OrderedDict())

    for epoch in range(start_epoch, args.epochs):
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        model.train()
        discriminator.train()
        use_adversarial = epoch >= args.start_discriminator_epoch

        for inner_iter, batch in enumerate(train_loader):
            iteration += 1
            real_latent_norm, conditions, latent_lengths, valid_mask = build_training_state(
                args, ae, clip_model, latent_mean, latent_std, batch, device, use_half_mask=True
            )

            set_requires_grad(discriminator, False)
            set_requires_grad(model, True)
            optimizer_g.zero_grad(set_to_none=True)
            discriminator.eval()
            loss_flow, loss_adv, loss_g, fake_latent = generator_losses(
                args, model, discriminator, real_latent_norm, conditions, latent_lengths, valid_mask, use_adversarial
            )
            loss_g.backward()
            optimizer_g.step()
            scheduler_g.step()

            loss_d = loss_d_real = loss_d_fake = None
            if use_adversarial and iteration % args.g_d_steps == 0:
                set_requires_grad(discriminator, True)
                set_requires_grad(model, False)
                optimizer_d.zero_grad(set_to_none=True)
                discriminator.train()
                loss_d, loss_d_real, loss_d_fake = discriminator_losses(discriminator, real_latent_norm, fake_latent, valid_mask)
                loss_d.backward()
                optimizer_d.step()
                scheduler_d.step()

            if is_main_process():
                update_ema(unwrap(model), ema_model, args.ema_decay)
                logs["loss_flow"] += loss_flow.item()
                logs["loss_adv"] += loss_adv.item()
                logs["loss_g"] += loss_g.item()
                logs["lr_g"] += optimizer_g.param_groups[0]["lr"]
                if loss_d is not None:
                    logs["loss_d"] += loss_d.item()
                    logs["loss_d_real"] += loss_d_real.item()
                    logs["loss_d_fake"] += loss_d_fake.item()
                    logs["lr_d"] += optimizer_d.param_groups[0]["lr"]
                if iteration % args.log_every == 0:
                    mean_losses = OrderedDict((key, value / args.log_every) for key, value in logs.items())
                    for key, value in mean_losses.items():
                        writer.add_scalar(f"train/{key}", value, iteration)
                    print(format_losses(start_time, iteration, total_iters, mean_losses, epoch=epoch, inner_iter=inner_iter))
                    logs = defaultdict(default_loss_value, OrderedDict())
                    save_checkpoint(pjoin(model_dir, "latest.tar"), epoch, unwrap(model), optimizer_g, scheduler_g, iteration, ema_model)
                    torch.save(
                        {
                            "discriminator": unwrap(discriminator).state_dict(),
                            "optimizer_d": optimizer_d.state_dict(),
                            "scheduler_d": scheduler_d.state_dict(),
                            "epoch": epoch,
                            "total_it": iteration,
                        },
                        pjoin(model_dir, "discriminator_latest.pth"),
                    )

        val_losses = validate(args, model, discriminator, ae, clip_model, latent_mean, latent_std, val_loader, device, epoch >= args.start_discriminator_epoch)
        if is_main_process():
            for key, value in val_losses.items():
                writer.add_scalar(f"val/{key}", value, epoch)
            print(f"Validation epoch {epoch}: " + ", ".join(f"{key}={value:.4f}" for key, value in val_losses.items()))
            if (epoch + 1) % args.save_every == 0:
                save_checkpoint(pjoin(model_dir, f"epoch_{epoch + 1}.tar"), epoch, unwrap(model), optimizer_g, scheduler_g, iteration, ema_model)
                torch.save(
                    {
                        "discriminator": unwrap(discriminator).state_dict(),
                        "optimizer_d": optimizer_d.state_dict(),
                        "scheduler_d": scheduler_d.state_dict(),
                    },
                    pjoin(model_dir, f"discriminator_epoch_{epoch + 1}.pth"),
                )

    cleanup_distributed()


@torch.no_grad()
def validate(args, model, discriminator, ae, clip_model, latent_mean, latent_std, val_loader, device, use_adversarial):
    model.eval()
    discriminator.eval()
    totals = torch.zeros(4, device=device)
    count = 0
    for batch in val_loader:
        real_latent_norm, conditions, latent_lengths, valid_mask = build_training_state(
            args, ae, clip_model, latent_mean, latent_std, batch, device, use_half_mask=True
        )
        loss_flow, loss_adv, loss_g, fake_latent = generator_losses(
            args, model, discriminator, real_latent_norm, conditions, latent_lengths, valid_mask, use_adversarial
        )
        loss_d, _, _ = discriminator_losses(discriminator, real_latent_norm, fake_latent, valid_mask)
        totals += torch.stack([loss_flow.detach(), loss_adv.detach(), loss_g.detach(), loss_d.detach()])
        count += 1
    totals = reduce_sum(totals)
    count_tensor = reduce_sum(torch.tensor(float(count), device=device))
    totals = totals / count_tensor.clamp_min(1.0)
    return {"loss_flow": totals[0].item(), "loss_adv": totals[1].item(), "loss_g": totals[2].item(), "loss_d": totals[3].item()}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="CleanMDM_C5")
    parser.add_argument("--model", default="CleanMDM-Flow-S-PatchSize22", choices=sorted(CLEANMDM_MODELS.keys()))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--body-model-dir", required=True)
    parser.add_argument("--ae-checkpoint", required=True)
    parser.add_argument("--latent-mean", required=True)
    parser.add_argument("--latent-std", required=True)
    parser.add_argument("--output-dir", default="./outputs")
    parser.add_argument("--clip-cache-dir", default=None)
    parser.add_argument("--smpl-gender", default="male")
    parser.add_argument("--is-ae", dest="is_ae", action="store_true", default=True)
    parser.add_argument("--use-vae", dest="is_ae", action="store_false")
    parser.add_argument("--max-motion-length", type=int, default=196)
    parser.add_argument("--unit-length", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--lr-d", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--milestones", nargs="+", type=int, default=[15000])
    parser.add_argument("--lr-decay", type=float, default=0.1)
    parser.add_argument("--lambda-adv", type=float, default=0.01)
    parser.add_argument("--cond-drop-prob", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--g-d-steps", type=int, default=1)
    parser.add_argument("--start-discriminator-epoch", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=3407)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
