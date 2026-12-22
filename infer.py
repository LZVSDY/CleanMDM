import argparse
from os.path import dirname

import clip
import numpy as np
import torch

from cleanmdm.models import AE_MODELS, CLEANMDM_MODELS
from cleanmdm.utils.conditions import build_c5_conditions, latent_stats_for_bctj, latent_stats_for_btjc


def load_autoencoder(path, is_ae, device):
    ae = AE_MODELS["AE_Model" if is_ae else "VAE_Model"](input_width=3)
    checkpoint = torch.load(path, map_location="cpu")
    ae.load_state_dict(checkpoint["ae"])
    ae.to(device).eval()
    return ae


def load_cleanmdm(path, model_name, input_dim, device):
    model = CLEANMDM_MODELS[model_name](input_dim=input_dim, feat2d_dim=22 * 2)
    checkpoint = torch.load(path, map_location="cpu")
    key = "ema_cleanmdm" if "ema_cleanmdm" in checkpoint else "cleanmdm"
    model.load_state_dict(checkpoint[key], strict=True)
    model.to(device).eval()
    return model


def pad_motion(x, max_length, joints=22, channels=3):
    out = np.zeros((max_length, joints, channels), dtype=np.float32)
    length = min(len(x), max_length)
    out[:length] = x[:length]
    return out, length


def pad_mask(x, max_length):
    out = np.zeros((max_length,), dtype=np.float32)
    if x is not None:
        length = min(len(x), max_length)
        out[:length] = x[:length]
    return out


def read_text(data):
    if "text" not in data:
        return "A person is doing something."
    value = data["text"]
    if value.shape == ():
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    data = np.load(args.input, allow_pickle=True)
    mean = np.load(args.motion_mean).astype(np.float32)
    std = np.load(args.motion_std).astype(np.float32)
    latent_mean_np = np.load(args.latent_mean)
    latent_std_np = np.load(args.latent_std)
    latent_mean_btjc, latent_std_btjc = latent_stats_for_btjc(latent_mean_np, latent_std_np, device)
    latent_mean_bctj, latent_std_bctj = latent_stats_for_bctj(latent_mean_np, latent_std_np, device)

    if "noisy_motion" not in data:
        raise KeyError("input file must contain 'noisy_motion'")
    raw_noisy = data["noisy_motion"].astype(np.float32)
    length = int(data["length"].item()) if "length" in data else len(raw_noisy)
    frame_len = min((length // args.unit_length) * args.unit_length, args.max_motion_length)
    if frame_len <= 0:
        raise ValueError("motion is too short after unit-length truncation")

    noisy_motion, _ = pad_motion(raw_noisy, args.max_motion_length)
    if "clean_motion" in data:
        clean_motion, _ = pad_motion(data["clean_motion"].astype(np.float32), args.max_motion_length)
    else:
        clean_motion = np.zeros_like(noisy_motion)

    if "keypoints_2d" in data:
        keypoints_2d, _ = pad_motion(data["keypoints_2d"].astype(np.float32), args.max_motion_length, joints=22, channels=2)
    else:
        keypoints_2d = np.zeros((args.max_motion_length, 22, 2), dtype=np.float32)

    det_mask = pad_mask(data["det_mask"] if "det_mask" in data else None, args.max_motion_length)
    clean_mask = pad_mask(data["clean_mask"] if "clean_mask" in data else None, args.max_motion_length)
    keypoints_2d_mask = pad_mask(data["keypoints_2d_mask"] if "keypoints_2d_mask" in data else None, args.max_motion_length)

    noisy_norm = ((noisy_motion - mean) / std)[None]
    clean_norm = ((clean_motion - mean) / std)[None]
    keypoints_2d = keypoints_2d[None]

    noisy_t = torch.from_numpy(noisy_norm).float().to(device)
    clean_t = torch.from_numpy(clean_norm).float().to(device)
    keypoints_2d_t = torch.from_numpy(keypoints_2d).float().to(device)
    det_mask_t = torch.from_numpy(det_mask[None]).float().to(device)
    clean_mask_t = torch.from_numpy(clean_mask[None]).float().to(device)
    keypoints_2d_mask_t = torch.from_numpy(keypoints_2d_mask[None]).float().to(device)

    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False, download_root=args.clip_cache_dir)
    clip_model.eval()
    text_tokens = clip.tokenize([read_text(data)], truncate=True).to(device)

    ae = load_autoencoder(args.ae_checkpoint, args.is_ae, device)
    model = load_cleanmdm(args.checkpoint, args.model, ae.output_emb_width, device)

    with torch.no_grad():
        conditions = build_c5_conditions(
            ae,
            clip_model,
            clean_t,
            noisy_t,
            keypoints_2d_t,
            det_mask_t,
            clean_mask_t,
            keypoints_2d_mask_t,
            text_tokens,
            latent_mean_btjc,
            latent_std_btjc,
        )
        latent_lengths = torch.tensor([frame_len // args.unit_length], dtype=torch.long, device=device)
        generated_latent = model.generate(
            conditions,
            latent_lengths,
            cfg_scale=args.cfg_scale,
            sampling_method=args.sampling_method,
            num_steps=args.num_steps,
        )
        generated_latent = generated_latent * latent_std_bctj + latent_mean_bctj
        generated_motion = ae.decode(generated_latent).squeeze(0)[:frame_len]
        generated_motion = generated_motion.cpu().numpy() * std + mean

    if dirname(args.output):
        import os

        os.makedirs(dirname(args.output), exist_ok=True)
    np.savez(args.output, clean_motion=generated_motion.astype(np.float32), length=np.array(frame_len, dtype=np.int32))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ae-checkpoint", required=True)
    parser.add_argument("--motion-mean", required=True)
    parser.add_argument("--motion-std", required=True)
    parser.add_argument("--latent-mean", required=True)
    parser.add_argument("--latent-std", required=True)
    parser.add_argument("--model", default="CleanMDM-Flow-S-PatchSize22", choices=sorted(CLEANMDM_MODELS.keys()))
    parser.add_argument("--clip-cache-dir", default=None)
    parser.add_argument("--is-ae", dest="is_ae", action="store_true", default=True)
    parser.add_argument("--use-vae", dest="is_ae", action="store_false")
    parser.add_argument("--max-motion-length", type=int, default=196)
    parser.add_argument("--unit-length", type=int, default=4)
    parser.add_argument("--cfg-scale", type=float, default=3.0)
    parser.add_argument("--sampling-method", default="euler")
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
