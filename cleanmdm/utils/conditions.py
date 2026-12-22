import torch

from cleanmdm.utils.masks import (
    apply_frame_mask_to_motion,
    detmask_to_confidence,
    downsample_1d_mask,
    downsample_2d_with_keyframe_mask,
)
from cleanmdm.utils.text import encode_clip_text_tokens


def latent_stats_for_btjc(mean, std, device):
    mean = torch.as_tensor(mean, device=device, dtype=torch.float32).view(1, 1, 1, -1)
    std = torch.as_tensor(std, device=device, dtype=torch.float32).view(1, 1, 1, -1)
    return mean, std


def latent_stats_for_bctj(mean, std, device):
    mean = torch.as_tensor(mean, device=device, dtype=torch.float32).view(1, -1, 1, 1)
    std = torch.as_tensor(std, device=device, dtype=torch.float32).view(1, -1, 1, 1)
    return mean, std


@torch.no_grad()
def build_c5_conditions(
    ae,
    clip_model,
    motion,
    noisy_motion,
    keypoints_2d,
    det_mask,
    clean_mask,
    keypoints_2d_mask,
    text_tokens,
    latent_mean,
    latent_std,
):
    conf_noisy = detmask_to_confidence(det_mask)
    noisy_masked = apply_frame_mask_to_motion(noisy_motion, conf_noisy)
    noisy_latent = ae.encode(noisy_masked).permute(0, 2, 3, 1)
    noisy_latent = (noisy_latent - latent_mean) / latent_std
    batch, latent_frames, joints, channels = noisy_latent.shape
    noisy_tokens = noisy_latent.reshape(batch, latent_frames, joints * channels)
    w_noisy = downsample_1d_mask(conf_noisy, factor=4, mode="mean")

    clean_masked = apply_frame_mask_to_motion(motion, clean_mask.float())
    clean_latent = ae.encode(clean_masked).permute(0, 2, 3, 1)
    clean_latent = (clean_latent - latent_mean) / latent_std
    clean_tokens = clean_latent.reshape(batch, latent_frames, joints * channels)
    w_clean = downsample_1d_mask(clean_mask.float(), factor=4, mode="mean")

    x2d_ds, w_2d = downsample_2d_with_keyframe_mask(keypoints_2d, keypoints_2d_mask)
    feat2d_tokens = x2d_ds.reshape(batch, x2d_ds.shape[1], x2d_ds.shape[2] * x2d_ds.shape[3])

    text_ctx = encode_clip_text_tokens(clip_model, text_tokens)
    text_mask = text_tokens != 0

    min_frames = min(noisy_tokens.shape[1], clean_tokens.shape[1], feat2d_tokens.shape[1], w_noisy.shape[1], w_clean.shape[1], w_2d.shape[1])
    return {
        "noisy3d": noisy_tokens[:, :min_frames],
        "w_noisy3d": w_noisy[:, :min_frames],
        "clean3d": clean_tokens[:, :min_frames],
        "w_clean3d": w_clean[:, :min_frames],
        "feat2d": feat2d_tokens[:, :min_frames],
        "w_2d": w_2d[:, :min_frames],
        "text_ctx": text_ctx,
        "text_mask": text_mask,
        "w_text": torch.ones_like(w_noisy[:, :min_frames]),
    }
