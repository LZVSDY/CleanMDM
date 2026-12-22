import torch


def detmask_to_confidence(det_mask):
    if det_mask.dtype != torch.float32:
        det_mask = det_mask.float()
    return (det_mask <= 0.0).float()


def downsample_1d_mask(mask, factor=4, mode="mean"):
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    if mask.dim() != 2:
        raise ValueError(f"mask must be [B, T], got {tuple(mask.shape)}")
    batch, frames = mask.shape
    frames = (frames // factor) * factor
    mask = mask[:, :frames].float().view(batch, frames // factor, factor)
    if mode == "mean":
        out = mask.mean(dim=-1)
    elif mode == "max":
        out = mask.max(dim=-1).values
    elif mode == "min":
        out = mask.min(dim=-1).values
    else:
        raise ValueError(f"unknown mode: {mode}")
    return out.clamp(0.0, 1.0)


def apply_frame_mask_to_motion(motion, frame_mask):
    if frame_mask.dim() == 1:
        frame_mask = frame_mask.unsqueeze(0)
    return motion * frame_mask.unsqueeze(-1).unsqueeze(-1)


def downsample_2d_with_keyframe_mask(x2d, mask2d, factor=4, weight_mode="max"):
    if mask2d.dim() == 1:
        mask2d = mask2d.unsqueeze(0)
    if x2d.dim() != 4 or mask2d.dim() != 2:
        raise ValueError(f"expected x2d [B,T,J,2] and mask [B,T], got {tuple(x2d.shape)} {tuple(mask2d.shape)}")
    batch, frames, joints, channels = x2d.shape
    frames = (frames // factor) * factor
    x2d = x2d[:, :frames]
    mask2d = mask2d[:, :frames].float()
    xw = x2d.view(batch, frames // factor, factor, joints, channels)
    mw = mask2d.view(batch, frames // factor, factor, 1, 1)
    count = mw.sum(dim=2)
    x_ds = (xw * mw).sum(dim=2) / count.clamp_min(1.0)
    x_ds = torch.where(count > 0, x_ds, torch.zeros_like(x_ds))
    if weight_mode == "ratio":
        w_2d = (count.squeeze(-1).squeeze(-1) / factor).clamp(0.0, 1.0)
    elif weight_mode == "max":
        w_2d = (count.squeeze(-1).squeeze(-1) > 0).float()
    else:
        raise ValueError(f"unknown weight mode: {weight_mode}")
    return x_ds, w_2d


def lengths_to_mask(lengths, max_len):
    if not torch.is_tensor(lengths):
        lengths = torch.as_tensor(lengths)
    return torch.arange(max_len, device=lengths.device).expand(len(lengths), max_len) < lengths.unsqueeze(1)
