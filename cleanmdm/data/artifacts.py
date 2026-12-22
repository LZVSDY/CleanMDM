import random

import numpy as np
from scipy.ndimage import gaussian_filter1d


LOWER_BODY_JOINTS = [0, 1, 2, 4, 5, 7, 8, 10, 11]
LEFT_LEG_JOINTS = [2, 5, 8, 11]
RIGHT_LEG_JOINTS = [1, 4, 7, 10]


def _taper_window(length, dtype=np.float32):
    t = np.linspace(0, np.pi, length, dtype=dtype)
    return (np.sin(t) ** 2).astype(dtype)


def _zero_net_displacement_velocity(velocity, window, eps=1e-8):
    window_sum = np.sum(window) + eps
    mean = np.sum(velocity, axis=0, keepdims=True) / window_sum
    return velocity - window[:, None] * mean


def motion_artifacts(poses, trans, mode="train", force_artifact_type=None):
    poses = poses.copy()
    trans = trans.copy()
    frames, joints, channels = poses.shape
    candidates = ["jittering", "floating", "foot sliding", "drifting"]
    if force_artifact_type is not None:
        aug_types = [force_artifact_type] if force_artifact_type in candidates else []
    else:
        aug_types = random.sample(candidates, random.randint(1, len(candidates)))

    det_mask = np.zeros_like(trans[:, 0], dtype=np.int32)
    if frames < 60:
        return poses, trans, det_mask

    for aug_type in aug_types:
        if mode == "train":
            aug_length = min(frames - 2, random.randint(50, min(75, frames - 2)))
        else:
            aug_length = random.randint(min(20, int(0.8 * frames)), min(40, int(0.8 * frames)))
        start = random.randint(1, frames - aug_length)
        end = start + aug_length

        if aug_type == "jittering":
            noise = np.clip(np.random.randn(frames, joints, channels) * 0.1 * (np.random.random() * 0.5 + 0.5), -0.5, 0.5)
            select_id = np.random.choice(np.array([0, 1, 2, 3]), p=np.array([0.4, 0.3, 0.15, 0.15]))
            if select_id == 0:
                selected = random.sample(list(range(joints)), random.randint(1, joints))
            elif select_id == 1:
                selected = LOWER_BODY_JOINTS[random.choice((0, 1, 3, 5, 7)) :]
            elif select_id == 2:
                selected = LEFT_LEG_JOINTS[random.choice(range(len(LEFT_LEG_JOINTS))) :]
            else:
                selected = RIGHT_LEG_JOINTS[random.choice(range(len(RIGHT_LEG_JOINTS))) :]
            poses[start:end, selected] += noise[start:end, selected]
            if np.random.random() < 0.25:
                radius = round(6 * (np.random.random() * 2 + 2))
                poses[start:end, selected] = gaussian_filter1d(
                    poses[:, selected], sigma=4, axis=0, radius=radius, mode="nearest"
                )[start:end]
            det_mask[start:end] = 1

        elif aug_type == "foot sliding":
            length = aug_length
            window = _taper_window(length, dtype=trans.dtype)
            xz = trans[:, [0, 2]].copy()
            root_velocity = np.diff(xz, axis=0, prepend=xz[0:1])
            extra_velocity = root_velocity[start:end] * (np.random.random((length, 1)).astype(trans.dtype) * 6.0)
            extra_velocity = _zero_net_displacement_velocity(extra_velocity * window[:, None], window)
            delta = np.cumsum(extra_velocity, axis=0)
            ramp = np.linspace(0.0, 1.0, length, dtype=trans.dtype)[:, None]
            trans[start:end, [0, 2]] = xz[start:end] + delta - ramp * delta[-1:]
            det_mask[start:end] = 2

        elif aug_type == "drifting":
            length = aug_length
            window = _taper_window(length, dtype=trans.dtype)
            velocity = np.random.randn(length, 2).astype(trans.dtype)
            velocity = velocity / (np.linalg.norm(velocity, axis=1, keepdims=True) + 1e-8)
            velocity = velocity * (np.random.random((length, 1)).astype(trans.dtype) * 0.125)
            velocity = _zero_net_displacement_velocity(velocity * window[:, None], window)
            trans[start:end, [0, 2]] += np.cumsum(velocity, axis=0)
            det_mask[start:end] = 3

        elif aug_type == "floating":
            length = aug_length
            window = _taper_window(length, dtype=trans.dtype)
            velocity = np.random.uniform(-0.04, 0.04, size=(length, 1)).astype(trans.dtype)
            velocity = _zero_net_displacement_velocity(velocity * window[:, None], window)
            trans[start:end, 1] += np.cumsum(velocity, axis=0).reshape(-1)
            det_mask[start:end] = 4

    return poses, trans, det_mask
