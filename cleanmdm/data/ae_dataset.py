import os
import random
from os.path import join as pjoin

import numpy as np
import smplx
import torch
from torch.utils import data
from tqdm import tqdm


class AEMotionDataset(data.Dataset):
    def __init__(
        self,
        mean,
        std,
        split_file,
        motion_dir,
        window_size=64,
        max_motion_length=196,
        body_model_dir=None,
        gender="male",
        preload=True,
        random_crop=True,
    ):
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.motion_dir = motion_dir
        self.window_size = window_size
        self.max_motion_length = max_motion_length
        self.body_model_dir = body_model_dir
        self.random_crop = random_crop
        self.smpl = None

        with open(split_file, "r", encoding="utf-8") as f:
            self.id_list = [line.strip() for line in f.readlines() if line.strip()]

        if self._uses_npz() and body_model_dir:
            self.smpl = smplx.create(model_path=body_model_dir, model_type="smpl", gender=gender)
            self.smpl.eval()
            for param in self.smpl.parameters():
                param.requires_grad_(False)

        self.motions = []
        if preload:
            self._preload()

    def _uses_npz(self):
        for name in self.id_list:
            if os.path.exists(self._path_for_name(name, ".npz")):
                return True
        return False

    def _path_for_name(self, name, suffix):
        return pjoin(self.motion_dir, name if name.endswith(suffix) else name + suffix)

    def _preload(self):
        for name in tqdm(self.id_list, desc="Loading AE motions"):
            path = self._path_for_name(name, ".npy")
            if os.path.exists(path):
                motion = np.load(path).astype(np.float32)
            else:
                path = self._path_for_name(name, ".npz")
                if not os.path.exists(path):
                    continue
                motion = self._load_npz_motion(path)
            if len(motion) < 4:
                continue
            motion = self.move_xz_to_origin(motion)
            motion = ((motion - self.mean) / self.std).astype(np.float32)
            self.motions.append({"name": name, "motion": motion, "length": min(len(motion), self.max_motion_length)})

    def _load_npz_motion(self, file_path):
        if self.smpl is None:
            raise FileNotFoundError("SMPL body model directory is required for npz motions")
        data_npz = np.load(file_path)
        trans = data_npz["trans"]
        poses = data_npz["poses"]
        if poses.ndim == 2:
            poses = poses[:, :72]
        elif poses.ndim == 3:
            poses = poses[:, :24, :3].reshape(len(poses), 72)
        else:
            raise ValueError(f"unsupported pose shape: {poses.shape}")

        trans_t = torch.tensor(trans, dtype=torch.float32)
        body_pose = torch.tensor(poses[:, 3:], dtype=torch.float32)
        global_orient = torch.tensor(poses[:, :3], dtype=torch.float32)
        betas = torch.zeros(trans_t.shape[0], 10, dtype=torch.float32)

        with torch.no_grad():
            output = self.smpl(
                betas=betas,
                body_pose=body_pose.view(-1, 23, 3),
                global_orient=global_orient.view(-1, 1, 3),
                transl=trans_t.view(-1, 3),
                return_verts=False,
            )
        joints = output.joints.detach().cpu().numpy()[:, :22, :].astype(np.float32)
        foot_joints = joints[0, [10, 11]]
        lowest_foot_point = foot_joints[np.argmin(foot_joints[:, 1])]
        return joints - lowest_foot_point[None, None, :]

    @staticmethod
    def move_xz_to_origin(motion):
        motion = motion.copy()
        root_xz = motion[0, 0, [0, 2]]
        motion[:, :, 0] -= root_xz[0]
        motion[:, :, 2] -= root_xz[1]
        return motion

    def __len__(self):
        return len(self.motions)

    def __getitem__(self, index):
        item = self.motions[index]
        motion = item["motion"][: self.max_motion_length]
        length = min(item["length"], len(motion))
        target_length = self.window_size if self.window_size and self.window_size > 0 else min(len(motion), self.max_motion_length)
        if len(motion) >= target_length:
            start = random.randint(0, len(motion) - target_length) if self.random_crop and len(motion) > target_length else 0
            clip = motion[start : start + target_length]
            clip_length = target_length
        else:
            clip = motion
            clip_length = length
        if len(clip) < target_length:
            pad = np.zeros((target_length - len(clip), clip.shape[1], clip.shape[2]), dtype=np.float32)
            clip = np.concatenate([clip, pad], axis=0)
        return clip.astype(np.float32), np.int64(clip_length), item["name"]
