import codecs
import os
import random
from os.path import join as pjoin

import clip
import numpy as np
import smplx
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle, matrix_to_quaternion, quaternion_to_matrix
from torch.utils import data
from torch.utils.data._utils.collate import default_collate
from tqdm import tqdm

from cleanmdm.data.artifacts import motion_artifacts
from cleanmdm.data.camera import sample_2d_keypoints


def collate_fn(batch):
    if not batch:
        return None
    batch.sort(key=lambda x: x[8], reverse=True)
    return default_collate(batch)


class MultimodalMotionDataset(data.Dataset):
    def __init__(
        self,
        mean,
        std,
        split_file,
        motion_dir,
        body_model_dir,
        unit_length=4,
        max_motion_length=196,
        evaluation=False,
        add_noise=True,
        gender="male",
        preload=True,
    ):
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.motion_dir = motion_dir
        self.text_dir = motion_dir.replace("new_joints", "texts")
        self.unit_length = unit_length
        self.max_motion_length = max_motion_length
        self.evaluation = evaluation
        self.add_noise = add_noise
        self.min_motion_len = 24

        if not body_model_dir or not os.path.exists(body_model_dir):
            raise FileNotFoundError("SMPL body model directory is required")
        self.smpl = smplx.create(model_path=body_model_dir, model_type="smpl", gender=gender)
        self.smpl.eval()
        for param in self.smpl.parameters():
            param.requires_grad_(False)

        with open(split_file, "r", encoding="utf-8") as f:
            self.id_list = [line.strip() for line in f.readlines() if line.strip()]

        self.all_data = []
        if preload:
            self._preload()

    def _preload(self):
        for name in tqdm(self.id_list, desc="Loading motions"):
            motion_path = pjoin(self.motion_dir, name + ".npz")
            if not os.path.exists(motion_path):
                continue
            motion, condition_motion, det_mask = self.process_npz_file(motion_path)
            if len(motion) < self.min_motion_len:
                continue

            text_path = pjoin(self.text_dir, name + ".txt")
            text = "A person is doing something."
            if os.path.exists(text_path):
                with codecs.open(text_path, "r", "utf-8") as f:
                    text = f.read().strip()
            text_tokens = clip.tokenize([text], truncate=True)[0].cpu().numpy().astype(np.int64)

            length = min(len(motion), self.max_motion_length)
            motion = motion[:length]
            condition_motion = condition_motion[:length]
            det_mask = det_mask[:length]

            if not self.add_noise:
                condition_motion = motion.copy()
                det_mask = np.zeros((length,), dtype=np.int32)

            motion = self.move_xz_to_origin(motion)
            condition_motion = self.move_xz_to_origin(condition_motion)
            condition_motion[:, :, 1] += motion[0, 0, 1] - condition_motion[0, 0, 1]
            det_mask[0] = 0

            motion = self._pad_motion(motion)
            condition_motion = self._pad_motion(condition_motion)
            det_mask = self._pad_mask(det_mask)

            self.all_data.append(
                {
                    "condition_motion": ((condition_motion - self.mean) / self.std).astype(np.float32),
                    "motion": ((motion - self.mean) / self.std).astype(np.float32),
                    "length": length,
                    "name": name,
                    "det_mask": det_mask.astype(np.int32),
                    "text_tokens": text_tokens,
                }
            )

    def _pad_motion(self, motion):
        if motion.shape[0] >= self.max_motion_length:
            return motion[: self.max_motion_length]
        padding = np.zeros((self.max_motion_length - motion.shape[0], motion.shape[1], motion.shape[2]), dtype=motion.dtype)
        return np.concatenate([motion, padding], axis=0)

    def _pad_mask(self, mask):
        if mask.shape[0] >= self.max_motion_length:
            return mask[: self.max_motion_length]
        padding = np.zeros((self.max_motion_length - mask.shape[0],), dtype=mask.dtype)
        return np.concatenate([mask, padding], axis=0)

    @staticmethod
    def move_xz_to_origin(motion):
        motion = motion.copy()
        root_xz = motion[0, 0, [0, 2]]
        motion[:, :, 0] -= root_xz[0]
        motion[:, :, 2] -= root_xz[1]
        return motion

    def process_npz_file(self, file_path):
        data_npz = np.load(file_path)
        clean_trans = data_npz["trans"]
        poses = data_npz["poses"]
        if poses.ndim == 2:
            clean_poses = poses[:, :72]
        elif poses.ndim == 3:
            clean_poses = poses[:, :24, :3].reshape(len(poses), 72)
        else:
            raise ValueError(f"unsupported pose shape: {poses.shape}")

        clean_trans_t = torch.tensor(clean_trans, dtype=torch.float32)
        clean_body_pose = torch.tensor(clean_poses[:, 3:], dtype=torch.float32)
        clean_global_orient = torch.tensor(clean_poses[:, :3], dtype=torch.float32)
        betas = torch.tensor(np.random.uniform(-1, 1, (10,)), dtype=torch.float32).unsqueeze(0).repeat(clean_trans_t.shape[0], 1)

        with torch.no_grad():
            clean_motion = self.smpl(
                betas=betas,
                body_pose=clean_body_pose.view(-1, 23, 3),
                global_orient=clean_global_orient.view(-1, 1, 3),
                transl=clean_trans_t.view(-1, 3),
                return_verts=False,
            )

        quats = matrix_to_quaternion(axis_angle_to_matrix(torch.tensor(clean_poses.reshape(-1, 24, 3)))).numpy()
        mode = "test" if self.evaluation else "train"
        noisy_poses, noisy_trans, det_mask = motion_artifacts(quats, clean_trans.copy(), mode=mode)
        noisy_poses = matrix_to_axis_angle(quaternion_to_matrix(torch.tensor(noisy_poses))).numpy().reshape(len(noisy_poses), 72)
        noisy_trans_t = torch.tensor(noisy_trans, dtype=torch.float32)
        noisy_body_pose = torch.tensor(noisy_poses[:, 3:], dtype=torch.float32)
        noisy_global_orient = torch.tensor(noisy_poses[:, :3], dtype=torch.float32)

        with torch.no_grad():
            noisy_motion = self.smpl(
                betas=betas,
                body_pose=noisy_body_pose.view(-1, 23, 3),
                global_orient=noisy_global_orient.view(-1, 1, 3),
                transl=noisy_trans_t.view(-1, 3),
                return_verts=False,
            )

        clean_joints = clean_motion.joints.detach().cpu().numpy()[:, :22, :]
        noisy_joints = noisy_motion.joints.detach().cpu().numpy()[:, :22, :]
        foot_joint_indices = [10, 11]
        foot_joints = clean_joints[0, foot_joint_indices]
        lowest_foot_point = foot_joints[np.argmin(foot_joints[:, 1])]
        clean_joints = clean_joints - lowest_foot_point[None, None, :]
        return clean_joints.astype(np.float32), noisy_joints.astype(np.float32), det_mask.astype(np.int32)

    def __len__(self):
        return len(self.all_data)

    def __getitem__(self, index):
        item = self.all_data[index]
        det_mask = item["det_mask"]
        defective_indices = np.where(det_mask != 0)[0]
        clean_indices, keypoint_indices = self._sample_keyframes(defective_indices)

        clean_mask = np.zeros((self.max_motion_length,), dtype=np.int32)
        keypoints_2d_mask = np.zeros((self.max_motion_length,), dtype=np.int32)
        clean_mask[clean_indices] = 1
        keypoints_2d_mask[keypoint_indices] = 1

        length = item["length"]
        motion_world = item["motion"] * self.std + self.mean
        keypoints_2d = np.zeros((self.max_motion_length, 22, 2), dtype=np.float32)
        keypoints_2d[:length] = sample_2d_keypoints(motion_world[:length])

        return (
            item["condition_motion"],
            item["motion"],
            keypoints_2d,
            det_mask,
            clean_mask,
            keypoints_2d_mask,
            item["name"],
            item["text_tokens"],
            length,
        )

    @staticmethod
    def _sample_keyframes(defective_indices):
        if defective_indices.size == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        clean_count = int(defective_indices.size * random.uniform(0.03, 0.1))
        keypoint_count = int(defective_indices.size * random.uniform(0.03, 0.1))
        clean_count = min(clean_count, defective_indices.size)
        clean_indices = (
            np.random.choice(defective_indices, size=clean_count, replace=False) if clean_count > 0 else np.array([], dtype=np.int64)
        )
        remaining = np.setdiff1d(defective_indices, clean_indices)
        keypoint_count = min(keypoint_count, remaining.size)
        keypoint_indices = (
            np.random.choice(remaining, size=keypoint_count, replace=False) if keypoint_count > 0 else np.array([], dtype=np.int64)
        )
        return clean_indices, keypoint_indices
