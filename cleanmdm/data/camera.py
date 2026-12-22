import random

import numpy as np
import torch
import torch.nn.functional as F


def crop_scale(motion, scale_range=(1, 1)):
    result = motion.copy()
    valid = motion[motion[..., 2] != 0][:, :2]
    if len(valid) < 4:
        return np.zeros_like(motion)
    xmin, ymin = valid.min(axis=0)
    xmax, ymax = valid.max(axis=0)
    ratio = np.random.uniform(low=scale_range[0], high=scale_range[1])
    scale = max(xmax - xmin, ymax - ymin) * ratio
    if scale == 0:
        return np.zeros_like(motion)
    xs = (xmin + xmax - scale) / 2
    ys = (ymin + ymax - scale) / 2
    result[..., :2] = (motion[..., :2] - [xs, ys]) / scale
    result[..., :2] = (result[..., :2] - 0.5) * 2
    return np.clip(result, -1, 1)


def look_at(camera_positions, targets, world_up=torch.tensor([0.0, 1.0, 0.0])):
    batched = camera_positions.dim() == 2
    if not batched:
        camera_positions = camera_positions.unsqueeze(0)
        targets = targets.unsqueeze(0)
    world_up = world_up.to(device=camera_positions.device, dtype=camera_positions.dtype)
    z_axis = F.normalize(camera_positions - targets, p=2, dim=1)
    x_axis = F.normalize(torch.cross(world_up.expand_as(z_axis), z_axis, dim=1), p=2, dim=1)
    nan_mask = torch.any(torch.isnan(x_axis), dim=1)
    if torch.any(nan_mask):
        perturbed_up = world_up + torch.tensor([1e-6, 0.0, 0.0], device=world_up.device, dtype=world_up.dtype)
        x_axis[nan_mask] = F.normalize(torch.cross(perturbed_up.expand_as(z_axis[nan_mask]), z_axis[nan_mask], dim=1), p=2, dim=1)
    y_axis = F.normalize(torch.cross(z_axis, x_axis, dim=1), p=2, dim=1)
    rotation = torch.stack([x_axis, y_axis, z_axis], dim=2)
    translation = camera_positions.unsqueeze(2)
    rt = torch.cat([rotation, translation], dim=2)
    bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], device=rt.device, dtype=rt.dtype).expand(rt.shape[0], 1, 4)
    rt = torch.cat([rt, bottom], dim=1)
    return rt if batched else rt.squeeze(0)


class CameraPathGenerator:
    def __init__(self, keypoints_3d):
        if keypoints_3d.dim() != 3 or keypoints_3d.shape[2] != 3:
            raise ValueError("keypoints_3d must have shape [T, J, 3]")
        self.keypoints_3d = keypoints_3d
        self.num_frames = keypoints_3d.shape[0]
        self.scene_center_over_time = keypoints_3d.mean(dim=1)
        self.overall_scene_center = self.scene_center_over_time.mean(dim=0)
        min_vals = keypoints_3d.reshape(-1, 3).min(dim=0).values
        max_vals = keypoints_3d.reshape(-1, 3).max(dim=0).values
        self.scene_size = torch.norm(max_vals - min_vals).clamp_min(1.0)

    def fixed(self, position_offset=None, target_offset=None, random_strength=0.1):
        position_offset = torch.tensor([0.0, 0.5, -2.5] if position_offset is None else position_offset, dtype=torch.float32)
        target_offset = torch.tensor([0.0, 0.0, 0.0] if target_offset is None else target_offset, dtype=torch.float32)
        rand_pos = (torch.rand(3) - 0.5) * 2 * random_strength * self.scene_size
        target = self.overall_scene_center + target_offset * self.scene_size
        position = self.overall_scene_center + position_offset * self.scene_size + rand_pos
        return look_at(position, target).unsqueeze(0).repeat(self.num_frames, 1, 1)

    def dolly(self, mode="in", start_dist_factor=3.0, end_dist_factor=1.5, random_strength=0.2):
        if mode == "in":
            start_dist, end_dist = start_dist_factor, end_dist_factor
        elif mode == "out":
            start_dist, end_dist = end_dist_factor, start_dist_factor
        else:
            raise ValueError("mode must be 'in' or 'out'")
        direction = F.normalize(torch.tensor([0.0, 0.3, -1.0]) + (torch.rand(3) - 0.5) * 2 * random_strength, p=2, dim=0)
        distances = torch.linspace(start_dist * self.scene_size, end_dist * self.scene_size, self.num_frames)
        targets = self.scene_center_over_time
        positions = targets + distances.unsqueeze(1) * direction.unsqueeze(0)
        return look_at(positions, targets)

    def follow(self, offset_factor=None, random_strength=0.1):
        offset_factor = torch.tensor([0.0, 0.4, -2.0] if offset_factor is None else offset_factor, dtype=torch.float32)
        offset = offset_factor * self.scene_size + (torch.rand(3) - 0.5) * 2 * random_strength * self.scene_size
        targets = self.scene_center_over_time
        positions = targets + offset.unsqueeze(0)
        return look_at(positions, targets)

    def orbit(self, radius_factor=2.0, height_factor=0.3, start_angle=-45, end_angle=45, random_strength=0.1):
        target = self.overall_scene_center
        radius = (radius_factor + (torch.rand(1).item() - 0.5) * 2 * random_strength) * self.scene_size
        height = (height_factor + (torch.rand(1).item() - 0.5) * 2 * random_strength) * self.scene_size
        start = torch.deg2rad(torch.tensor(start_angle + (torch.rand(1).item() - 0.5) * 20))
        end = torch.deg2rad(torch.tensor(end_angle + (torch.rand(1).item() - 0.5) * 20))
        angles = torch.linspace(start, end, self.num_frames)
        positions = target.unsqueeze(0).repeat(self.num_frames, 1)
        positions[:, 0] += radius * torch.sin(angles)
        positions[:, 1] += height
        positions[:, 2] += -radius * torch.cos(angles)
        targets = target.unsqueeze(0).repeat(self.num_frames, 1)
        return look_at(positions, targets)


def get_camera_intrinsics(fx=1000, fy=1000, cx=640, cy=360):
    return torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32)


def project_points(points_3d, intrinsics, extrinsics):
    frames, points, _ = points_3d.shape
    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3]
    points_cam = torch.einsum("nij,nkj->nki", rotation.transpose(1, 2), points_3d - translation.unsqueeze(1).expand(-1, points, -1))
    depth = points_cam[..., 2]
    valid_mask = depth < -1e-5
    points_img_homo = torch.einsum("ij,nkj->nki", intrinsics.to(points_3d.device), points_cam)
    points_2d = points_img_homo[..., :2] / depth.unsqueeze(-1)
    return points_2d, depth, valid_mask


def sample_2d_keypoints(motion_3d, scale_range=(1, 1), vid_size=None, fx=1000, fy=1000, cx=640, cy=360):
    keypoints = torch.as_tensor(motion_3d, dtype=torch.float32)
    camera = CameraPathGenerator(keypoints)
    mode = random.choice(["fixed", "dolly_in", "dolly_out", "follow", "orbit"])
    if mode == "fixed":
        extrinsics = camera.fixed()
    elif mode == "dolly_in":
        extrinsics = camera.dolly(mode="in")
    elif mode == "dolly_out":
        extrinsics = camera.dolly(mode="out")
    elif mode == "follow":
        extrinsics = camera.follow()
    else:
        extrinsics = camera.orbit(start_angle=random.randint(-90, -10), end_angle=random.randint(10, 90))
    points_2d, _, valid = project_points(keypoints, get_camera_intrinsics(fx, fy, cx, cy), extrinsics)
    points_2d = points_2d.cpu().numpy().astype(np.float32)
    valid = valid.cpu().numpy().astype(np.float32)
    packed = np.zeros((points_2d.shape[0], points_2d.shape[1], 3), dtype=np.float32)
    packed[:, :, :2] = points_2d
    packed[:, :, 2] = valid
    if vid_size is not None:
        width, height = vid_size
        scale = min(width, height) / 2.0
        packed[:, :, :2] = (packed[:, :, :2] - np.array([width, height], dtype=np.float32) / 2.0) / scale
    return crop_scale(packed, scale_range)[:, :, :2].astype(np.float32)
