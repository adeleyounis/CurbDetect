"""
Stage 1 - which points: load one photo's LiDAR points and project them into the image.

    fr = load_frame(root, seq, split, cam_id, frame)

returns a dict with the static cloud, the visible points (u, v, z, idx), the camera and the image path.
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter

from dataset import data_loader

# defaults (same values as the notebook)
DEFAULT_SEQ = "2013_05_28_drive_0000_sync"
DEFAULT_SPLIT = "train"
ROAD_ID = 7
SIDEWALK_ID = 8


def camera_side(point_xyz, world_to_camera):
    camera_x = np.asarray(point_xyz) @ world_to_camera[0, :3] + world_to_camera[0, 3]
    return "left" if camera_x < 0 else "right"


def visible_mask(u, v, z, W, H, k=5, tol=0.7):
    """Keep points that are not hidden behind a closer point (z-buffer with a k x k min filter)."""
    depth = np.full((H, W), np.inf)
    u_i, v_i = u.astype(int), v.astype(int)
    order = np.argsort(-z)
    depth[v_i[order], u_i[order]] = z[order]
    local_min = minimum_filter(depth, size=k)
    return z <= local_min[v_i, u_i] + tol


def load_frame(root, seq=DEFAULT_SEQ, split=DEFAULT_SPLIT, cam_id=0, frame=250):
    """Load the static cloud, pose, calibration and image path for one frame, and project.

    Returns a dict with the cloud, the visible points (u, v, z, idx), the camera and the image path.
    """
    root = Path(root)
    proj_matrix, W, H = data_loader.load_perspective_calibration(root, cam_id)
    poses = data_loader.load_cam0_to_world(root, seq)
    if frame not in poses:
        raise KeyError(f"frame {frame} has no pose in cam0_to_world.txt")
    cam_to_world = poses[frame]
    chunks = data_loader.list_static_chunks(root, split, seq)
    cloud = data_loader.load_cloud_for_frame(chunks, frame)
    u, v, z, idx = data_loader.project(cloud["xyz"], cam_to_world, proj_matrix, W, H)
    vis = visible_mask(u, v, z, W, H)
    return dict(cloud=cloud, u=u[vis], v=v[vis], z=z[vis], idx=idx[vis],
                cam_to_world=cam_to_world, proj_matrix=proj_matrix.astype(float), W=W, H=H,
                img_path=data_loader.get_img_path(root, seq, cam_id, frame),
                frame=frame, seq=seq, cam_id=cam_id)
