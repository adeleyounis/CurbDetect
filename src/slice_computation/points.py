"""
Stage 1 - which points: everything about the LiDAR points of one photo.

    pts = load_photo_points(root, frame=384)

returns a dict:
    cloud        the static-map point cloud dict (xyz, semantic, ...) of every chunk covering the frame
    idx          indices (into cloud) of the points visible in the photo
    u, v, depth  their pixel position and distance in front of the camera, same order as idx
    cam_to_world, proj_matrix, W, H, img_path, frame, seq, cam_id

Later: choosing chunks / using map points instead of only the visible ones happens here.
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter

import data_loader

ROAD_ID = 7
SIDEWALK_ID = 8
DEFAULT_SEQ = "2013_05_28_drive_0000_sync"
DEFAULT_SPLIT = "train"


def visible_mask(u, v, depth, W, H, k=5, tol=0.7):
    """Keep points not hidden behind a closer point: a z-buffer with a k x k minimum filter;
    a point is visible if it is within `tol` m of the nearest depth around its pixel."""
    zbuf = np.full((H, W), np.inf)
    u_i, v_i = u.astype(int), v.astype(int)
    order = np.argsort(-depth)                    # far to near: the nearest point is written last
    zbuf[v_i[order], u_i[order]] = depth[order]
    return depth <= minimum_filter(zbuf, size=k)[v_i, u_i] + tol


def load_photo_points(root, seq=DEFAULT_SEQ, split=DEFAULT_SPLIT, cam_id=0, frame=250, cloud=None):
    """Load and project the points for one photo. `cloud` overrides the chunks (e.g. for tests)."""
    root = Path(root)
    proj_matrix, W, H = data_loader.load_perspective_calibration(root, cam_id)
    poses = data_loader.load_cam0_to_world(root, seq)
    if frame not in poses:
        raise KeyError(f"frame {frame} has no pose in cam0_to_world.txt")
    cam_to_world = poses[frame]
    if cloud is None:
        chunks = data_loader.list_static_chunks(root, split, seq)
        cloud = data_loader.load_cloud_for_frame(chunks, frame)
    proj_matrix = np.asarray(proj_matrix, float)
    u, v, depth, idx = data_loader.project(cloud["xyz"], cam_to_world, proj_matrix, W, H)
    vis = visible_mask(u, v, depth, W, H)
    return dict(cloud=cloud, idx=idx[vis], u=u[vis], v=v[vis], depth=depth[vis],
                cam_to_world=np.asarray(cam_to_world, float), proj_matrix=proj_matrix, W=W, H=H,
                img_path=data_loader.get_img_path(root, seq, cam_id, frame),
                frame=frame, seq=seq, cam_id=cam_id)


def to_image(xyz, cam_to_world, proj_matrix):
    """World XYZ -> pixel (u, v); NaN for points behind the camera."""
    world_to_cam = np.linalg.inv(np.asarray(cam_to_world, float))
    P = np.asarray(proj_matrix, float)
    pc = np.asarray(xyz, float) @ world_to_cam[:3, :3].T + world_to_cam[:3, 3]
    uvw = pc @ P[:, :3].T + P[:, 3]
    uv = np.full((len(pc), 2), np.nan)
    ok = uvw[:, 2] > 0
    uv[ok] = uvw[ok, :2] / uvw[ok, 2:3]
    return uv
