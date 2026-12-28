"""Helpers to select and render the 3D points of a reconstructed sequence."""

import numpy as np
import torch


def select_pixels(depth_conf: np.ndarray, conf_percentile: float, pixel_stride: int = 1) -> np.ndarray:
    """Choose which pixels become 3D points.

    Args:
        depth_conf: confidence of each depth value, [S, H, W].
        conf_percentile: percentage of pixels to drop, least confident first, over all frames.
        pixel_stride: keep one pixel every `pixel_stride` pixels along each image axis.

    Returns:
        Boolean mask [S, H, W], True for the pixels to keep.
    """
    keep = np.zeros(depth_conf.shape, dtype=bool)
    keep[:, ::pixel_stride, ::pixel_stride] = True
    return keep & (depth_conf >= np.percentile(depth_conf, conf_percentile))


def render_points(
    points: torch.Tensor,
    colors: torch.Tensor,
    extrinsic: torch.Tensor,
    intrinsic: torch.Tensor,
    height: int,
    width: int,
    point_size: int,
) -> np.ndarray:
    """Draw a point cloud seen from one camera, on a white background.

    Each point covers a square of pixels, and the closest point wins where several overlap.

    Args:
        points: world coordinates, float [N, 3].
        colors: RGB colors, uint8 [N, 3].
        extrinsic: camera-from-world matrix [3, 4], OpenCV convention.
        intrinsic: pinhole intrinsics [3, 3], in pixels of the rendered image.
        height: height of the rendered image.
        width: width of the rendered image.
        point_size: side of the square drawn for each point, in pixels.

    Returns:
        RGB image, uint8 [height, width, 3].
    """
    camera_points = points @ extrinsic[:, :3].T + extrinsic[:, 3]
    in_front = camera_points[:, 2] > 1e-6
    camera_points, colors = camera_points[in_front], colors[in_front]
    depth = camera_points[:, 2]
    projected = camera_points @ intrinsic.T
    corner = torch.floor(projected[:, :2] / depth[:, None] - (point_size - 1) / 2).long()

    pixels, sources = [], []
    for dy in range(point_size):
        for dx in range(point_size):
            u, v = corner[:, 0] + dx, corner[:, 1] + dy
            inside = torch.nonzero((u >= 0) & (u < width) & (v >= 0) & (v < height))[:, 0]
            pixels.append(v[inside] * width + u[inside])
            sources.append(inside)
    pixels, sources = torch.cat(pixels), torch.cat(sources)

    nearest = torch.full((height * width,), torch.inf).scatter_reduce(0, pixels, depth[sources], "amin")
    visible = depth[sources] == nearest[pixels]
    # When points are exactly at the same depth, always keep the last one, so that every run gives the same image.
    winner = torch.full((height * width,), -1).scatter_reduce(0, pixels[visible], sources[visible], "amax")
    image = torch.full((height * width, 3), 255, dtype=torch.uint8)
    image[winner >= 0] = colors[winner[winner >= 0]]
    return image.reshape(height, width, 3).numpy()
