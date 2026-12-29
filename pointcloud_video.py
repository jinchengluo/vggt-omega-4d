"""Render a video of a point cloud over time, with or without masks of the moving objects."""

import argparse
import subprocess
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import viser.transforms as vtf

from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt_omega4d.pointcloud import render_points, select_pixels


def load_masks(folder: Path, frame_names: list[str], height: int, width: int) -> np.ndarray:
    """Load the masks of the moving objects, resized to the size of the depth maps.

    Args:
        folder: folder with one .png mask per frame, named like the frame, nonzero on the moving objects.
        frame_names: file name of each frame.
        height: height of the depth maps.
        width: width of the depth maps.

    Returns:
        Boolean masks [S, height, width].

    Raises:
        FileNotFoundError: if a frame has no mask.
    """
    masks = []
    for name in frame_names:
        path = folder / f"{Path(name).stem}.png"
        if not path.exists():
            raise FileNotFoundError(f"No mask found at {path}")
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        masks.append(cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 0)
    return np.stack(masks)


def camera_pyramids(extrinsic: np.ndarray, intrinsic: np.ndarray, height: int, width: int, size: float) -> np.ndarray:
    """Place a small pyramid at each camera, to draw it in the video.

    Args:
        extrinsic: camera-from-world matrices [S, 3, 4], OpenCV convention.
        intrinsic: pinhole intrinsics [S, 3, 3].
        height: image height in pixels.
        width: image width in pixels.
        size: distance from the camera center to the base of the pyramid.

    Returns:
        World coordinates [S, 5, 3]: the camera center, then the 4 corners of the base.
    """
    image_corners = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]])
    base = size * np.einsum("sij,kj->ski", np.linalg.inv(intrinsic), image_corners)
    in_camera = np.concatenate([np.zeros((len(base), 1, 3)), base], axis=1)
    return np.einsum("sji,skj->ski", extrinsic[:, :, :3], in_camera - extrinsic[:, None, :, 3])


def follow_cameras(extrinsic: np.ndarray, target_depth: np.ndarray, back: float) -> np.ndarray:
    """Place a virtual camera behind and slightly above each camera, looking at the same point.

    Args:
        extrinsic: camera-from-world matrices [S, 3, 4], OpenCV convention.
        target_depth: depth [S] of the point each camera looks at, on its optical axis.
        back: distance behind the cameras. The virtual cameras are raised by a quarter of it.

    Returns:
        Camera-from-world matrices [S, 3, 4] of the virtual cameras.
    """
    up = 0.25 * back
    moved = extrinsic.copy()
    moved[:, :, 3] += np.array([0, up, back])
    tilt = vtf.SO3.from_x_radians(np.arctan(up / (back + target_depth))).as_matrix()
    return (tilt @ moved).astype(np.float32)


def draw_pyramid(
    image: np.ndarray, pyramid: np.ndarray, extrinsic: np.ndarray, intrinsic: np.ndarray, color: list[int]
) -> None:
    """Draw the edges of a camera pyramid on an image, in place, unless it is partly behind the view.

    Args:
        image: RGB image, uint8 [H, W, 3].
        pyramid: world coordinates [5, 3], from `camera_pyramids`.
        extrinsic: camera-from-world matrix [3, 4] of the view.
        intrinsic: pinhole intrinsics [3, 3] of the view.
        color: RGB color of the edges.
    """
    projected = (pyramid @ extrinsic[:, :3].T + extrinsic[:, 3]) @ intrinsic.T
    if projected[:, 2].min() <= 1e-6:
        return
    pixels = (projected[:, :2] / projected[:, 2:]).round().clip(-10000, 10000).astype(int).tolist()
    for a, b in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]:
        cv2.line(image, pixels[a], pixels[b], color, 1, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a video of a point cloud over time.")
    parser.add_argument("--npz", type=Path, required=True, help="images, depths and cameras, e.g. by vggt_omega_run.py")
    parser.add_argument("--out", type=Path, required=True, help="output .mp4 file")
    parser.add_argument(
        "--masks",
        type=Path,
        default=None,
        help="folder of masks of the moving objects. If given, the background of all frames is always shown and each "
        "moving object only at its own time. Otherwise, the points of each frame are added one frame after the other",
    )
    parser.add_argument(
        "--mask_margin", type=int, default=3, help="pixels around the masks removed from the background"
    )
    parser.add_argument("--conf_percentile", type=float, default=20, help="least confident pixels to drop, in percent")
    parser.add_argument(
        "--background_percentile",
        type=float,
        default=50,
        help="same as --conf_percentile, for the background of --masks",
    )
    parser.add_argument("--border", type=int, default=0, help="pixels to drop along the image border, e.g. a black bar")
    parser.add_argument("--back", type=float, default=0.5, help="distance behind the camera, in median scene depths")
    parser.add_argument("--fps", type=float, default=8, help="frames per second")
    args = parser.parse_args()

    with np.load(args.npz) as npz:
        data = {key: npz[key] for key in npz.files}
    depth, extrinsic, intrinsic, images = data["depth"], data["extrinsic"], data["intrinsic"], data["images"]
    num_frames, height, width = depth.shape
    keep = select_pixels(data["depth_conf"], args.conf_percentile)
    keep &= np.pad(np.ones((height - 2 * args.border, width - 2 * args.border), dtype=bool), args.border)
    scene_depth = float(np.median(depth[keep]))
    points = unproject_depth_map_to_point_map(depth[..., None], extrinsic, intrinsic)
    moving = np.zeros_like(keep)
    keep_background = keep
    if args.masks is not None:
        moving = load_masks(args.masks, data["frame_names"], height, width)
        keep_background = keep & select_pixels(data["depth_conf"], args.background_percentile)
    # Depth is unreliable at the edge of the objects, so a margin around them is left out of the background.
    kernel = np.ones((2 * args.mask_margin + 1, 2 * args.mask_margin + 1), dtype=np.uint8)
    near_moving = np.stack([cv2.dilate(mask.astype(np.uint8), kernel) > 0 for mask in moving])
    keep_background = keep_background & ~near_moving
    background = [torch.from_numpy(p[k]).float() for p, k in zip(points, keep_background)]
    background_colors = [torch.from_numpy(image[k]) for image, k in zip(images, keep_background)]
    objects = [torch.from_numpy(p[k]).float() for p, k in zip(points, keep & moving)]
    object_colors = [torch.from_numpy(image[k]) for image, k in zip(images, keep & moving)]
    pyramids = camera_pyramids(extrinsic, intrinsic, height, width, 0.1 * scene_depth)
    pyramid_colors = (matplotlib.colormaps["turbo"](np.linspace(0.1, 0.95, num_frames))[:, :3] * 255).astype(int)

    view_extrinsic = follow_cameras(extrinsic, np.median(depth, axis=(1, 2)), args.back * scene_depth)
    view_intrinsic = intrinsic * np.array([[2], [2], [1]], dtype=np.float32)
    height, width = 2 * height, 2 * width

    args.out.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"]
    command += ["-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(args.out)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for t in range(num_frames):
            num_shown = t + 1 if args.masks is None else num_frames
            image = render_points(
                torch.cat([*background[:num_shown], objects[t]]),
                torch.cat([*background_colors[:num_shown], object_colors[t]]),
                torch.from_numpy(view_extrinsic[t]),
                torch.from_numpy(view_intrinsic[t]),
                height,
                width,
                point_size=2,
            )
            for pyramid, color in zip(pyramids[: t + 1], pyramid_colors):
                draw_pyramid(image, pyramid, view_extrinsic[t], view_intrinsic[t], color.tolist())
            encoder.stdin.write(image.tobytes())
    if encoder.returncode != 0:
        raise RuntimeError("ffmpeg failed to write the video")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
