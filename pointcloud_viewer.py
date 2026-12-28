"""Show depth maps and cameras as one 3D point cloud, all frames fused, in the browser."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import viser
import viser.transforms as vtf

from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map
from vggt_omega4d.pointcloud import select_pixels


def show(data: dict[str, np.ndarray], keep: np.ndarray, pixel_stride: int, port: int) -> viser.ViserServer:
    """Start the viewer with one point cloud and one camera per frame.

    The starting view assumes that the world frame is the first camera, as in VGGT-like
    models, in OpenCV convention: x right, y down, z forward.

    Args:
        data: arrays extrinsic [S, 3, 4] (camera from world), intrinsic [S, 3, 3],
            depth [S, H, W], images [S, H, W, 3] in uint8 and frame_names [S].
        keep: boolean mask [S, H, W] of the pixels to show.
        pixel_stride: stride used to build `keep`, to scale the size of the points.
        port: local port of the web page.

    Returns:
        The running server.
    """
    depth, intrinsic, images = data["depth"], data["intrinsic"], data["images"]
    num_frames, height, width = depth.shape
    points = unproject_depth_map_to_point_map(depth[..., None], data["extrinsic"], intrinsic)
    world_from_camera = closed_form_inverse_se3(data["extrinsic"])
    frame_colors = (matplotlib.colormaps["turbo"](np.linspace(0.1, 0.95, num_frames))[:, :3] * 255).astype(np.uint8)
    scene_depth = float(np.median(depth[keep]))
    # At this size, neighboring points of the same frame just touch at the median depth.
    point_size = pixel_stride * scene_depth / float(intrinsic[0, 0, 0])

    server = viser.ViserServer(host="localhost", port=port)
    server.scene.set_up_direction("-y")
    server.initial_camera.position = (0.0, -0.3 * scene_depth, -0.5 * scene_depth)
    server.initial_camera.look_at = (0.0, 0.0, scene_depth)

    clouds = []
    for i, name in enumerate(data["frame_names"]):
        clouds.append(
            server.scene.add_point_cloud(
                f"/points/{name}", points[i][keep[i]], images[i][keep[i]], point_size=point_size, precision="float32"
            )
        )
        server.scene.add_camera_frustum(
            f"/cameras/{name}",
            fov=2 * np.arctan(height / (2 * intrinsic[i, 1, 1])),
            aspect=width / height,
            scale=0.05 * scene_depth,
            thickness=2,
            thickness_units="screen",
            color=frame_colors[i],
            wxyz=vtf.SO3.from_matrix(world_from_camera[i, :3, :3]).wxyz,
            position=world_from_camera[i, :3, 3],
        )

    color_per_frame = server.gui.add_checkbox("One color per frame", initial_value=False)

    @color_per_frame.on_update
    def _(_) -> None:
        for i, cloud in enumerate(clouds):
            rgb = images[i][keep[i]]
            cloud.colors = np.broadcast_to(frame_colors[i], rgb.shape) if color_per_frame.value else rgb

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Show depth maps and cameras as a fused 3D point cloud.")
    parser.add_argument("--npz", type=Path, required=True, help="images, depths and cameras, e.g. by vggt_omega_run.py")
    parser.add_argument("--conf_percentile", type=float, default=20, help="least confident pixels to drop, in percent")
    parser.add_argument("--pixel_stride", type=int, default=1, help="keep one pixel every N along each image axis")
    parser.add_argument("--port", type=int, default=8080, help="local port of the web page")
    args = parser.parse_args()

    with np.load(args.npz) as npz:
        data = {key: npz[key] for key in npz.files}
    keep = select_pixels(data["depth_conf"], args.conf_percentile, args.pixel_stride)
    print(f"{keep.sum():,} points from {len(keep)} frames")

    server = show(data, keep, args.pixel_stride, args.port)
    print("Press Ctrl+C to stop")
    server.sleep_forever()


if __name__ == "__main__":
    main()
