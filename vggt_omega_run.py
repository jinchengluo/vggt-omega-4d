"""Run the released VGGT-Omega on a folder of frames and save its cameras and depth maps."""

import argparse
from pathlib import Path

import numpy as np
import torch

from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega4d.inference import list_frames, load_vggt_omega, pick_device, predict


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VGGT-Omega on a folder of frames.")
    parser.add_argument("--images", type=Path, required=True, help="folder of frames, read in name order")
    parser.add_argument("--out", type=Path, required=True, help="output .npz file")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/vggt_omega_1b_416_reproduce.pt"))
    parser.add_argument(
        "--resolution",
        type=int,
        default=416,
        help="resize frames to about RESOLUTION x RESOLUTION pixels in total, keeping their aspect ratio "
        "(multiple of 16; 416 is the resolution of the default checkpoint)",
    )
    parser.add_argument("--stride", type=int, default=1, help="keep one frame every STRIDE frames")
    parser.add_argument("--max_frames", type=int, default=None, help="then keep only the first N frames")
    parser.add_argument("--device", type=str, default="auto", help="auto (cuda if available), cuda, mps or cpu")
    args = parser.parse_args()

    paths = list_frames(args.images, args.stride, args.max_frames)
    device = pick_device(args.device)
    images = load_and_preprocess_images([str(p) for p in paths], image_resolution=args.resolution)
    print(f"{len(paths)} frames resized to {tuple(images.shape[-2:])}, device {device}")

    model = load_vggt_omega(args.ckpt, device)
    outputs = predict(model, images)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        **outputs,
        frame_names=np.array([p.name for p in paths]),
        images=(images.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8),
        checkpoint=np.array(args.ckpt.name),
        resolution=np.array(args.resolution),
        device=np.array(device.type),
        bf16_autocast=np.array(model.autocast),
        torch_version=np.array(torch.__version__),
    )
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
