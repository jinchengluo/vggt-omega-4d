"""Helpers to run a VGGT-like model on a sequence of frames."""

from pathlib import Path

import numpy as np
import torch

from vggt_omega import VGGTOmega
from vggt_omega.utils.pose_enc import encoding_to_camera

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def pick_device(name: str = "auto") -> torch.device:
    """Return the device to run on.

    Args:
        name: "auto", "cuda", "mps" or "cpu". "auto" picks an NVIDIA GPU if there is one,
            otherwise the CPU.

    Returns:
        The selected device.
    """
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def list_frames(folder: Path, stride: int = 1, max_frames: int | None = None) -> list[Path]:
    """List the frames of a folder in name order.

    The order matters: VGGT-like models use the first frame as the reference camera,
    whose coordinate system defines the world frame.

    Args:
        folder: folder containing .jpg, .jpeg or .png frames.
        stride: keep one frame every `stride` frames.
        max_frames: if given, keep only the first `max_frames` frames after striding.

    Returns:
        The selected frame paths.

    Raises:
        FileNotFoundError: if no frame is selected.
    """
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    paths = paths[::stride]
    if max_frames is not None:
        paths = paths[:max_frames]
    if not paths:
        raise FileNotFoundError(f"No frames found in {folder}")
    return paths


def load_vggt_omega(ckpt: Path, device: torch.device) -> VGGTOmega:
    """Build VGGT-Omega with its camera and depth heads and load released weights.

    As in the official code, the backbone runs in bf16 on NVIDIA GPUs. On any other
    device the whole model runs in float32.

    Args:
        ckpt: released checkpoint, e.g. checkpoints/vggt_omega_1b_416_reproduce.pt.
        device: device to move the model to.

    Returns:
        The model in eval mode on `device`.
    """
    model = VGGTOmega(autocast=device.type == "cuda")
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return model.eval().to(device)


@torch.inference_mode()
def predict(model: torch.nn.Module, images: torch.Tensor) -> dict[str, np.ndarray]:
    """Run one forward pass over all frames and decode the cameras.

    Args:
        model: VGGT-Omega, or any model that returns the same `pose_enc`, `depth` and
            `depth_conf`, such as VGGT.
        images: float tensor [S, 3, H, W] in [0, 1], H and W multiples of the patch size
            (16 for VGGT-Omega, 14 for VGGT).

    Returns:
        Float32 arrays, one entry per frame:
            extrinsic [S, 3, 4]: camera-from-world matrices [R | t], OpenCV convention.
            intrinsic [S, 3, 3]: pinhole intrinsics, in pixels of the resized frames.
            depth [S, H, W]: depth along the optical axis, in the model's arbitrary scale.
            depth_conf [S, H, W]: confidence of each depth value.
    """
    device = next(model.parameters()).device
    predictions = model(images.to(device))
    extrinsic, intrinsic = encoding_to_camera(predictions["pose_enc"], images.shape[-2:])
    outputs = {
        "extrinsic": extrinsic[0],
        "intrinsic": intrinsic[0],
        "depth": predictions["depth"][0, ..., 0],
        "depth_conf": predictions["depth_conf"][0],
    }
    return {key: value.float().cpu().numpy() for key, value in outputs.items()}
