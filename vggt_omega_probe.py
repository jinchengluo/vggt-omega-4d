"""Probe VGGT-Omega global and register attention layers on a single sequence."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vggt_omega.models.vggt_omega import VGGTOmega
from vggt_omega.utils.load_fn import (
    _balanced_target_shape,
    _crop_to_supported_aspect_ratio,
    _max_size_target_shape,
    load_and_preprocess_images,
)


def load_aggregator_weights(model: VGGTOmega, ckpt_path: Path) -> None:
    """Load only the aggregator weights from a VGGT-Omega checkpoint.

    The checkpoint is memory-mapped on CPU to reduce peak RAM usage. Heads that
    are disabled on `model` are skipped via non-strict loading.
    """
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unexpected checkpoint format: {type(ckpt)}")

    state = next(
        (ckpt[k] for k in ("model", "state_dict") if k in ckpt and isinstance(ckpt[k], dict)),
        ckpt,
    )
    cleaned = {k.removeprefix("module."): v for k, v in state.items()}
    if not any(k.startswith("aggregator.") for k in cleaned):
        cleaned = {f"aggregator.{k}": v for k, v in cleaned.items()}

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    missing_agg = [k for k in missing if k.startswith("aggregator.")]
    if missing_agg:
        raise RuntimeError(
            f"{len(missing_agg)} aggregator keys missing (e.g. {missing_agg[:5]}). "
            "Check the checkpoint structure."
        )
    print(f"Loaded aggregator weights ({len(unexpected)} head keys ignored).")


def load_aligned_gt_masks(
    gt_dir: Path,
    image_paths: list[Path],
    mode: str,
    resolution: int,
    patch_size: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Load binary dynamic GT masks aligned with the preprocessed frames.

    Any annotation ID > 0 is treated as dynamic. Resizing mirrors `load_fn.py`
    using nearest-neighbor interpolation to preserve discrete mask labels.
    """
    gt_paths = sorted(gt_dir.glob("*.png"))
    if not gt_paths:
        print(f"Warning: no GT masks found in {gt_dir}")
        return None

    shape_fn = _balanced_target_shape if mode == "balanced" else _max_size_target_shape
    masks_px = []
    for p in gt_paths[: len(image_paths)]:
        img = _crop_to_supported_aspect_ratio(Image.open(p))
        w, h = img.size
        th, tw = shape_fn(h / max(w, 1), resolution, patch_size)
        arr = np.array(img.resize((tw, th), Image.Resampling.NEAREST)) > 0
        if arr.ndim == 3:
            arr = arr.any(axis=-1)
        masks_px.append(torch.from_numpy(arr.astype(np.float32)))

    gt_px = torch.stack(masks_px)  # [S, H, W]
    gt_patch = F.avg_pool2d(gt_px.unsqueeze(1), kernel_size=patch_size, stride=patch_size).squeeze(1)
    return gt_px, gt_patch  # [S, H, W], [S, n_h, n_w]


def _compute_window_gram_stats(
    q_p: torch.Tensor,
    k_p: torch.Tensor,
    window_t: torch.Tensor,
    n_h: int,
    n_w: int,
) -> dict[str, torch.Tensor]:
    """Compute raw VGGT4D-style Mean (`S_*`) and Std (`V_*`) Gram stats over a temporal window.

    Matches `dynamic_mask.py`: average over source frames and heads, then take
    mean and std across source tokens (`dim=-1`). Dot products are intentionally
    unscaled (not divided by sqrt(d)).
    """
    num_frames = q_p.shape[0]
    gram_pairs = (
        ("QQ", q_p, q_p),
        ("KK", k_p, k_p),
        ("QK", q_p, k_p),
        ("KQ", k_p, q_p),
    )
    stats: dict[str, list[torch.Tensor]] = {
        f"{stat}_{name}": [] for name, _, _ in gram_pairs for stat in ("S", "V")
    }

    for t in range(num_frames):
        src_ids = t + window_t
        src_ids = src_ids[(src_ids >= 0) & (src_ids < num_frames)]
        if src_ids.numel() == 0:
            src_ids = torch.tensor([t], device=q_p.device)

        for name, ref_p, src_p in gram_pairs:
            mat = torch.matmul(
                ref_p[t : t + 1], src_p[src_ids].transpose(-2, -1)
            ).float().mean(dim=(0, 1))
            stats[f"S_{name}"].append(mat.mean(dim=-1).view(n_h, n_w))
            stats[f"V_{name}"].append(mat.std(dim=-1).view(n_h, n_w))
            del mat

    return {k: torch.stack(v).cpu() for k, v in stats.items()}


@torch.inference_mode()
def probe_scene(
    model: VGGTOmega,
    images_b: torch.Tensor,
    window: tuple[int, ...] = (-6, -4, -2, 2, 4, 6),
    tokens_dir: Path | None = None,
) -> dict:
    """Run one Aggregator forward pass with hooks on all inter-frame blocks.

    Hooks attach to `q_norm` and `k_norm` of all global and register-only blocks
    (plus `patch_embed` when `tokens_dir` is set). Raw Q/K tensors are never
    modified, so model outputs are unchanged.
    """
    agg = model.aggregator
    patch_start = agg.patch_token_start  # 17 (1 cam + 16 reg)
    n_reg = patch_start - 1
    num_frames = images_b.shape[1]
    h_img, w_img = images_b.shape[-2:]
    n_h, n_w = h_img // agg.patch_size, w_img // agg.patch_size
    window_t = torch.tensor(window, device=images_b.device)

    global_indices = [i for i, t in enumerate(agg.inter_frame_attention_types) if t == "global"]
    reg_block_indices = [i for i, t in enumerate(agg.inter_frame_attention_types) if t == "register"]
    print(f"Global layers ({len(global_indices)}): {global_indices}")
    print(f"Register-only layers ({len(reg_block_indices)}): {reg_block_indices}")

    q_buf: dict[int, torch.Tensor] = {}
    cache: dict = {
        "global_indices": global_indices,
        "reg_block_indices": reg_block_indices,
        "patch_grid_hw": (n_h, n_w),
        "img_hw": (h_img, w_img),
        "patch_size": agg.patch_size,
        "n_reg": n_reg,
        "window": window,
        "layer_maps": {},          # Per-layer raw patch->patch Gram stats (QQ/KK/QK/KQ)
        "reg_to_patch_in": {},     # [S, n_h, n_w] mean attention received from all registers
        "reg_to_patch_same": {},   # [S, n_h, n_w] attention from frame t's registers to frame t's patches
        "reg_to_patch_max": {},    # [S, n_h, n_w] max over registers (received)
        "cam_to_patch_in": {},     # [S, n_h, n_w] mean attention received from camera tokens
        "reg_stats": {},           # Register attention mass share to cam/reg/patch
        "reg_block_attn": {},      # [S, S] frame-to-frame attention in register-only blocks
        "reg_block_cam_mass": {},  # Attention mass toward the camera token in register-only blocks
    }

    def save_tokens(idx: int, q_f: torch.Tensor, k_f: torch.Tensor, block_type: str) -> None:
        if tokens_dir is not None:
            torch.save(
                {"q": q_f.cpu(), "k": k_f.cpu(), "type": block_type},
                tokens_dir / f"layer_{idx:02d}.pt",
            )

    def enc_hook(_mod, _inp, out) -> None:
        feat = out["x_norm_patchtokens"] if isinstance(out, dict) else out
        torch.save(feat.detach().to("cpu", torch.bfloat16), tokens_dir / "enc_feat.pt")

    def make_q_hook(idx: int):
        def _hook(_mod, _inp, out) -> None:
            # Cast to bf16 to reduce peak VRAM while keeping the fp32 exponent range.
            q_buf[idx] = out.detach().to(torch.bfloat16)
        return _hook

    def make_global_k_hook(idx: int):
        def _hook(_mod, _inp, out) -> None:
            q = q_buf.pop(idx)[0]                   # [H, S*T, d]
            k = out.detach().to(torch.bfloat16)[0]  # [H, S*T, d]
            n_heads, st, d = q.shape
            t_tot = st // num_frames
            scale = d ** -0.5

            q_f = q.view(n_heads, num_frames, t_tot, d)
            k_f = k.view(n_heads, num_frames, t_tot, d)
            save_tokens(idx, q_f, k_f, "global")

            # 1) Exact camera & register -> all attention in one softmax per frame
            per_reg_mass = torch.zeros(n_reg, 3, dtype=torch.float32)
            reg_in = torch.zeros(num_frames, n_h, n_w, device=q.device, dtype=torch.float32)
            reg_in_max = torch.zeros(num_frames, n_h, n_w, device=q.device, dtype=torch.float32)
            reg_same = torch.zeros(num_frames, n_h, n_w, device=q.device, dtype=torch.float32)
            cam_in = torch.zeros(num_frames, n_h, n_w, device=q.device, dtype=torch.float32)

            k_t_all = k.transpose(-2, -1)  # [H, d, S*T]
            for t in range(num_frames):
                q_s_t = q_f[:, t, :patch_start, :]  # [H, 1 + n_reg, d]
                logits = torch.matmul(q_s_t, k_t_all) * scale
                attn = F.softmax(logits.float(), dim=-1).view(n_heads, patch_start, num_frames, t_tot)

                # Camera token (index 0) -> patches
                cam_in += attn[:, 0, :, patch_start:].mean(dim=0).view(num_frames, n_h, n_w)

                # Register tokens (indices 1..patch_start-1) -> cam / reg / patches
                attn_r = attn[:, 1:]  # [H, n_reg, S, T]
                per_reg_mass[:, 0] += attn_r[..., :1].sum(dim=(-2, -1)).mean(dim=0).cpu()
                per_reg_mass[:, 1] += attn_r[..., 1:patch_start].sum(dim=(-2, -1)).mean(dim=0).cpu()
                per_reg_mass[:, 2] += attn_r[..., patch_start:].sum(dim=(-2, -1)).mean(dim=0).cpu()

                r_mean_h = attn_r[..., patch_start:].mean(dim=0)  # [n_reg, S, n_p]
                mean_hr = r_mean_h.mean(dim=0)                    # [S, n_p]
                reg_in += mean_hr.view(num_frames, n_h, n_w)
                reg_in_max += r_mean_h.amax(dim=0).view(num_frames, n_h, n_w)
                reg_same[t] = mean_hr[t].view(n_h, n_w)

            per_reg_mean = per_reg_mass / num_frames
            cache["reg_stats"][idx] = {
                "cam": per_reg_mean[:, 0].mean().item(),
                "reg": per_reg_mean[:, 1].mean().item(),
                "patch": per_reg_mean[:, 2].mean().item(),
                "per_reg": per_reg_mean,  # [n_reg, 3]
            }
            cache["reg_to_patch_in"][idx] = (reg_in / num_frames).cpu()
            cache["reg_to_patch_max"][idx] = (reg_in_max / num_frames).cpu()
            cache["reg_to_patch_same"][idx] = reg_same.cpu()
            cache["cam_to_patch_in"][idx] = (cam_in / num_frames).cpu()

            # 2) Patch->patch Gram statistics over the VGGT4D temporal window
            q_p = q_f[:, :, patch_start:, :].permute(1, 0, 2, 3)  # [S, H, n_p, d]
            k_p = k_f[:, :, patch_start:, :].permute(1, 0, 2, 3)
            cache["layer_maps"][idx] = _compute_window_gram_stats(q_p, k_p, window_t, n_h, n_w)

            rs = cache["reg_stats"][idx]
            print(
                f"  [global {idx:2d}] reg->cam={rs['cam']:.3f} "
                f"reg->reg={rs['reg']:.3f} reg->patch={rs['patch']:.3f}",
                flush=True,
            )
            del q, k, q_f, k_f, q_p, k_p
        return _hook

    def make_reg_block_k_hook(idx: int):
        def _hook(_mod, _inp, out) -> None:
            q = q_buf.pop(idx)[0]  # [H, S*(1+n_reg), d]
            k = out.detach().to(torch.bfloat16)[0]
            n_heads, st, d = q.shape
            t_reg = st // num_frames
            scale = d ** -0.5
            q_f = q.view(n_heads, num_frames, t_reg, d)
            k_f = k.view(n_heads, num_frames, t_reg, d)
            save_tokens(idx, q_f, k_f, "register")

            k_t_all = k.transpose(-2, -1)
            f2f = torch.zeros(num_frames, num_frames, device=q.device, dtype=torch.float32)
            cam_mass = 0.0
            for t in range(num_frames):
                logits = torch.matmul(q_f[:, t], k_t_all) * scale
                attn = F.softmax(logits.float(), dim=-1).view(n_heads, t_reg, num_frames, t_reg)
                f2f[t] = attn.sum(dim=-1).mean(dim=(0, 1))
                cam_mass += attn[..., :1].sum(dim=(-2, -1)).mean().item()

            cache["reg_block_attn"][idx] = f2f.cpu()
            cache["reg_block_cam_mass"][idx] = cam_mass / num_frames
            print(f"  [register {idx:2d}] cam_mass={cache['reg_block_cam_mass'][idx]:.3f}", flush=True)
            del q, k, q_f, k_f
        return _hook

    handles = []
    if tokens_dir is not None:
        handles.append(agg.patch_embed.register_forward_hook(enc_hook))
    for indices, hook_factory in (
        (global_indices, make_global_k_hook),
        (reg_block_indices, make_reg_block_k_hook),
    ):
        for idx in indices:
            attn = agg.inter_frame_blocks[idx].attn
            handles.append(attn.q_norm.register_forward_hook(make_q_hook(idx)))
            handles.append(attn.k_norm.register_forward_hook(hook_factory(idx)))

    amp_ctx = (
        torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        if images_b.is_cuda
        else nullcontext()
    )
    try:
        with amp_ctx:
            outputs, _ = agg(images_b)
            if tokens_dir is not None:
                torch.save(
                    [o.detach().to("cpu", torch.bfloat16) if o is not None else None for o in outputs],
                    tokens_dir / "agg_outputs.pt",
                )
        del outputs
    finally:
        for h in handles:
            h.remove()

    return cache


class _TeeStream:
    """Duplicate writes to both the original terminal stream and a log file."""

    def __init__(self, stream, log_file) -> None:
        self._stream = stream
        self._log_file = log_file

    def write(self, data: str) -> int:
        self._stream.write(data)
        self._log_file.write(data)
        return len(data)

    def flush(self) -> None:
        self._stream.flush()
        self._log_file.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    @property
    def encoding(self) -> str:
        return getattr(self._stream, "encoding", "utf-8")


@contextmanager
def tee_stdout(log_path: Path):
    """Mirror `sys.stdout` to `log_path` while preserving live terminal output."""
    original = sys.stdout
    with open(log_path, "w", encoding="utf-8", buffering=1) as log_file:
        sys.stdout = _TeeStream(original, log_file)
        try:
            yield
        finally:
            sys.stdout = original


def main() -> None:
    """Parse CLI arguments, run probing on one scene, and save the cache."""
    parser = argparse.ArgumentParser(
        description="Probe VGGT-Omega global and register attention layers on one scene."
    )
    parser.add_argument("--input_dir", type=str, required=True, help="e.g. data/DAVIS-2017/JPEGImages/480p")
    parser.add_argument("--scene", type=str, required=True, help="e.g. car-shadow")
    parser.add_argument("--gt_dir", type=str, default=None, help="e.g. data/DAVIS-2017/Annotations_unsupervised/480p")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to the VGGT-Omega checkpoint (.pt)")
    parser.add_argument("--output_dir", type=str, default="outputs/vggt_omega_probe")
    parser.add_argument("--mode", type=str, default="balanced", choices=["max_size", "balanced"])
    parser.add_argument("--resolution", type=int, default=416)
    parser.add_argument(
        "--cache_tokens",
        action="store_true",
        help="Opt-in: also save raw per-layer Q/K tensors, enc_feat.pt, and agg_outputs.pt",
    )
    args = parser.parse_args()

    scene_dir = Path(args.input_dir) / args.scene
    image_paths = sorted(list(scene_dir.glob("*.jpg")) + list(scene_dir.glob("*.png")))
    if not image_paths:
        raise FileNotFoundError(f"No images found in {scene_dir}")

    out_dir = Path(args.output_dir) / args.scene
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "probe_log.txt"

    with tee_stdout(log_path):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Scene: {args.scene} ({len(image_paths)} frames) | Device: {device}")

        images = load_and_preprocess_images(
            [str(p) for p in image_paths],
            mode=args.mode,
            image_resolution=args.resolution,
            patch_size=16,
        )
        print(f"Preprocessed shape: {tuple(images.shape)} (patches: {images.shape[-2]//16}x{images.shape[-1]//16})")

        model = VGGTOmega(enable_camera=False, enable_depth=False, enable_alignment=False, autocast=True)
        load_aggregator_weights(model, Path(args.ckpt))
        model.eval().to(device)

        tokens_dir = (out_dir / "tokens_qk") if args.cache_tokens else None
        if tokens_dir is not None:
            tokens_dir.mkdir(parents=True, exist_ok=True)

        cache = probe_scene(model, images.unsqueeze(0).to(device), tokens_dir=tokens_dir)
        cache["scene"] = args.scene
        cache["images_uint8"] = (images.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)

        if args.gt_dir is not None:
            gt_res = load_aligned_gt_masks(Path(args.gt_dir) / args.scene, image_paths, args.mode, args.resolution, 16)
            if gt_res is not None:
                cache["gt_px"], cache["gt_patch"] = gt_res

        out_path = out_dir / "vggt_omega_probe_cache.pt"
        torch.save(cache, out_path)
        print(f"Saved probe cache to {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
        print(f"Saved log to {log_path}")


if __name__ == "__main__":
    main()

    """
    ```
    python vggt_omega_probe.py \
        --input_dir data/DAVIS-2017/JPEGImages/480p \
        --scene <scene> \
        --gt_dir data/DAVIS-2017/Annotations_unsupervised/480p \
        --ckpt checkpoints/vggt_omega_1b_416_reproduce.pt \
        --cache_tokens
    ```
    """