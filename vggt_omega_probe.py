import argparse
from pathlib import Path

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
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True, mmap=True)
    if isinstance(ckpt, dict):
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            state = ckpt["model"]
        elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            state = ckpt["state_dict"]
        else:
            state = ckpt
    else:
        raise ValueError(f"Format de checkpoint inattendu: {type(ckpt)}")

    cleaned = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        cleaned[k] = v

    if not any(k.startswith("aggregator.") for k in cleaned):
        cleaned = {f"aggregator.{k}": v for k, v in cleaned.items()}

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    missing_agg = [k for k in missing if k.startswith("aggregator.")]
    if missing_agg:
        raise RuntimeError(
            f"{len(missing_agg)} clés aggregator manquantes (ex: {missing_agg[:5]}). "
            "Vérifie la structure du checkpoint."
        )
    print(f"Poids aggregator chargés ({len(unexpected)} clés têtes ignorées).")


def load_aligned_gt_masks(
    gt_dir: Path,
    image_paths: list[Path],
    mode: str,
    resolution: int,
    patch_size: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    gt_paths = sorted(gt_dir.glob("*.png"))
    if len(gt_paths) == 0:
        print(f"Attention: aucun masque GT trouvé dans {gt_dir}")
        return None

    n = min(len(gt_paths), len(image_paths))
    masks_px = []
    for p in gt_paths[:n]:
        img = _crop_to_supported_aspect_ratio(Image.open(p))
        w, h = img.size
        ar = h / max(w, 1)
        if mode == "balanced":
            th, tw = _balanced_target_shape(ar, resolution, patch_size)
        else:
            th, tw = _max_size_target_shape(ar, resolution, patch_size)
        arr = (np.array(img.resize((tw, th), Image.Resampling.NEAREST)) > 0).astype(np.float32)
        if arr.ndim == 3:
            arr = arr.any(axis=-1).astype(np.float32)
        masks_px.append(torch.from_numpy(arr))

    gt_px = torch.stack(masks_px)  # [S, H, W]
    gt_patch = F.avg_pool2d(gt_px.unsqueeze(1), kernel_size=patch_size, stride=patch_size).squeeze(1)
    return gt_px, gt_patch  # [S, H, W], [S, n_h, n_w]


@torch.inference_mode()
def probe_scene(
    model: VGGTOmega,
    images_b: torch.Tensor,
    window: tuple[int, ...] = (-6, -4, -2, 2, 4, 6),
    tokens_dir: Path | None = None,
) -> dict:
    """
    Exécute une passe Aggregator avec hooks sur les 19 couches globales
    et les 5 couches register-only.
    images_b: [1, S, 3, H, W] en float32 dans [0, 1].
    """
    agg = model.aggregator
    patch_start = agg.patch_token_start  # 17 (1 cam + 16 reg)
    n_reg = patch_start - 1
    num_frames = images_b.shape[1]
    h_img, w_img = images_b.shape[-2:]
    n_h, n_w = h_img // agg.patch_size, w_img // agg.patch_size
    n_p = n_h * n_w
    window_t = torch.tensor(window, device=images_b.device)

    global_indices = [i for i, t in enumerate(agg.inter_frame_attention_types) if t == "global"]
    reg_block_indices = [i for i, t in enumerate(agg.inter_frame_attention_types) if t == "register"]
    print(f"Couches globales ({len(global_indices)}): {global_indices}")
    print(f"Couches register-only ({len(reg_block_indices)}): {reg_block_indices}")

    q_buf: dict[int, torch.Tensor] = {}
    cache = {
        "global_indices": global_indices,
        "reg_block_indices": reg_block_indices,
        "patch_grid_hw": (n_h, n_w),
        "img_hw": (h_img, w_img),
        "patch_size": agg.patch_size,
        "n_reg": n_reg,
        "window": window,
        "layer_maps": {},         # Gram stats patch->patch par couche globale
        "reg_to_patch_in": {},    # [S, n_h, n_w] attention reçue par patch depuis tous les registres
        "reg_to_patch_same": {},  # [S, n_h, n_w] registres de t -> patches de t
        "reg_to_patch_max": {},   # [S, n_h, n_w] max sur les 16 registres (reçue)
        "cam_to_patch_in": {},    # [S, n_h, n_w] attention reçue par patch depuis les cam tokens
        "reg_stats": {},          # part de masse d'attention des registres vers cam/reg/patch
        "reg_block_attn": {},     # [S, S] attention frame-à-frame dans les 5 blocs register-only
        "reg_block_cam_mass": {}, # part de masse vers le camera token dans les 5 blocs register-only
    }

    def enc_hook(_mod, _inp, out):
        if tokens_dir is not None:
            feat = out["x_norm_patchtokens"] if isinstance(out, dict) else out
            torch.save(
                feat.detach().to("cpu", torch.bfloat16),
                tokens_dir / "enc_feat.pt",
            )

    def make_q_hook(idx: int):
        def _hook(_mod, _inp, out):
            # Cast en bf16 pour limiter le pic VRAM (même plage d'exposants que fp32)
            q_buf[idx] = out.detach().to(torch.bfloat16)
        return _hook

    def make_global_k_hook(idx: int):
        def _hook(_mod, _inp, out):
            q = q_buf.pop(idx)[0]                      # [H, S*T, d]
            k = out.detach().to(torch.bfloat16)[0]     # [H, S*T, d]
            n_heads, st, d = q.shape
            t_tot = st // num_frames
            scale = d ** -0.5

            q_f = q.view(n_heads, num_frames, t_tot, d)
            k_f = k.view(n_heads, num_frames, t_tot, d)

            if tokens_dir is not None:
                torch.save(
                    {"q": q_f.cpu(), "k": k_f.cpu(), "type": "global"},
                    tokens_dir / f"layer_{idx:02d}.pt",
                )

            # 1) Attention exacte register->all et camera->all (vrai softmax sur S*T)
            mass_cam = mass_reg = mass_patch = 0.0
            per_reg_mass = torch.zeros(n_reg, 3, dtype=torch.float32)
            reg_in = torch.zeros(num_frames, n_h, n_w, device=q.device, dtype=torch.float32)
            reg_in_max = torch.zeros(num_frames, n_h, n_w, device=q.device, dtype=torch.float32)
            reg_same = torch.zeros(num_frames, n_h, n_w, device=q.device, dtype=torch.float32)
            cam_in = torch.zeros(num_frames, n_h, n_w, device=q.device, dtype=torch.float32)

            k_t_all = k.transpose(-2, -1)  # [H, d, S*T]
            for t in range(num_frames):
                q_r_t = q_f[:, t, 1:patch_start, :]  # [H, n_reg, d]
                logits = torch.matmul(q_r_t, k_t_all) * scale
                attn = F.softmax(logits.float(), dim=-1).view(n_heads, n_reg, num_frames, t_tot)

                m_cam = attn[..., :1].sum(dim=(-2, -1)).mean(dim=0)               # [n_reg]
                m_reg = attn[..., 1:patch_start].sum(dim=(-2, -1)).mean(dim=0)    # [n_reg]
                m_pat = attn[..., patch_start:].sum(dim=(-2, -1)).mean(dim=0)     # [n_reg]
                mass_cam += m_cam.mean().item()
                mass_reg += m_reg.mean().item()
                mass_patch += m_pat.mean().item()
                per_reg_mass[:, 0] += m_cam.cpu()
                per_reg_mass[:, 1] += m_reg.cpu()
                per_reg_mass[:, 2] += m_pat.cpu()

                attn_p = attn[..., patch_start:]  # [H, n_reg, S, n_p]
                mean_hr = attn_p.mean(dim=(0, 1))           # [S, n_p]
                max_r = attn_p.mean(dim=0).amax(dim=0)      # [S, n_p]
                reg_in += mean_hr.view(num_frames, n_h, n_w)
                reg_in_max += max_r.view(num_frames, n_h, n_w)
                reg_same[t] = mean_hr[t].view(n_h, n_w)

                q_c_t = q_f[:, t, 0:1, :]  # [H, 1, d]
                c_logits = torch.matmul(q_c_t, k_t_all) * scale
                c_attn = F.softmax(c_logits.float(), dim=-1).view(n_heads, num_frames, t_tot)
                cam_in += c_attn[..., patch_start:].mean(dim=0).view(num_frames, n_h, n_w)

            cache["reg_stats"][idx] = {
                "cam": mass_cam / num_frames,
                "reg": mass_reg / num_frames,
                "patch": mass_patch / num_frames,
                "per_reg": (per_reg_mass / num_frames),  # [n_reg, 3]
            }
            cache["reg_to_patch_in"][idx] = (reg_in / num_frames).cpu()
            cache["reg_to_patch_max"][idx] = (reg_in_max / num_frames).cpu()
            cache["reg_to_patch_same"][idx] = reg_same.cpu()
            cache["cam_to_patch_in"][idx] = (cam_in / num_frames).cpu()

            # 2) Statistiques de Gram patch->patch sur la fenêtre VGGT4D
            # Fidèle à dynamic_mask.py: mean(heads, src) puis mean / std sur dim=-1 (tokens source)
            q_p = q_f[:, :, patch_start:, :].permute(1, 0, 2, 3)  # [S, H, n_p, d]
            k_p = k_f[:, :, patch_start:, :].permute(1, 0, 2, 3)

            s_qq, v_qq, s_kk, v_kk, s_qk, v_qk = [], [], [], [], [], []
            for t in range(num_frames):
                src_ids = t + window_t
                src_ids = src_ids[(src_ids >= 0) & (src_ids < num_frames)]
                if src_ids.numel() == 0:
                    src_ids = torch.tensor([t], device=q.device)

                q_ref = q_p[t : t + 1]
                k_ref = k_p[t : t + 1]
                q_src_t = q_p[src_ids].transpose(-2, -1)
                k_src_t = k_p[src_ids].transpose(-2, -1)

                m_qq = torch.matmul(q_ref, q_src_t).float().mean(dim=(0, 1))
                s_qq.append(m_qq.mean(dim=-1).view(n_h, n_w))
                v_qq.append(m_qq.std(dim=-1).view(n_h, n_w))
                del m_qq

                m_kk = torch.matmul(k_ref, k_src_t).float().mean(dim=(0, 1))
                s_kk.append(m_kk.mean(dim=-1).view(n_h, n_w))
                v_kk.append(m_kk.std(dim=-1).view(n_h, n_w))
                del m_kk

                m_qk = torch.matmul(q_ref, k_src_t).float().mean(dim=(0, 1))
                s_qk.append(m_qk.mean(dim=-1).view(n_h, n_w))
                v_qk.append(m_qk.std(dim=-1).view(n_h, n_w))
                del m_qk

            cache["layer_maps"][idx] = {
                "S_QQ": torch.stack(s_qq).cpu(),
                "V_QQ": torch.stack(v_qq).cpu(),
                "S_KK": torch.stack(s_kk).cpu(),
                "V_KK": torch.stack(v_kk).cpu(),
                "S_QK": torch.stack(s_qk).cpu(),
                "V_QK": torch.stack(v_qk).cpu(),
            }
            print(f"  [global {idx:2d}] reg->cam={cache['reg_stats'][idx]['cam']:.3f} "
                  f"reg->reg={cache['reg_stats'][idx]['reg']:.3f} "
                  f"reg->patch={cache['reg_stats'][idx]['patch']:.3f}", flush=True)
            del q, k, q_f, k_f, q_p, k_p
        return _hook

    def make_reg_block_k_hook(idx: int):
        def _hook(_mod, _inp, out):
            q = q_buf.pop(idx)[0]                      # [H, S*(1+n_reg), d]
            k = out.detach().to(torch.bfloat16)[0]
            n_heads, st, d = q.shape
            t_reg = st // num_frames
            scale = d ** -0.5
            q_f = q.view(n_heads, num_frames, t_reg, d)
            k_f = k.view(n_heads, num_frames, t_reg, d)
            if tokens_dir is not None:
                torch.save(
                    {"q": q_f.cpu(), "k": k_f.cpu(), "type": "register"},
                    tokens_dir / f"layer_{idx:02d}.pt",
                )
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
            del q, k, q_f
        return _hook

    handles = []
    if tokens_dir is not None:
        handles.append(agg.patch_embed.register_forward_hook(enc_hook))
    for idx in global_indices:
        attn = agg.inter_frame_blocks[idx].attn
        handles.append(attn.q_norm.register_forward_hook(make_q_hook(idx)))
        handles.append(attn.k_norm.register_forward_hook(make_global_k_hook(idx)))
    for idx in reg_block_indices:
        attn = agg.inter_frame_blocks[idx].attn
        handles.append(attn.q_norm.register_forward_hook(make_q_hook(idx)))
        handles.append(attn.k_norm.register_forward_hook(make_reg_block_k_hook(idx)))

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    try:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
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


def main():
    parser = argparse.ArgumentParser(description="Probe VGGT-Omega global & register attention layers on one scene")
    parser.add_argument("--input_dir", type=str, required=True, help="ex: data/DAVIS-2017/JPEGImages/480p")
    parser.add_argument("--scene", type=str, required=True, help="ex: car-shadow")
    parser.add_argument("--gt_dir", type=str, default=None, help="ex: data/DAVIS-2017/Annotations_unsupervised/480p")
    parser.add_argument("--ckpt", type=str, required=True, help="Chemin vers le checkpoint VGGT-Omega (.pt)")
    parser.add_argument("--output_dir", type=str, default="outputs/vggt_omega_probe")
    parser.add_argument("--mode", type=str, default="max_size", choices=["max_size", "balanced"])
    parser.add_argument("--resolution", type=int, default=416)
    parser.add_argument(
        "--no_cache_tokens",
        action="store_true",
        help="Désactive la sauvegarde des tokens Q/K complets et enc_feat",
    )
    args = parser.parse_args()

    scene_dir = Path(args.input_dir) / args.scene
    image_paths = sorted(list(scene_dir.glob("*.jpg")) + list(scene_dir.glob("*.png")))
    if not image_paths:
        raise FileNotFoundError(f"Aucune image trouvée dans {scene_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Scène: {args.scene} ({len(image_paths)} images) | Device: {device}")

    images = load_and_preprocess_images(
        [str(p) for p in image_paths],
        mode=args.mode,
        image_resolution=args.resolution,
        patch_size=16,
    )
    print(f"Résolution prétraitée: {tuple(images.shape)} (patches: {images.shape[-2]//16}x{images.shape[-1]//16})")

    model = VGGTOmega(enable_camera=False, enable_depth=False, enable_alignment=False, autocast=True)
    load_aggregator_weights(model, Path(args.ckpt))
    model.eval().to(device)

    out_dir = Path(args.output_dir) / args.scene
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens_dir = None if args.no_cache_tokens else (out_dir / "tokens_qk")
    if tokens_dir is not None:
        tokens_dir.mkdir(parents=True, exist_ok=True)

    cache = probe_scene(model, images.unsqueeze(0).to(device), tokens_dir=tokens_dir)
    cache["scene"] = args.scene
    cache["images_uint8"] = (images.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)

    if args.gt_dir is not None:
        gt_res = load_aligned_gt_masks(Path(args.gt_dir) / args.scene, image_paths, args.mode, args.resolution, 16)
        if gt_res is not None:
            cache["gt_px"], cache["gt_patch"] = gt_res

    out_path = out_dir / "probe_cache.pt"
    torch.save(cache, out_path)
    print(f"Cache sauvegardé dans {out_path} ({out_path.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()