"""Compute, evaluate, and visualize VGGT4D-style dynamic masks for VGGT-Omega.

Reads cached probe outputs (`<scene>/vggt_omega_probe_cache.pt`) and optional
DINOv3 encoder features (`<scene>/tokens_qk/enc_feat.pt`) without re-running
VGGT-Omega.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import average_precision_score, roc_auc_score

from refine_dyn_mask import binarize_maps, load_enc_features, refine_dynamic_maps, upsample_maps


@dataclass(frozen=True)
class TermSpec:
    """Single Gram-statistic term contributing to one stage (`shallow`/`middle`/`deep`)."""

    stat: str                  # Key in cache["layer_maps"][layer], e.g. "S_QQ"
    layers: tuple[int, ...]    # Global layer indices to average
    invert: bool = False       # If True, apply `1 - norm01(map)`
    weight: float = 1.0        # Exponent (for prod/geomean) or linear weight (for mean)

    @property
    def label(self) -> str:
        prefix = "1 - " if self.invert else ""
        layers_str = ",".join(str(l) for l in self.layers)
        return f"{prefix}{self.stat}\n(L{layers_str})"


@dataclass(frozen=True)
class MaskConfig:
    """Three-stage multiplicative dynamic mask configuration."""

    name: str
    shallow: tuple[TermSpec, ...]
    middle: tuple[TermSpec, ...]
    deep: tuple[TermSpec, ...]
    default_term_op: str = "prod"
    default_stage_op: str = "prod"
    gammas: tuple[float, float, float] = (1.0, 1.0, 1.0)


PRESETS: dict[str, MaskConfig] = {
    # Strict VGGT4D 5-term formula mapped naively by relative depth (shallow/middle/deep).
    "vggt4d_literal": MaskConfig(
        name="vggt4d_literal",
        shallow=(
            TermSpec("S_KK", (3,), invert=True),
            TermSpec("V_QK", (3,), invert=False),
        ),
        middle=(TermSpec("S_QQ", (12,), invert=True),),
        deep=(
            TermSpec("S_QQ", (23,), invert=False),
            TermSpec("V_QQ", (23,), invert=True),
        ),
        default_term_op="prod",
    ),
    # Exact VGGT4D 5-term formula placed on the best VGGT-Omega layers from DAVIS-17 train (n=60).
    "vggt4d_relayered": MaskConfig(
        name="vggt4d_relayered",
        shallow=(
            TermSpec("S_KK", (3, 4, 5), invert=True),
            TermSpec("V_QK", (7, 8), invert=False),
        ),
        middle=(TermSpec("S_QQ", (3, 4, 5), invert=True),),
        deep=(
            TermSpec("S_QQ", (19, 23), invert=False),
            TermSpec("V_QQ", (21,), invert=True),
        ),
        default_term_op="prod",
    ),
    # Clean 5-term Fig. 4 mirror adapted to VGGT-Omega (swaps noisy V_QK / V_QQ for S_KQ / V_KQ).
    # "vggt_omega4d_minimal": MaskConfig(
    #     name="vggt_omega4d_minimal",
    #     shallow=(
    #         TermSpec("S_KK", (3, 4, 5), invert=True),
    #         TermSpec("S_KQ", (3, 5), invert=False),
    #     ),
    #     middle=(TermSpec("S_QQ", (3, 4, 5), invert=True),),
    #     deep=(
    #         TermSpec("S_QQ", (19, 23), invert=False),
    #         TermSpec("V_KQ", (19,), invert=True),
    #     ),
    #     default_term_op="prod",
    # ),
    "vggt_omega4d_minimal": MaskConfig(
        name="vggt_omega4d_minimal",
        shallow=(
            TermSpec("S_KK", (3, 4, 5), invert=True),
            TermSpec("V_KK", (4, 5, 7), invert=True),
        ),
        middle=(TermSpec("S_QQ", (3, 4, 5), invert=True),),
        deep=(
            TermSpec("S_KK", (22, 23), invert=False),
            TermSpec("V_QQ", (18, 19, 21), invert=True),
        ),
        default_term_op="prod",
    ),
    # Multi-cue VGGT-Omega4D recipe combining the strongest stable signals from n=60.
    # "vggt_omega4d": MaskConfig(
    #     name="vggt_omega4d",
    #     shallow=(
    #         TermSpec("S_KK", (3, 4, 5), invert=True),
    #         TermSpec("S_KQ", (0, 3, 5), invert=False),
    #         TermSpec("V_KK", (4, 7), invert=True),
    #     ),
    #     middle=(TermSpec("S_QQ", (3, 4, 5), invert=True),),
    #     deep=(
    #         TermSpec("S_QQ", (19, 23), invert=False),
    #         TermSpec("S_KK", (23,), invert=False),
    #         TermSpec("V_KQ", (19,), invert=True),
    #         TermSpec("V_KK", (19,), invert=True),
    #         TermSpec("V_QQ", (21,), invert=True),
    #     ),
    #     default_term_op="geomean",
    # ),
    "vggt_omega4d": MaskConfig(
        name="vggt_omega4d",
        shallow=(
            TermSpec("S_KK", (3, 4, 5), invert=True),
            TermSpec("S_QQ", (3, 4, 5), invert=True),
        ),
        middle=(
            TermSpec("S_QQ", (5, 7), invert=True),
            TermSpec("S_KK", (5, 7), invert=True),
        ),
        deep=(
            TermSpec("S_KK", (22, 23), invert=False),
            TermSpec("S_QQ", (22,), invert=False),
            TermSpec("V_QQ", (18, 19, 21), invert=True),
            TermSpec("V_KK", (18, 19, 21), invert=True),
            TermSpec("V_KQ", (18, 19, 21), invert=True),
        ),
        default_term_op="geomean",
    ),
}


def norm01_tensor(
    x: torch.Tensor,
    mode: str = "frame",
    q_low: float = 0.02,
    q_high: float = 0.98,
) -> torch.Tensor:
    """Robustly normalize `[S, n_h, n_w]` to `[0, 1]` using quantile clipping."""
    xf = x.float()
    if mode == "frame":
        flat = xf.flatten(-2)
        mins = torch.quantile(flat, q_low, dim=-1).view(-1, 1, 1)
        maxs = torch.quantile(flat, q_high, dim=-1).view(-1, 1, 1)
    elif mode == "sequence":
        flat = xf.reshape(-1)
        mins = torch.quantile(flat, q_low)
        maxs = torch.quantile(flat, q_high)
    else:
        raise ValueError(f"Unknown norm_mode '{mode}'; expected 'frame' or 'sequence'.")
    return ((xf - mins) / (maxs - mins + 1e-6)).clamp(0.0, 1.0)


def _combine_maps(
    maps: list[torch.Tensor],
    weights: list[float],
    op: str,
) -> torch.Tensor:
    """Combine a list of `[S, n_h, n_w]` maps in `[0, 1]` via prod, geomean, or mean."""
    if len(maps) == 1 and op in ("prod", "geomean", "mean"):
        return maps[0].clamp(0.0, 1.0)
    w_sum = max(sum(weights), 1e-8)
    if op == "prod":
        out = torch.ones_like(maps[0])
        for m, w in zip(maps, weights):
            out = out * m.clamp_min(0.0).pow(w)
        return out
    if op == "geomean":
        out = torch.zeros_like(maps[0])
        for m, w in zip(maps, weights):
            out = out + w * torch.log(m.clamp_min(1e-6))
        return torch.exp(out / w_sum)
    if op == "mean":
        out = torch.zeros_like(maps[0])
        for m, w in zip(maps, weights):
            out = out + w * m
        return out / w_sum
    raise ValueError(f"Unknown combination op '{op}'; expected 'prod', 'geomean', or 'mean'.")


def compute_term_map(
    cache: dict,
    term: TermSpec,
    norm_mode: str = "frame",
) -> torch.Tensor:
    """Normalize each layer map, invert if needed, average across layers, and re-normalize."""
    layer_maps = cache["layer_maps"]
    per_layer = []
    for l_idx in term.layers:
        if l_idx not in layer_maps:
            raise KeyError(f"Layer {l_idx} not found in cache (available: {sorted(layer_maps)}).")
        if term.stat not in layer_maps[l_idx]:
            raise KeyError(
                f"Stat '{term.stat}' missing at layer {l_idx} "
                f"(available: {sorted(layer_maps[l_idx])})."
            )
        m = norm01_tensor(layer_maps[l_idx][term.stat], mode=norm_mode)
        if term.invert:
            m = 1.0 - m
        per_layer.append(m)
    avg = torch.stack(per_layer, dim=0).mean(dim=0)
    return norm01_tensor(avg, mode=norm_mode)


def compute_dynamic_mask(
    cache: dict,
    config: MaskConfig,
    norm_mode: str = "frame",
    term_op: str | None = None,
    stage_op: str | None = None,
    gammas: tuple[float, float, float] | None = None,
    renorm_final: bool = True,
) -> dict:
    """Compute per-term, per-stage, and fused dynamic score maps `[S, n_h, n_w]`."""
    t_op = term_op or config.default_term_op
    s_op = stage_op or config.default_stage_op
    g_s, g_m, g_d = gammas if gammas is not None else config.gammas

    stages: dict[str, torch.Tensor] = {}
    term_entries: list[tuple[str, str, torch.Tensor]] = []
    for stage_name, specs in (
        ("shallow", config.shallow),
        ("middle", config.middle),
        ("deep", config.deep),
    ):
        maps = []
        weights = []
        for spec in specs:
            m = compute_term_map(cache, spec, norm_mode=norm_mode)
            maps.append(m)
            weights.append(spec.weight)
            term_entries.append((stage_name, spec.label, m))
        combined = _combine_maps(maps, weights, t_op)
        stages[stage_name] = norm01_tensor(combined, mode=norm_mode)

    dyn_raw = _combine_maps(
        [stages["shallow"], stages["middle"], stages["deep"]],
        [g_s, g_m, g_d],
        s_op,
    )
    dyn_norm = norm01_tensor(dyn_raw, mode=norm_mode) if renorm_final else dyn_raw
    return {
        "terms": term_entries,
        "w_shallow": stages["shallow"],
        "w_middle": stages["middle"],
        "w_deep": stages["deep"],
        "dyn_raw": dyn_raw,
        "dyn_patch": dyn_norm,
    }


def compute_metrics(
    soft_patch: torch.Tensor,
    mask_px: np.ndarray,
    gt_patch: torch.Tensor | None,
    gt_px: torch.Tensor | None,
) -> dict[str, float]:
    """Compute mean frame-level ROC-AUC, PR-AUC (patch), IoU and Dice (pixel)."""
    out = {"auc": float("nan"), "ap": float("nan"), "iou": float("nan"), "dice": float("nan")}
    if gt_patch is not None:
        gt_b = (gt_patch.numpy() >= 0.5).astype(np.int32)
        sp = soft_patch.float().numpy()
        n = min(gt_b.shape[0], sp.shape[0])
        aucs, aps = [], []
        for t in range(n):
            y = gt_b[t].ravel()
            if y.min() == y.max():
                continue
            s = sp[t].ravel()
            aucs.append(float(roc_auc_score(y, s)))
            aps.append(float(average_precision_score(y, s)))
        if aucs:
            out["auc"] = float(np.mean(aucs))
            out["ap"] = float(np.mean(aps))

    if gt_px is not None:
        gt_pb = gt_px.numpy() >= 0.5
        n = min(gt_pb.shape[0], mask_px.shape[0])
        ious, dices = [], []
        for t in range(n):
            y = gt_pb[t]
            if y.min() == y.max():
                continue
            p = mask_px[t]
            inter = float(np.logical_and(p, y).sum())
            union = float(np.logical_or(p, y).sum())
            denom = float(p.sum() + y.sum())
            ious.append(inter / union if union > 0 else 1.0)
            dices.append(2.0 * inter / denom if denom > 0 else 1.0)
        if ious:
            out["iou"] = float(np.mean(ious))
            out["dice"] = float(np.mean(dices))
    return out


def save_fig4_grid(
    preset_name: str,
    scene_records: list[dict],
    out_path: Path,
    interpolation: str = "nearest",
    show_refined: bool = False,
) -> None:
    """Plot a VGGT4D Fig. 4 style decomposition grid (one row per scene)."""
    sample = scene_records[0]["results"][preset_name]
    has_gt = any(rec["gt_px"] is not None for rec in scene_records)
    term_titles = [f"{label}\n[{st}]" for st, label, _ in sample["out"]["terms"]]
    col_titles = (
        ["RGB"]
        + (["GT"] if has_gt else [])
        + term_titles
        + [r"$w_{\mathrm{shallow}}$", r"$w_{\mathrm{middle}}$", r"$w_{\mathrm{deep}}$", "Dynamic Map"]
        + (["Refined\n(soft)", "Binary\nmask"] if show_refined else ["Binary\nmask"])
    )

    n_rows = len(scene_records)
    n_cols = len(col_titles)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.15 * n_cols, 1.55 * n_rows), squeeze=False)

    for r, rec in enumerate(scene_records):
        f = rec["frame_idx"]
        res = rec["results"][preset_name]
        out = res["out"]
        ref = res["ref"]
        m_raw = res["metrics_raw"]
        m_ref = res["metrics_ref"]

        panels: list[tuple[np.ndarray, str | None, str | None, str]] = [
            (rec["rgb"][f], None, None, ""),
        ]
        if has_gt:
            gt_img = (
                rec["gt_px"][f].numpy()
                if rec["gt_px"] is not None
                else np.zeros(rec["rgb"].shape[1:3], dtype=np.float32)
            )
            panels.append((gt_img, "gray", "nearest", ""))

        for _, _, t_map in out["terms"]:
            panels.append((t_map[f].numpy(), "inferno", interpolation, ""))

        panels.extend([
            (out["w_shallow"][f].numpy(), "inferno", interpolation, ""),
            (out["w_middle"][f].numpy(), "inferno", interpolation, ""),
            (out["w_deep"][f].numpy(), "inferno", interpolation, ""),
            (
                out["dyn_patch"][f].numpy(),
                "inferno",
                interpolation,
                f"AUC={m_raw['auc']:.2f}" if not np.isnan(m_raw["auc"]) else "",
            ),
        ])
        if show_refined:
            panels.append((
                ref["soft_patch"][f].numpy(),
                "inferno",
                interpolation,
                f"AUC={m_ref['auc']:.2f}" if not np.isnan(m_ref["auc"]) else "",
            ))
            panels.append((
                ref["mask_px"][f].astype(np.float32),
                "gray",
                "nearest",
                f"J={m_ref['iou']:.2f}" if not np.isnan(m_ref["iou"]) else "",
            ))
        else:
            panels.append((
                res["mask_raw_px"][f].astype(np.float32),
                "gray",
                "nearest",
                f"J={m_raw['iou']:.2f}" if not np.isnan(m_raw["iou"]) else "",
            ))

        for c, (img, cmap, interp, foot) in enumerate(panels):
            ax = axes[r, c]
            kwargs = {"cmap": cmap, "interpolation": interp}
            if cmap in ("inferno", "gray"):
                kwargs["vmin"] = 0.0
                kwargs["vmax"] = 1.0
            ax.imshow(img, **kwargs)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8.5)
            if c == 0:
                ax.set_ylabel(f"{rec['scene']}\n(f={f})", fontsize=8.5, rotation=0, labelpad=38, va="center")
            if foot:
                ax.set_xlabel(foot, fontsize=7.5, labelpad=2)

    fig.suptitle(f"Fig. 4 decomposition — {preset_name}", fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_compare_grid(
    preset_names: list[str],
    scene_records: list[dict],
    out_path: Path,
    interpolation: str = "nearest",
    show_refined: bool = False,
) -> None:
    """Compare multiple dynamic mask presets side-by-side across all scenes."""
    has_gt = any(rec["gt_px"] is not None for rec in scene_records)
    col_titles = ["RGB"] + (["GT"] if has_gt else [])
    for p in preset_names:
        col_titles.append(f"{p}\n(raw)")
        col_titles.append(f"{p}\n({'ref mask' if show_refined else 'mask'})")

    n_rows = len(scene_records)
    n_cols = len(col_titles)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.15 * n_cols, 1.55 * n_rows), squeeze=False)

    for r, rec in enumerate(scene_records):
        f = rec["frame_idx"]
        panels: list[tuple[np.ndarray, str | None, str | None, str]] = [
            (rec["rgb"][f], None, None, "")
        ]
        if has_gt:
            gt_img = (
                rec["gt_px"][f].numpy()
                if rec["gt_px"] is not None
                else np.zeros(rec["rgb"].shape[1:3], dtype=np.float32)
            )
            panels.append((gt_img, "gray", "nearest", ""))

        for p in preset_names:
            res = rec["results"][p]
            m_raw = res["metrics_raw"]
            m_show = res["metrics_ref"] if show_refined else m_raw
            mask_show = res["ref"]["mask_px"][f] if show_refined else res["mask_raw_px"][f]
            panels.append((
                res["out"]["dyn_patch"][f].numpy(),
                "inferno",
                interpolation,
                f"AUC={m_raw['auc']:.2f}" if not np.isnan(m_raw["auc"]) else "",
            ))
            panels.append((
                mask_show.astype(np.float32),
                "gray",
                "nearest",
                f"J={m_show['iou']:.2f}" if not np.isnan(m_show["iou"]) else "",
            ))

        for c, (img, cmap, interp, foot) in enumerate(panels):
            ax = axes[r, c]
            kwargs = {"cmap": cmap, "interpolation": interp}
            if cmap in ("inferno", "gray"):
                kwargs["vmin"] = 0.0
                kwargs["vmax"] = 1.0
            ax.imshow(img, **kwargs)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8.5)
            if c == 0:
                ax.set_ylabel(f"{rec['scene']}\n(f={f})", fontsize=8.5, rotation=0, labelpad=38, va="center")
            if foot:
                ax.set_xlabel(foot, fontsize=7.5, labelpad=2)

    fig.suptitle("Dynamic mask comparison across presets (scene mean AUC / IoU)", fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _colorize_map(arr_2d: np.ndarray, cmap_name: str, target_wh: tuple[int, int], nearest: bool) -> np.ndarray:
    cmap = matplotlib.colormaps[cmap_name]
    rgba = cmap(np.clip(arr_2d, 0.0, 1.0))
    u8 = (rgba[..., :3] * 255).astype(np.uint8)
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    return np.array(Image.fromarray(u8).resize(target_wh, resample))


def _make_error_overlay(rgb_u8: np.ndarray, pred: np.ndarray, gt: np.ndarray | None) -> np.ndarray:
    rgb_f = rgb_u8.astype(np.float32) / 255.0
    if gt is None:
        m = pred.astype(np.float32)[..., None]
        out = rgb_f * (1.0 - 0.5 * m) + np.array([1.0, 0.2, 0.2], dtype=np.float32) * (0.5 * m)
    else:
        tp = (pred & gt).astype(np.float32)[..., None]
        fp = (pred & ~gt).astype(np.float32)[..., None]
        fn = (~pred & gt).astype(np.float32)[..., None]
        tint = tp * np.array([1.0, 0.95, 0.1]) + fp * np.array([1.0, 0.15, 0.15]) + fn * np.array([0.1, 0.95, 0.25])
        alpha = np.clip(tp + fp + fn, 0.0, 1.0) * 0.55
        out = rgb_f * (1.0 - alpha) + tint * alpha
    return (np.clip(out, 0.0, 1.0) * 255).astype(np.uint8)


def save_sequence_animation(
    rec: dict,
    anim_presets: list[str],
    out_path: Path,
    stride: int = 1,
    fps: int = 10,
    panel_h: int = 200,
    use_refined: bool = False,
) -> None:
    """Save a lightweight animated GIF tracking predicted masks vs. GT across all frames."""
    rgb_all = rec["rgb"]
    n_frames, h, w, _ = rgb_all.shape
    panel_w = max(64, int(round(w * panel_h / h)))
    target_wh = (panel_w, panel_h)
    gt_all = (rec["gt_px"].numpy() >= 0.5) if rec["gt_px"] is not None else None
    font = ImageFont.load_default()
    primary = anim_presets[-1]

    # Sequence-level scaling avoids flickering brightness when the object leaves/pauses.
    seq_maps = {}
    for p in anim_presets:
        raw_seq = rec["results"][p]["out"]["dyn_raw"].float().numpy()
        p_min, p_max = float(raw_seq.min()), float(np.quantile(raw_seq, 0.995))
        seq_maps[p] = np.clip((raw_seq - p_min) / (p_max - p_min + 1e-6), 0.0, 1.0)

    primary_res = rec["results"][primary]
    primary_masks = primary_res["ref"]["mask_px"] if use_refined else primary_res["mask_raw_px"]
    overlay_label = f"{primary} ({'ref' if use_refined else 'raw'}: TP=Y FP=R FN=G)"

    header_h = 22
    n_panels = 2 + len(anim_presets) + (1 if gt_all is not None else 0)
    canvas_w = n_panels * panel_w
    canvas_h = panel_h + header_h

    pil_frames: list[Image.Image] = []
    for t in range(0, n_frames, max(1, stride)):
        rgb_t = np.array(Image.fromarray(rgb_all[t]).resize(target_wh, Image.Resampling.BILINEAR))
        tiles: list[tuple[str, np.ndarray]] = [(f"{rec['scene']} f={t:03d}", rgb_t)]

        gt_t = None
        if gt_all is not None and t < gt_all.shape[0]:
            gt_t = gt_all[t]
            gt_tile = _colorize_map(gt_t.astype(np.float32), "gray", target_wh, nearest=True)
            tiles.append(("GT", gt_tile))

        for p in anim_presets:
            tiles.append((p, _colorize_map(seq_maps[p][t], "inferno", target_wh, nearest=True)))

        pred_full = primary_masks[t]
        ov_full = _make_error_overlay(rgb_all[t], pred_full, gt_t)
        ov_tile = np.array(Image.fromarray(ov_full).resize(target_wh, Image.Resampling.BILINEAR))
        ov_txt = overlay_label
        if gt_t is not None and gt_t.min() != gt_t.max():
            inter = float(np.logical_and(pred_full, gt_t).sum())
            union = float(np.logical_or(pred_full, gt_t).sum())
            ov_txt = f"{primary} J={inter / max(union, 1.0):.2f}"
        tiles.append((ov_txt, ov_tile))

        canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 18, 18))
        draw = ImageDraw.Draw(canvas)
        for i, (title, tile) in enumerate(tiles):
            x0 = i * panel_w
            canvas.paste(Image.fromarray(tile), (x0, header_h))
            draw.text((x0 + 4, 5), title, fill=(240, 240, 240), font=font)
        pil_frames.append(canvas)

    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=max(20, int(round(1000 / max(fps, 1)))),
        loop=0,
        optimize=True,
    )
    print(f"Saved animation to {out_path} ({len(pil_frames)} frames, {out_path.stat().st_size / 1e6:.2f} MB)")


def print_summary_table(preset_names: list[str], scene_records: list[dict], show_refined: bool) -> None:
    """Print per-scene and equal-weight mean metrics."""
    header = f"{'Preset':22s} | {'AUC':>6s} | {'PR-AUC':>6s} | {'IoU_raw':>7s} | {'Dice_raw':>8s}"
    if show_refined:
        header += f" | {'AUC_ref':>7s} | {'IoU_ref':>7s} | {'Dice_ref':>8s}"
    print("\n=== Equal-weight mean across scenes ===")
    print(header)
    print("-" * len(header))

    for p in preset_names:
        raw_list = [rec["results"][p]["metrics_raw"] for rec in scene_records]
        ref_list = [rec["results"][p]["metrics_ref"] for rec in scene_records]
        mean_r = {k: float(np.nanmean([m[k] for m in raw_list])) for k in ("auc", "ap", "iou", "dice")}
        row = f"{p:22s} | {mean_r['auc']:6.3f} | {mean_r['ap']:6.3f} | {mean_r['iou']:7.3f} | {mean_r['dice']:8.3f}"
        if show_refined:
            mean_f = {k: float(np.nanmean([m[k] for m in ref_list])) for k in ("auc", "iou", "dice")}
            row += f" | {mean_f['auc']:7.3f} | {mean_f['iou']:7.3f} | {mean_f['dice']:8.3f}"
        print(row)

    print("\n=== Per-scene IoU (raw" + (" -> refined" if show_refined else "") + ") ===")
    for rec in scene_records:
        parts = []
        for p in preset_names:
            j_raw = rec["results"][p]["metrics_raw"]["iou"]
            if show_refined:
                j_ref = rec["results"][p]["metrics_ref"]["iou"]
                parts.append(f"{p}={j_raw:.3f}->{j_ref:.3f}")
            else:
                parts.append(f"{p}={j_raw:.3f}")
        print(f"  {rec['scene']:15s}: " + " | ".join(parts))


def main() -> None:
    """Parse CLI arguments, evaluate presets, save grids, and optionally animate a sequence."""
    parser = argparse.ArgumentParser(
        description="Evaluate and visualize VGGT4D vs. VGGT-Omega4D dynamic masks on cached probes."
    )
    parser.add_argument("--probe_dir", type=str, required=True, help="Root folder containing <scene>/vggt_omega_probe_cache.pt")
    parser.add_argument("--scenes", type=str, nargs="*", default=None, help="Optional subset of scene names")
    parser.add_argument("--out_dir", type=str, default=None, help="Output folder (default: <probe_dir>/_dynamic_mask_eval)")
    parser.add_argument(
        "--presets",
        type=str,
        nargs="+",
        default=["vggt4d_literal", "vggt4d_relayered", "vggt_omega4d_minimal", "vggt_omega4d"],
        choices=list(PRESETS.keys()),
    )
    parser.add_argument("--frame_idx", type=int, default=-1, help="Frame index for static grids (-1 = middle)")
    parser.add_argument("--norm_mode", type=str, default="frame", choices=["frame", "sequence"])
    parser.add_argument("--term_op", type=str, default=None, choices=["prod", "geomean", "mean"])
    parser.add_argument("--stage_op", type=str, default=None, choices=["prod", "geomean", "mean"])
    parser.add_argument("--gammas", type=float, nargs=3, default=None, metavar=("G_S", "G_M", "G_D"))
    parser.add_argument("--interpolation", type=str, default="nearest", choices=["nearest", "bilinear"])

    # Refinement options (requires tokens_qk/enc_feat.pt for K-Means clustering).
    parser.add_argument("--refine", action="store_true", help="Run K-Means refinement using enc_feat.pt")
    parser.add_argument("--num_clusters", type=int, default=16)
    parser.add_argument("--cluster_mode", type=str, default="per_frame", choices=["per_frame", "sequence"])
    parser.add_argument("--blend", type=float, default=1.0)
    parser.add_argument("--thresh_mode", type=str, default="otsu_seq", choices=["otsu_seq", "otsu_frame", "fixed", "quantile"])
    parser.add_argument("--thresh", type=float, default=0.35)
    parser.add_argument("--quantile", type=float, default=0.90)
    parser.add_argument("--open_k", type=int, default=0)
    parser.add_argument("--close_k", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    # Optional GIF animation over an entire sequence.
    parser.add_argument("--animate_scene", type=str, default=None, help="Scene name to export as animated GIF (or 'all')")
    parser.add_argument("--anim_presets", type=str, nargs="+", default=None, choices=list(PRESETS.keys()))
    parser.add_argument("--anim_stride", type=int, default=1)
    parser.add_argument("--anim_fps", type=int, default=10)
    args = parser.parse_args()

    probe_dir = Path(args.probe_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (probe_dir / "_dynamic_mask_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.scenes:
        cache_paths = [probe_dir / s / "vggt_omega_probe_cache.pt" for s in args.scenes]
    else:
        cache_paths = sorted(probe_dir.glob("*/vggt_omega_probe_cache.pt"))
    cache_paths = [p for p in cache_paths if p.exists()]
    if not cache_paths:
        raise FileNotFoundError(f"No vggt_omega_probe_cache.pt found in {probe_dir}")

    gammas = tuple(args.gammas) if args.gammas is not None else None
    scene_records: list[dict] = []
    any_clusters = False

    for cp in cache_paths:
        cache = torch.load(str(cp), map_location="cpu", weights_only=False)
        scene = cache.get("scene", cp.parent.name)
        rgb = cache["images_uint8"]
        n_frames, h_img, w_img, _ = rgb.shape
        n_h, n_w = cache["patch_grid_hw"]
        frame_idx = n_frames // 2 if args.frame_idx < 0 else min(args.frame_idx, n_frames - 1)
        gt_patch = cache.get("gt_patch")
        gt_px = cache.get("gt_px")

        feat_map = None
        if args.refine:
            enc_path = cp.parent / "tokens_qk" / "enc_feat.pt"
            if enc_path.exists():
                feat_map = load_enc_features(enc_path, expected_s=n_frames, expected_np=n_h * n_w)
            else:
                print(f"Warning: {enc_path} missing for {scene}; refinement will skip K-Means.")

        results: dict[str, dict] = {}
        for p_name in args.presets:
            out = compute_dynamic_mask(
                cache,
                PRESETS[p_name],
                norm_mode=args.norm_mode,
                term_op=args.term_op,
                stage_op=args.stage_op,
                gammas=gammas,
            )
            soft_raw_px = upsample_maps(out["dyn_patch"], (h_img, w_img))
            mask_raw_px, _ = binarize_maps(
                soft_raw_px,
                mode=args.thresh_mode,
                thresh=args.thresh,
                quantile=args.quantile,
            )
            metrics_raw = compute_metrics(out["dyn_patch"], mask_raw_px, gt_patch, gt_px)

            ref = refine_dynamic_maps(
                out["dyn_patch"],
                target_hw=(h_img, w_img),
                feat_map=feat_map,
                num_clusters=args.num_clusters,
                cluster_mode=args.cluster_mode,
                blend=args.blend,
                thresh_mode=args.thresh_mode,
                thresh=args.thresh,
                quantile=args.quantile,
                open_k=args.open_k,
                close_k=args.close_k,
                device=args.device,
            )
            if ref["used_clusters"]:
                any_clusters = True
            metrics_ref = compute_metrics(ref["soft_patch"], ref["mask_px"], gt_patch, gt_px)

            results[p_name] = {
                "out": out,
                "mask_raw_px": mask_raw_px,
                "ref": ref,
                "metrics_raw": metrics_raw,
                "metrics_ref": metrics_ref,
            }

        scene_records.append({
            "scene": scene,
            "rgb": rgb,
            "gt_patch": gt_patch,
            "gt_px": gt_px,
            "frame_idx": frame_idx,
            "results": results,
        })
        print(f"Processed {scene} ({n_frames} frames, {n_h}x{n_w} patches)", flush=True)

    show_refined = bool(args.refine and any_clusters)
    print_summary_table(args.presets, scene_records, show_refined=show_refined)

    for p_name in args.presets:
        save_fig4_grid(
            p_name,
            scene_records,
            out_dir / f"fig4_decomp_{p_name}.png",
            interpolation=args.interpolation,
            show_refined=show_refined,
        )

    save_compare_grid(
        args.presets,
        scene_records,
        out_dir / "compare_presets_grid.png",
        interpolation=args.interpolation,
        show_refined=show_refined,
    )

    if args.animate_scene is not None:
        anim_presets = args.anim_presets or [p for p in ("vggt4d_relayered", "vggt_omega4d") if p in args.presets]
        if not anim_presets:
            anim_presets = args.presets[:2]
        targets = (
            scene_records
            if args.animate_scene == "all"
            else [r for r in scene_records if r["scene"] == args.animate_scene]
        )
        if not targets:
            print(f"Warning: animate_scene '{args.animate_scene}' not found among loaded scenes.")
        for rec in targets:
            save_sequence_animation(
                rec,
                anim_presets=anim_presets,
                out_path=out_dir / f"anim_{rec['scene']}.gif",
                stride=args.anim_stride,
                fps=args.anim_fps,
                use_refined=show_refined,
            )

    print(f"\nSaved all figures to {out_dir}")


if __name__ == "__main__":
    main()