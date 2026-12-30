"""Visualize cached VGGT-Omega Gram statistics and register attention maps.

Supports both single-scene diagnostics (including VGGT4D Fig. 7/8 style raw
Gram-pair grids) and equal-weight multi-scene aggregation.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PAIR_NAMES = ("QK", "QQ", "KQ", "KK")
PAIR_TITLES = {
    "QK": r"$Q_{\mathrm{ref}} K_{\mathrm{src}}^\top$",
    "QQ": r"$Q_{\mathrm{ref}} Q_{\mathrm{src}}^\top$",
    "KQ": r"$K_{\mathrm{ref}} Q_{\mathrm{src}}^\top$",
    "KK": r"$K_{\mathrm{ref}} K_{\mathrm{src}}^\top$",
}


def pick_device(name: str = "auto") -> torch.device:
    """Return the device used when computing missing `KQ` Gram maps.

    Args:
        name: "auto", "cuda", or "cpu".

    Returns:
        Selected PyTorch device.
    """
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def norm01(t: torch.Tensor) -> np.ndarray:
    """Min-max normalize a tensor to [0, 1] as a float32 NumPy array.

    Args:
        t: input tensor of any shape.

    Returns:
        Normalized float32 NumPy array with the same shape as `t`.
    """
    x = t.float().numpy()
    return (x - x.min()) / (x.max() - x.min() + 1e-6)


def compute_frame_aucs(
    maps_s: torch.Tensor,
    gt_bin: np.ndarray,
    invert: bool = False,
) -> list[float]:
    """Compute ROC-AUC on each non-trivial frame for one layer map.

    Args:
        maps_s: score tensor of shape `[S, n_h, n_w]`.
        gt_bin: binary GT mask array of shape `[S, n_h, n_w]`.
        invert: if True, negate scores before computing ROC-AUC.

    Returns:
        List of frame-level ROC-AUC scores (frames with a single GT class are skipped).
    """
    arr = maps_s.float().numpy()
    vals = []
    for t in range(gt_bin.shape[0]):
        y = gt_bin[t].ravel()
        if y.min() == y.max():
            continue
        s = arr[t].ravel()
        if invert:
            s = -s
        vals.append(float(roc_auc_score(y, s)))
    return vals


def compute_layer_auc_stats(
    maps_by_layer: dict[int, torch.Tensor],
    gt_patch: torch.Tensor,
    invert: bool = False,
) -> tuple[list[float], list[float]]:
    """Compute per-layer mean and std of frame-level ROC-AUC.

    Args:
        maps_by_layer: mapping from layer index to `[S, n_h, n_w]` score maps.
        gt_patch: float tensor `[S, n_h, n_w]` of dynamic pixel fractions.
        invert: if True, negate scores before computing ROC-AUC.

    Returns:
        Tuple `(means, stds)` following `maps_by_layer` insertion order.
    """
    gt_bin = (gt_patch.numpy() >= 0.5).astype(np.int32)
    means, stds = [], []
    for _, m in maps_by_layer.items():
        vals = compute_frame_aucs(m, gt_bin, invert=invert)
        means.append(float(np.mean(vals)) if vals else float("nan"))
        stds.append(float(np.std(vals)) if vals else float("nan"))
    return means, stds


def compute_layer_enrichment(
    maps_by_layer: dict[int, torch.Tensor],
    gt_patch: torch.Tensor,
) -> tuple[list[float], list[float]]:
    """Compute per-layer mean and std of dynamic attention enrichment.

    Enrichment is defined as `attn_on_dyn / dyn_area_fraction`: values above 1.0
    indicate focus on dynamic patches, near 1.0 uniform attention, and below 1.0
    suppression of dynamic regions.

    Args:
        maps_by_layer: mapping from layer index to non-negative `[S, n_h, n_w]` maps.
        gt_patch: float tensor `[S, n_h, n_w]` of dynamic pixel fractions.

    Returns:
        Tuple `(means, stds)` following `maps_by_layer` insertion order.
    """
    n_frames = gt_patch.shape[0]
    gt_bin = gt_patch.numpy() >= 0.5
    means, stds = [], []
    for _, m in maps_by_layer.items():
        vals = []
        for t in range(n_frames):
            mask = gt_bin[t]
            dyn_frac = mask.mean()
            if dyn_frac == 0.0 or dyn_frac == 1.0:
                continue
            a = m[t].float().numpy()
            attn_on_dyn = a[mask].sum() / (a.sum() + 1e-12)
            vals.append(float(attn_on_dyn / dyn_frac))
        means.append(float(np.mean(vals)) if vals else float("nan"))
        stds.append(float(np.std(vals)) if vals else float("nan"))
    return means, stds


def nan_mean_std_axis0(rows: list[list[float]]) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute nan-safe mean and std along axis 0 over equal-weight scene rows.

    Args:
        rows: list of per-scene metric vectors of shape `[n_layers]`.

    Returns:
        Tuple `(mean, std, n_scenes)` where `mean` and `std` have shape `[n_layers]`.
    """
    if not rows:
        return np.array([]), np.array([]), 0
    arr = np.asarray(rows, dtype=np.float64)
    n_cols = arr.shape[1]
    mean = np.full(n_cols, np.nan, dtype=np.float64)
    std = np.full(n_cols, np.nan, dtype=np.float64)
    for c in range(n_cols):
        valid = arr[:, c][~np.isnan(arr[:, c])]
        if valid.size > 0:
            mean[c] = valid.mean()
            std[c] = valid.std()
    return mean, std, arr.shape[0]


@torch.inference_mode()
def load_or_compute_kq_maps(
    cache: dict,
    cache_dir: Path,
    device: torch.device,
) -> dict[int, dict[str, torch.Tensor]] | None:
    """Return `S_KQ` and `V_KQ` maps per global layer, caching to `kq_maps.pt`.

    Reuses `cache["layer_maps"]` if `KQ` was already saved by probing, then
    checks `cache_dir/kq_maps.pt`, and otherwise computes `K_ref @ Q_src^T` from
    `cache_dir/tokens_qk/layer_XX.pt`.

    Args:
        cache: probe dictionary loaded from `probe_cache.pt`.
        cache_dir: directory containing `probe_cache.pt` and optionally `tokens_qk/`.
        device: device used if `KQ` needs to be computed.

    Returns:
        Mapping `layer_idx -> {"S_KQ": [S, n_h, n_w], "V_KQ": [S, n_h, n_w]}`,
        or None if `KQ` is unavailable.
    """
    layers: list[int] = cache["global_indices"]
    if layers and "S_KQ" in cache["layer_maps"][layers[0]]:
        return {
            idx: {
                "S_KQ": cache["layer_maps"][idx]["S_KQ"],
                "V_KQ": cache["layer_maps"][idx]["V_KQ"],
            }
            for idx in layers
        }

    kq_path = cache_dir / "kq_maps.pt"
    if kq_path.exists():
        kq_cached = torch.load(str(kq_path), map_location="cpu", weights_only=True)
        if all(idx in kq_cached for idx in layers):
            return kq_cached

    tokens_dir = cache_dir / "tokens_qk"
    if not tokens_dir.exists():
        return None

    n_h, n_w = cache["patch_grid_hw"]
    patch_start = 1 + int(cache["n_reg"])
    window = tuple(cache.get("window", (-6, -4, -2, 2, 4, 6)))
    window_t = torch.tensor(window, device=device)
    compute_dtype = torch.float32 if device.type == "cpu" else torch.bfloat16

    print(f"Computing K_ref Q_src^T maps from {tokens_dir} on {device}...", flush=True)
    kq_maps: dict[int, dict[str, torch.Tensor]] = {}
    for idx in layers:
        layer_path = tokens_dir / f"layer_{idx:02d}.pt"
        if not layer_path.exists():
            print(f"  Warning: missing {layer_path}; skipping KQ.")
            return None
        blob = torch.load(str(layer_path), map_location="cpu", weights_only=True)
        q_f = blob["q"].to(device=device, dtype=compute_dtype)  # [H, S, T, d]
        k_f = blob["k"].to(device=device, dtype=compute_dtype)  # [H, S, T, d]
        q_p = q_f[:, :, patch_start:, :].permute(1, 0, 2, 3)    # [S, H, n_p, d]
        k_p = k_f[:, :, patch_start:, :].permute(1, 0, 2, 3)
        num_frames = q_p.shape[0]

        s_kq, v_kq = [], []
        for t in range(num_frames):
            src_ids = t + window_t
            src_ids = src_ids[(src_ids >= 0) & (src_ids < num_frames)]
            if src_ids.numel() == 0:
                src_ids = torch.tensor([t], device=device)
            k_ref = k_p[t : t + 1]
            q_src_t = q_p[src_ids].transpose(-2, -1)
            m_kq = torch.matmul(k_ref, q_src_t).float().mean(dim=(0, 1))
            s_kq.append(m_kq.mean(dim=-1).view(n_h, n_w).cpu())
            v_kq.append(m_kq.std(dim=-1).view(n_h, n_w).cpu())
            del m_kq

        kq_maps[idx] = {
            "S_KQ": torch.stack(s_kq),
            "V_KQ": torch.stack(v_kq),
        }
        del blob, q_f, k_f, q_p, k_p

    torch.save(kq_maps, kq_path)
    print(f"  Cached KQ maps to {kq_path} ({kq_path.stat().st_size / 1e6:.2f} MB)")
    return kq_maps


def load_pair_maps(
    cache: dict,
    cache_dir: Path,
    device: torch.device,
    compute_kq: bool = True,
) -> tuple[dict[str, dict[int, torch.Tensor]], dict[str, dict[int, torch.Tensor]], list[str]]:
    """Collect mean and std Gram maps for all available ref-to-src pairs.

    Reuses `QK`, `QQ`, and `KK` directly from `probe_cache.pt` and loads/computes
    `KQ` only when requested and available.

    Args:
        cache: probe dictionary loaded from `probe_cache.pt`.
        cache_dir: directory containing `probe_cache.pt`.
        device: device used if `KQ` must be computed from `tokens_qk/`.
        compute_kq: whether to attempt loading/computing `KQ`.

    Returns:
        Tuple `(mean_maps, std_maps, available_pairs)`.
    """
    layers: list[int] = cache["global_indices"]
    mean_maps: dict[str, dict[int, torch.Tensor]] = {p: {} for p in ("QK", "QQ", "KK")}
    std_maps: dict[str, dict[int, torch.Tensor]] = {p: {} for p in ("QK", "QQ", "KK")}

    for idx in layers:
        lm = cache["layer_maps"][idx]
        for pair in ("QK", "QQ", "KK"):
            mean_maps[pair][idx] = lm[f"S_{pair}"]
            std_maps[pair][idx] = lm[f"V_{pair}"]

    if compute_kq:
        kq_maps = load_or_compute_kq_maps(cache, cache_dir, device)
        if kq_maps is not None:
            mean_maps["KQ"] = {idx: kq_maps[idx]["S_KQ"] for idx in layers}
            std_maps["KQ"] = {idx: kq_maps[idx]["V_KQ"] for idx in layers}

    available_pairs = [p for p in PAIR_NAMES if p in mean_maps]
    return mean_maps, std_maps, available_pairs


def plot_global_gram_grid(cache: dict, frame_idx: int, out_path: Path) -> None:
    """Plot the 19 global layers against all five VGGT4D Gram-stat terms.

    Args:
        cache: probe dictionary loaded from `probe_cache.pt`.
        frame_idx: index of the frame to display.
        out_path: destination path for the PNG figure.
    """
    layers = cache["global_indices"]
    rgb = cache["images_uint8"][frame_idx]
    has_gt = "gt_px" in cache
    gt = cache["gt_px"][frame_idx].numpy() if has_gt else None

    cols = (
        ["RGB"]
        + (["GT"] if has_gt else [])
        + [
            "1 - S_KK\n(shallow)",
            "V_QK\n(shallow)",
            "1 - S_QQ\n(middle)",
            "S_QQ\n(deep)",
            "1 - V_QQ\n(deep)",
        ]
    )
    fig, axes = plt.subplots(len(layers), len(cols), figsize=(2.1 * len(cols), 1.45 * len(layers)), squeeze=False)

    for r, idx in enumerate(layers):
        lm = cache["layer_maps"][idx]
        panels = [
            (rgb, None),
            *([(gt, "gray")] if has_gt else []),
            (1.0 - norm01(lm["S_KK"][frame_idx]), "inferno"),
            (norm01(lm["V_QK"][frame_idx]), "inferno"),
            (1.0 - norm01(lm["S_QQ"][frame_idx]), "inferno"),
            (norm01(lm["S_QQ"][frame_idx]), "inferno"),
            (1.0 - norm01(lm["V_QQ"][frame_idx]), "inferno"),
        ]
        for c, (img, cmap) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(f"L{idx}", fontsize=9, rotation=0, labelpad=18, va="center")

    fig.suptitle(f"{cache['scene']} — 19 global layers (frame {frame_idx})", fontsize=12, y=0.998)
    fig.tight_layout(rect=[0, 0, 1, 0.994])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_registers_global(cache: dict, frame_idx: int, out_path: Path) -> None:
    """Plot spatial register/camera attention maps and register mass breakdown.

    Saves both the per-layer spatial grid at `out_path` and a stacked bar chart
    (`02b_register_mass.png`) next to it.

    Args:
        cache: probe dictionary loaded from `probe_cache.pt`.
        frame_idx: index of the frame to display.
        out_path: destination path for the spatial grid PNG.
    """
    layers = cache["global_indices"]
    rgb = cache["images_uint8"][frame_idx]
    cols = [
        "RGB",
        "reg→patch\n(mean in)",
        "reg→patch\n(max in)",
        "reg→patch\n(same frame)",
        "cam→patch\n(mean in)",
    ]
    fig, axes = plt.subplots(len(layers), len(cols), figsize=(2.2 * len(cols), 1.45 * len(layers)), squeeze=False)

    for r, idx in enumerate(layers):
        panels = [
            (rgb, None),
            (norm01(cache["reg_to_patch_in"][idx][frame_idx]), "viridis"),
            (norm01(cache["reg_to_patch_max"][idx][frame_idx]), "viridis"),
            (norm01(cache["reg_to_patch_same"][idx][frame_idx]), "viridis"),
            (norm01(cache["cam_to_patch_in"][idx][frame_idx]), "viridis"),
        ]
        for c, (img, cmap) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(f"L{idx}", fontsize=9, rotation=0, labelpad=18, va="center")

    fig.suptitle(f"{cache['scene']} — Register & camera attention (frame {frame_idx})", fontsize=12, y=0.998)
    fig.tight_layout(rect=[0, 0, 1, 0.994])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

    # Stacked bar chart showing where the 16 register tokens place their attention mass (sequence mean).
    x = np.arange(len(layers))
    m_cam = np.array([cache["reg_stats"][i]["cam"] for i in layers])
    m_reg = np.array([cache["reg_stats"][i]["reg"] for i in layers])
    m_pat = np.array([cache["reg_stats"][i]["patch"] for i in layers])

    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(x, m_pat, label="to patches")
    ax.bar(x, m_reg, bottom=m_pat, label="to registers")
    ax.bar(x, m_cam, bottom=m_pat + m_reg, label="to camera")
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}" for i in layers])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Attention mass share")
    ax.set_title(f"{cache['scene']} — Where the 16 registers attend (sequence mean, 19 global layers)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path.with_name("02b_register_mass.png"), dpi=130)
    plt.close(fig)


def plot_register_only_blocks(cache: dict, out_path: Path) -> None:
    """Plot frame-to-frame attention heatmaps for the 5 register-only blocks.

    Args:
        cache: probe dictionary loaded from `probe_cache.pt`.
        out_path: destination path for the PNG figure.
    """
    indices = cache["reg_block_indices"]
    fig, axes = plt.subplots(1, len(indices), figsize=(3.4 * len(indices), 3.2), squeeze=False)
    for c, idx in enumerate(indices):
        ax = axes[0, c]
        mat = cache["reg_block_attn"][idx].numpy()
        im = ax.imshow(mat, cmap="magma", aspect="auto")
        ax.set_title(f"Block {idx} (register)\ncam={cache['reg_block_cam_mass'][idx]:.2f}", fontsize=9)
        ax.set_xlabel("Source frame s")
        if c == 0:
            ax.set_ylabel("Reference frame t")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"{cache['scene']} — 5 register-only blocks (frame-to-frame attention)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_auc_curves(cache: dict, out_path: Path) -> None:
    """Plot per-layer ROC-AUC curves (mean ± std across frames) and enrichment.

    Args:
        cache: probe dictionary loaded from `probe_cache.pt` (must include `gt_patch`).
        out_path: destination path for the PNG figure.
    """
    layers = cache["global_indices"]
    gt_patch = cache["gt_patch"]
    x = np.arange(len(layers))

    specs = [
        ("1 - S_KK", {i: cache["layer_maps"][i]["S_KK"] for i in layers}, True),
        ("V_QK", {i: cache["layer_maps"][i]["V_QK"] for i in layers}, False),
        ("1 - S_QQ", {i: cache["layer_maps"][i]["S_QQ"] for i in layers}, True),
        ("S_QQ", {i: cache["layer_maps"][i]["S_QQ"] for i in layers}, False),
        ("1 - V_QQ", {i: cache["layer_maps"][i]["V_QQ"] for i in layers}, True),
        ("reg→patch (in)", cache["reg_to_patch_in"], False),
        ("cam→patch (in)", cache["cam_to_patch_in"], False),
        ("reg→patch (same)", cache["reg_to_patch_same"], False),
        ("reg→patch (max)", cache["reg_to_patch_max"], False),
    ]

    fig, ax = plt.subplots(figsize=(11, 5))
    print(f"\n=== Mean ± Std per-frame ROC-AUC ({cache['scene']}) ===")
    for name, maps, inv in specs:
        means, stds = compute_layer_auc_stats(maps, gt_patch, invert=inv)
        ls = "--" if "→" in name else "-"
        ax.plot(x, means, marker="o", linestyle=ls, label=name)
        top3 = sorted(zip(layers, means, stds), key=lambda kv: -kv[1])[:3]
        top_str = ", ".join(f"L{l}:{m:.3f}±{s:.2f}" for l, m, s in top3)
        print(f"  {name:18s} | Top-3: {top_str}")

    print(f"\n=== Dynamic enrichment mean ± std (attn_dyn / frac_dyn) ({cache['scene']}) ===")
    for name, maps in [
        ("reg→patch (in)", cache["reg_to_patch_in"]),
        ("reg→patch (same)", cache["reg_to_patch_same"]),
        ("cam→patch (in)", cache["cam_to_patch_in"]),
    ]:
        means, stds = compute_layer_enrichment(maps, gt_patch)
        top3 = sorted(zip(layers, means, stds), key=lambda kv: -kv[1])[:3]
        print(f"  {name:18s} | Top-3: " + ", ".join(f"L{l}:{m:.2f}±{s:.2f}x" for l, m, s in top3))

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}" for i in layers])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("ROC-AUC (mean across all frames)")
    ax.set_title(f"{cache['scene']} — Dynamic vs. static separability per layer")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_pair_grid(
    pair_maps: dict[str, dict[int, torch.Tensor]],
    available_pairs: list[str],
    layers: list[int],
    rgb: np.ndarray,
    gt_px: np.ndarray | None,
    frame_idx: int,
    title: str,
    out_path: Path,
    interpolation: str = "nearest",
) -> None:
    """Plot a VGGT4D Fig. 7/8 style grid across all global layers (no sign inversion).

    Args:
        pair_maps: pair name -> layer index -> `[S, n_h, n_w]` tensor.
        available_pairs: ordered subset of `PAIR_NAMES` to plot.
        layers: ordered list of global layer indices.
        rgb: RGB frame `[H, W, 3]` uint8.
        gt_px: optional binary GT mask `[H, W]` float32.
        frame_idx: index of the frame to display.
        title: figure suptitle.
        out_path: destination path for the PNG figure.
        interpolation: matplotlib `imshow` interpolation mode for score maps.
    """
    has_gt = gt_px is not None
    col_titles = [PAIR_TITLES[p] for p in available_pairs] + ["RGB"] + (["GT"] if has_gt else [])
    n_cols = len(col_titles)
    rgb_col = len(available_pairs)
    gt_col = rgb_col + 1

    fig, axes = plt.subplots(len(layers), n_cols, figsize=(2.25 * n_cols, 1.45 * len(layers)), squeeze=False)
    for r, idx in enumerate(layers):
        for c, pair in enumerate(available_pairs):
            ax = axes[r, c]
            ax.imshow(pair_maps[pair][idx][frame_idx].float().numpy(), cmap="viridis", interpolation=interpolation)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10)
            if c == 0:
                ax.set_ylabel(f"L{idx}", fontsize=9, rotation=0, labelpad=18, va="center")

        ax_rgb = axes[r, rgb_col]
        ax_rgb.imshow(rgb)
        ax_rgb.set_xticks([])
        ax_rgb.set_yticks([])
        if r == 0:
            ax_rgb.set_title("RGB", fontsize=10)

        if has_gt:
            ax_gt = axes[r, gt_col]
            ax_gt.imshow(gt_px, cmap="gray", interpolation="nearest")
            ax_gt.set_xticks([])
            ax_gt.set_yticks([])
            if r == 0:
                ax_gt.set_title("GT", fontsize=10)

    fig.suptitle(title, fontsize=13, y=0.996)
    fig.tight_layout(rect=[0, 0, 1, 0.991])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_raw_gram_auc_curves(
    mean_maps: dict[str, dict[int, torch.Tensor]],
    std_maps: dict[str, dict[int, torch.Tensor]],
    available_pairs: list[str],
    layers: list[int],
    gt_patch: torch.Tensor,
    scene: str,
    out_path: Path,
) -> None:
    """Plot un-inverted ROC-AUC curves (mean ± std across frames) for Gram pairs.

    Values near 1.0 indicate dynamic patches are bright in viridis; values near
    0.0 indicate dynamic patches are dark (invert with `1 - map`).

    Args:
        mean_maps: pair name -> layer index -> `[S, n_h, n_w]` Mean maps.
        std_maps: pair name -> layer index -> `[S, n_h, n_w]` Std maps.
        available_pairs: ordered subset of `PAIR_NAMES`.
        layers: ordered list of global layer indices.
        gt_patch: float tensor `[S, n_h, n_w]` of dynamic pixel fractions.
        scene: sequence name for titles and logs.
        out_path: destination path for the PNG figure.
    """
    x = np.arange(len(layers))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)

    for ax, source_maps, label in [
        (axes[0], mean_maps, "Global Mean Map (raw ROC-AUC)"),
        (axes[1], std_maps, "Global Std Map (raw ROC-AUC)"),
    ]:
        print(f"\n=== {label} ({scene}, mean ± std across frames) ===")
        for pair in available_pairs:
            means_l, stds_l = compute_layer_auc_stats(source_maps[pair], gt_patch, invert=False)
            means = np.asarray(means_l, dtype=np.float64)
            stds = np.asarray(stds_l, dtype=np.float64)
            line, = ax.plot(x, means, marker="o", label=PAIR_TITLES[pair])
            ax.fill_between(
                x,
                np.clip(means - stds, 0.0, 1.0),
                np.clip(means + stds, 0.0, 1.0),
                color=line.get_color(),
                alpha=0.14,
            )
            valid = [(l, m, s) for l, m, s in zip(layers, means, stds) if not np.isnan(m)]
            top_pos = ", ".join(f"L{l}:{m:.3f}±{s:.2f}" for l, m, s in sorted(valid, key=lambda kv: -kv[1])[:3])
            top_neg = ", ".join(f"L{l}:{m:.3f}±{s:.2f}" for l, m, s in sorted(valid, key=lambda kv: kv[1])[:3])
            print(f"  {pair} | High(->1): {top_pos}  ||  Low(->0): {top_neg}")

        ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"L{i}" for i in layers], rotation=45)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(label)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)

    axes[0].set_ylabel("Raw ROC-AUC (no sign inversion)")
    fig.suptitle(f"{scene} — Raw Gram-pair separability (shaded = ±1 std across frames)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def aggregate_scenes(
    aggregate_dir: Path,
    out_dir: Path,
    device: torch.device,
    compute_kq: bool = True,
) -> None:
    """Aggregate probe statistics across all probed scenes with equal scene weight.

    Args:
        aggregate_dir: root directory containing `<scene>/probe_cache.pt`.
        out_dir: destination directory for aggregated summary plots.
        device: device used if `KQ` needs to be computed from `tokens_qk/`.
        compute_kq: whether to load/compute `KQ` maps.

    Raises:
        FileNotFoundError: if no `probe_cache.pt` files are found under `aggregate_dir`.
    """
    cache_paths = sorted(aggregate_dir.glob("*/probe_cache.pt"))
    if not cache_paths:
        raise FileNotFoundError(f"No */probe_cache.pt found under {aggregate_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    ref_layers: list[int] | None = None
    mass_cam_rows, mass_reg_rows, mass_pat_rows = [], [], []
    raw_mean_rows: dict[str, list[list[float]]] = {p: [] for p in PAIR_NAMES}
    raw_std_rows: dict[str, list[list[float]]] = {p: [] for p in PAIR_NAMES}
    reg_auc_rows: dict[str, list[list[float]]] = {
        "reg→patch (in)": [],
        "reg→patch (same)": [],
        "reg→patch (max)": [],
        "cam→patch (in)": [],
    }
    enr_rows: dict[str, list[list[float]]] = {
        "reg→patch (in)": [],
        "reg→patch (same)": [],
        "cam→patch (in)": [],
    }
    gt_scenes = 0

    for cp in cache_paths:
        cache = torch.load(str(cp), map_location="cpu", weights_only=False)
        layers: list[int] = cache["global_indices"]
        if ref_layers is None:
            ref_layers = layers
        elif layers != ref_layers:
            print(f"Skipping {cache['scene']}: layer mismatch ({layers} != {ref_layers})")
            continue

        mass_cam_rows.append([cache["reg_stats"][i]["cam"] for i in layers])
        mass_reg_rows.append([cache["reg_stats"][i]["reg"] for i in layers])
        mass_pat_rows.append([cache["reg_stats"][i]["patch"] for i in layers])

        if "gt_patch" not in cache:
            continue
        gt_scenes += 1
        gt_patch = cache["gt_patch"]
        mean_maps, std_maps, available_pairs = load_pair_maps(cache, cp.parent, device, compute_kq=compute_kq)

        for pair in available_pairs:
            m_means, _ = compute_layer_auc_stats(mean_maps[pair], gt_patch, invert=False)
            s_means, _ = compute_layer_auc_stats(std_maps[pair], gt_patch, invert=False)
            raw_mean_rows[pair].append(m_means)
            raw_std_rows[pair].append(s_means)

        for name, key in [
            ("reg→patch (in)", "reg_to_patch_in"),
            ("reg→patch (same)", "reg_to_patch_same"),
            ("reg→patch (max)", "reg_to_patch_max"),
            ("cam→patch (in)", "cam_to_patch_in"),
        ]:
            m_means, _ = compute_layer_auc_stats(cache[key], gt_patch, invert=False)
            reg_auc_rows[name].append(m_means)

        for name, key in [
            ("reg→patch (in)", "reg_to_patch_in"),
            ("reg→patch (same)", "reg_to_patch_same"),
            ("cam→patch (in)", "cam_to_patch_in"),
        ]:
            e_means, _ = compute_layer_enrichment(cache[key], gt_patch)
            enr_rows[name].append(e_means)

    assert ref_layers is not None
    x = np.arange(len(ref_layers))

    # 1) Register attention mass share averaged across all scenes
    m_pat, _, n_mass = nan_mean_std_axis0(mass_pat_rows)
    m_reg, _, _ = nan_mean_std_axis0(mass_reg_rows)
    m_cam, _, _ = nan_mean_std_axis0(mass_cam_rows)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(x, m_pat, label="to patches")
    ax.bar(x, m_reg, bottom=m_pat, label="to registers")
    ax.bar(x, m_cam, bottom=m_pat + m_reg, label="to camera")
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}" for i in ref_layers])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Mean attention mass share")
    ax.set_title(f"Register attention mass across {n_mass} scenes (equal scene weight)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "agg_03_register_mass.png", dpi=140)
    plt.close(fig)

    if gt_scenes == 0:
        print(f"Aggregated {n_mass} scenes (no GT masks found). Saved register mass plot to {out_dir}")
        return

    # 2) Raw Gram-pair ROC-AUC across scenes (mean ± std across scenes)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9), sharey=True)
    for ax, rows_dict, label in [
        (axes[0], raw_mean_rows, "Global Mean Map (raw ROC-AUC)"),
        (axes[1], raw_std_rows, "Global Std Map (raw ROC-AUC)"),
    ]:
        print(f"\n=== AGGREGATE {label} (equal weight over scenes) ===")
        for pair in PAIR_NAMES:
            mean, std, n_p = nan_mean_std_axis0(rows_dict[pair])
            if n_p == 0:
                continue
            line, = ax.plot(x, mean, marker="o", label=f"{PAIR_TITLES[pair]} (n={n_p})")
            ax.fill_between(
                x,
                np.clip(mean - std, 0.0, 1.0),
                np.clip(mean + std, 0.0, 1.0),
                color=line.get_color(),
                alpha=0.14,
            )
            valid = [(l, m, s) for l, m, s in zip(ref_layers, mean, std) if not np.isnan(m)]
            top_pos = ", ".join(f"L{l}:{m:.3f}±{s:.2f}" for l, m, s in sorted(valid, key=lambda kv: -kv[1])[:3])
            top_neg = ", ".join(f"L{l}:{m:.3f}±{s:.2f}" for l, m, s in sorted(valid, key=lambda kv: kv[1])[:3])
            print(f"  {pair} (n={n_p}) | High(->1): {top_pos}  ||  Low(->0): {top_neg}")

        ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"L{i}" for i in ref_layers], rotation=45)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(label)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)

    axes[0].set_ylabel("Raw ROC-AUC (mean across scenes)")
    fig.suptitle(f"Multi-scene raw Gram-pair separability (shaded = ±1 std across {gt_scenes} scenes)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "agg_01_raw_gram_auc.png", dpi=140)
    plt.close(fig)

    # 3) Register & camera ROC-AUC + dynamic enrichment across scenes
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    print(f"\n=== AGGREGATE Register/Camera ROC-AUC & Enrichment (n={gt_scenes} scenes) ===")
    for name, rows in reg_auc_rows.items():
        mean, std, _ = nan_mean_std_axis0(rows)
        line, = axes[0].plot(x, mean, marker="o", label=name)
        axes[0].fill_between(
            x,
            np.clip(mean - std, 0.0, 1.0),
            np.clip(mean + std, 0.0, 1.0),
            color=line.get_color(),
            alpha=0.14,
        )
        valid = [(l, m, s) for l, m, s in zip(ref_layers, mean, std) if not np.isnan(m)]
        top_pos = ", ".join(f"L{l}:{m:.3f}±{s:.2f}" for l, m, s in sorted(valid, key=lambda kv: -kv[1])[:3])
        print(f"  AUC {name:16s} | Top-3: {top_pos}")

    axes[0].axhline(0.5, color="gray", linestyle=":", linewidth=1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"L{i}" for i in ref_layers], rotation=45)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Register/Camera ROC-AUC (mean ± std across scenes)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5)

    for name, rows in enr_rows.items():
        mean, std, _ = nan_mean_std_axis0(rows)
        line, = axes[1].plot(x, mean, marker="o", label=name)
        axes[1].fill_between(
            x,
            np.maximum(0.0, mean - std),
            mean + std,
            color=line.get_color(),
            alpha=0.14,
        )
        valid = [(l, m, s) for l, m, s in zip(ref_layers, mean, std) if not np.isnan(m)]
        top_pos = ", ".join(f"L{l}:{m:.2f}±{s:.2f}x" for l, m, s in sorted(valid, key=lambda kv: -kv[1])[:3])
        print(f"  ENR {name:16s} | Top-3: {top_pos}")

    axes[1].axhline(1.0, color="gray", linestyle=":", linewidth=1)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"L{i}" for i in ref_layers], rotation=45)
    axes[1].set_ylabel("Dynamic enrichment (attn_dyn / frac_dyn)")
    axes[1].set_title("Register/Camera enrichment (mean ± std across scenes)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.5)

    fig.suptitle(f"Multi-scene register & camera diagnostics (n={gt_scenes} scenes)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "agg_02_register_camera_auc_enrichment.png", dpi=140)
    plt.close(fig)
    print(f"Saved multi-scene summary plots to {out_dir}")


def main() -> None:
    """Parse CLI arguments and run single-scene or multi-scene visualizations."""
    parser = argparse.ArgumentParser(
        description="Generate single-scene or multi-scene diagnostic plots from VGGT-Omega probe caches."
    )
    parser.add_argument(
        "--cache",
        type=str,
        default=None,
        help="Single scene cache path (e.g. outputs/vggt_omega_probe/camel/probe_cache.pt)",
    )
    parser.add_argument(
        "--aggregate_dir",
        type=str,
        default=None,
        help="Root directory containing multiple <scene>/probe_cache.pt folders",
    )
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory for --aggregate_dir")
    parser.add_argument("--frame_idx", type=int, default=-1, help="Frame index for spatial grids (-1 = middle)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument(
        "--interpolation",
        type=str,
        default="nearest",
        choices=["nearest", "bilinear"],
        help="Display interpolation for Fig. 7/8 style Gram-pair grids",
    )
    parser.add_argument(
        "--no_kq",
        action="store_true",
        help="Skip loading/computing K_ref Q_src^T from tokens_qk/",
    )
    args = parser.parse_args()

    if (args.cache is None) == (args.aggregate_dir is None):
        parser.error("Provide exactly one of --cache or --aggregate_dir.")

    device = pick_device(args.device)

    if args.aggregate_dir is not None:
        agg_dir = Path(args.aggregate_dir)
        out_dir = Path(args.out_dir) if args.out_dir is not None else (agg_dir / "_summary")
        aggregate_scenes(agg_dir, out_dir, device=device, compute_kq=not args.no_kq)
        return

    cache_path = Path(args.cache)
    cache = torch.load(str(cache_path), map_location="cpu", weights_only=False)
    out_dir = cache_path.parent
    n_frames = cache["images_uint8"].shape[0]
    frame_idx = n_frames // 2 if args.frame_idx < 0 else min(args.frame_idx, n_frames - 1)

    plot_global_gram_grid(cache, frame_idx, out_dir / "01_global_layers_gram.png")
    plot_registers_global(cache, frame_idx, out_dir / "02_registers_global_layers.png")
    plot_register_only_blocks(cache, out_dir / "03_register_only_blocks.png")
    if "gt_patch" in cache:
        plot_auc_curves(cache, out_dir / "04_layer_auc_curves.png")

    mean_maps, std_maps, available_pairs = load_pair_maps(cache, out_dir, device=device, compute_kq=not args.no_kq)
    rgb = cache["images_uint8"][frame_idx]
    gt_px = cache["gt_px"][frame_idx].numpy() if "gt_px" in cache else None
    plot_pair_grid(
        mean_maps,
        available_pairs,
        cache["global_indices"],
        rgb,
        gt_px,
        frame_idx,
        f"{cache['scene']} — Global Mean Map (Fig. 7 style, frame {frame_idx})",
        out_dir / "05a_global_mean_map.png",
        interpolation=args.interpolation,
    )
    plot_pair_grid(
        std_maps,
        available_pairs,
        cache["global_indices"],
        rgb,
        gt_px,
        frame_idx,
        f"{cache['scene']} — Global Std Map (Fig. 8 style, frame {frame_idx})",
        out_dir / "05b_global_std_map.png",
        interpolation=args.interpolation,
    )
    if "gt_patch" in cache:
        plot_raw_gram_auc_curves(
            mean_maps,
            std_maps,
            available_pairs,
            cache["global_indices"],
            cache["gt_patch"],
            cache["scene"],
            out_dir / "05c_gram_pairs_auc_curves.png",
        )

    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()