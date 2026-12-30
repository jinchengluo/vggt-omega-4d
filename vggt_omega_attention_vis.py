"""Visualize cached VGGT-Omega Gram statistics (and optional register diagnostics).

Single-scene mode always generates VGGT4D Fig. 7/8 style raw Gram-pair grids
(`05a` and `05b`), plus `05c` when GT masks are available. Multi-scene mode
aggregates raw Gram-pair ROC-AUC across scenes with equal scene weight.
Pass `--registers` in either mode to also generate register/camera diagnostics.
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
REG_AUC_SPECS = (
    ("reg→patch (in)", "reg_to_patch_in"),
    ("reg→patch (same)", "reg_to_patch_same"),
    ("reg→patch (max)", "reg_to_patch_max"),
    ("cam→patch (in)", "cam_to_patch_in"),
)
REG_ENR_SPECS = (
    ("reg→patch (in)", "reg_to_patch_in"),
    ("reg→patch (same)", "reg_to_patch_same"),
    ("cam→patch (in)", "cam_to_patch_in"),
)


def compute_layer_auc_stats(
    maps_by_layer: dict[int, torch.Tensor],
    layers: list[int],
    gt_patch: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-layer mean and std of raw (un-inverted) frame-level ROC-AUC."""
    gt_bin = (gt_patch.numpy() >= 0.5).astype(np.int32)
    means = np.full(len(layers), np.nan, dtype=np.float64)
    stds = np.full(len(layers), np.nan, dtype=np.float64)

    for i, idx in enumerate(layers):
        arr = maps_by_layer[idx].float().numpy()
        vals = []
        for t in range(gt_bin.shape[0]):
            y = gt_bin[t].ravel()
            if y.min() == y.max():
                continue
            vals.append(float(roc_auc_score(y, arr[t].ravel())))
        if vals:
            means[i] = float(np.mean(vals))
            stds[i] = float(np.std(vals))
    return means, stds


def compute_layer_enrichment(
    maps_by_layer: dict[int, torch.Tensor],
    layers: list[int],
    gt_patch: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-layer mean and std of dynamic enrichment (`attn_dyn / frac_dyn`)."""
    gt_bin = gt_patch.numpy() >= 0.5
    means = np.full(len(layers), np.nan, dtype=np.float64)
    stds = np.full(len(layers), np.nan, dtype=np.float64)

    for i, idx in enumerate(layers):
        arr = maps_by_layer[idx].float().numpy()
        vals = []
        for t in range(gt_bin.shape[0]):
            mask = gt_bin[t]
            dyn_frac = float(mask.mean())
            if dyn_frac == 0.0 or dyn_frac == 1.0:
                continue
            a = arr[t]
            attn_on_dyn = float(a[mask].sum() / (a.sum() + 1e-12))
            vals.append(attn_on_dyn / dyn_frac)
        if vals:
            means[i] = float(np.mean(vals))
            stds[i] = float(np.std(vals))
    return means, stds


def nan_mean_std_axis0(rows: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute NaN-safe mean and std along axis 0 without all-NaN warnings."""
    if not rows:
        return np.array([]), np.array([]), 0
    arr = np.asarray(rows, dtype=np.float64)
    mean = np.full(arr.shape[1], np.nan, dtype=np.float64)
    std = np.full(arr.shape[1], np.nan, dtype=np.float64)
    valid_cols = ~np.all(np.isnan(arr), axis=0)
    if np.any(valid_cols):
        mean[valid_cols] = np.nanmean(arr[:, valid_cols], axis=0)
        std[valid_cols] = np.nanstd(arr[:, valid_cols], axis=0)
    return mean, std, arr.shape[0]


def extract_pair_maps(
    cache: dict,
) -> tuple[dict[str, dict[int, torch.Tensor]], dict[str, dict[int, torch.Tensor]], list[str]]:
    """Extract Mean (`S_*`) and Std (`V_*`) Gram maps stored by `vggt_omega_probe.py`."""
    layers: list[int] = cache["global_indices"]
    layer_maps = cache["layer_maps"]
    available = [
        p
        for p in PAIR_NAMES
        if all(f"S_{p}" in layer_maps[i] and f"V_{p}" in layer_maps[i] for i in layers)
    ]
    missing = [p for p in PAIR_NAMES if p not in available]
    if missing:
        print(
            f"Warning: {cache.get('scene', '?')} is missing Gram pair(s) {missing} "
            "(re-run vggt_omega_probe.py for complete caches)."
        )
    mean_maps = {p: {i: layer_maps[i][f"S_{p}"] for i in layers} for p in available}
    std_maps = {p: {i: layer_maps[i][f"V_{p}"] for i in layers} for p in available}
    return mean_maps, std_maps, available


def format_top3(
    layers: list[int],
    means: np.ndarray,
    stds: np.ndarray,
    descending: bool = True,
    fmt: str = ".3f",
    suffix: str = "",
) -> str:
    """Format the top-3 non-NaN layers by mean score."""
    valid = [(l, m, s) for l, m, s in zip(layers, means, stds) if not np.isnan(m)]
    if not valid:
        return "n/a"
    top = sorted(valid, key=lambda kv: -kv[1] if descending else kv[1])[:3]
    return ", ".join(f"L{l}:{m:{fmt}}±{s:.2f}{suffix}" for l, m, s in top)


def plot_layer_grid(
    panels: list[tuple[str, list[np.ndarray], str | None, str | None]],
    layers: list[int],
    title: str,
    out_path: Path,
    col_width: float = 2.25,
) -> None:
    """Plot a `[n_layers, n_cols]` grid from `(title, images, cmap, interpolation)` columns."""
    n_rows, n_cols = len(layers), len(panels)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(col_width * n_cols, 1.45 * n_rows), squeeze=False
    )
    for c, (col_title, col_imgs, cmap, interp) in enumerate(panels):
        for r, idx in enumerate(layers):
            ax = axes[r, c]
            ax.imshow(col_imgs[r], cmap=cmap, interpolation=interp)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_title, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"L{idx}", fontsize=9, rotation=0, labelpad=18, va="center")

    fig.suptitle(title, fontsize=13, y=0.996)
    fig.tight_layout(rect=[0, 0, 1, 0.991])
    fig.savefig(out_path, dpi=150)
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
    """Plot a VGGT4D Fig. 7/8 style grid across all global layers (no sign inversion)."""
    panels: list[tuple[str, list[np.ndarray], str | None, str | None]] = [
        (
            PAIR_TITLES[p],
            [pair_maps[p][idx][frame_idx].float().numpy() for idx in layers],
            "viridis",
            interpolation,
        )
        for p in available_pairs
    ]
    panels.append(("RGB", [rgb] * len(layers), None, None))
    if gt_px is not None:
        panels.append(("GT", [gt_px] * len(layers), "gray", "nearest"))
    plot_layer_grid(panels, layers, title, out_path)


def plot_pair_auc_panels(
    mean_stats: dict[str, tuple[np.ndarray, np.ndarray, int | None]],
    std_stats: dict[str, tuple[np.ndarray, np.ndarray, int | None]],
    layers: list[int],
    suptitle: str,
    ylabel: str,
    log_tag: str,
    out_path: Path,
) -> None:
    """Plot un-inverted Gram-pair ROC-AUC curves (`05c` single-scene and `agg_01` aggregate)."""
    x = np.arange(len(layers))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9), sharey=True)

    for ax, stats_dict, panel_title in (
        (axes[0], mean_stats, "Global Mean Map (raw ROC-AUC)"),
        (axes[1], std_stats, "Global Std Map (raw ROC-AUC)"),
    ):
        print(f"\n=== {log_tag} {panel_title} ===")
        for pair in PAIR_NAMES:
            if pair not in stats_dict:
                continue
            means, stds, count = stats_dict[pair]
            if means.size == 0 or (count is not None and count == 0):
                continue
            label = f"{PAIR_TITLES[pair]} (n={count})" if count is not None else PAIR_TITLES[pair]
            (line,) = ax.plot(x, means, marker="o", label=label)
            ax.fill_between(
                x,
                np.clip(means - stds, 0.0, 1.0),
                np.clip(means + stds, 0.0, 1.0),
                color=line.get_color(),
                alpha=0.14,
            )
            tag = f"{pair} (n={count})" if count is not None else pair
            print(
                f"  {tag:10s} | High(->1): {format_top3(layers, means, stds, True)}  "
                f"||  Low(->0): {format_top3(layers, means, stds, False)}"
            )

        ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"L{i}" for i in layers], rotation=45)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(panel_title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)

    axes[0].set_ylabel(ylabel)
    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_register_mass_bars(
    m_pat: np.ndarray,
    m_reg: np.ndarray,
    m_cam: np.ndarray,
    layers: list[int],
    title: str,
    ylabel: str,
    out_path: Path,
) -> None:
    """Plot stacked attention mass share for the register tokens (`02b` and `agg_03`)."""
    x = np.arange(len(layers))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(x, m_pat, label="to patches")
    ax.bar(x, m_reg, bottom=m_pat, label="to registers")
    ax.bar(x, m_cam, bottom=m_pat + m_reg, label="to camera")
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}" for i in layers])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_register_metrics_panels(
    auc_stats: dict[str, tuple[np.ndarray, np.ndarray]],
    enr_stats: dict[str, tuple[np.ndarray, np.ndarray]],
    layers: list[int],
    suptitle: str,
    spread_label: str,
    log_tag: str,
    out_path: Path,
) -> None:
    """Plot register/camera ROC-AUC and dynamic enrichment panels (`02c` and `agg_02`)."""
    x = np.arange(len(layers))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    print(f"\n=== {log_tag} Register/Camera ROC-AUC & Enrichment ===")

    for ax, stats_dict, ref_y, ylim, ylabel, title, fmt, suffix, log_prefix in (
        (
            axes[0], auc_stats, 0.5, (0.0, 1.0), "ROC-AUC",
            f"Register/Camera ROC-AUC ({spread_label})", ".3f", "", "AUC",
        ),
        (
            axes[1], enr_stats, 1.0, None, "Dynamic enrichment (attn_dyn / frac_dyn)",
            f"Register/Camera enrichment ({spread_label})", ".2f", "x", "ENR",
        ),
    ):
        for name, (means, stds) in stats_dict.items():
            if means.size == 0:
                continue
            (line,) = ax.plot(x, means, marker="o", label=name)
            low = np.clip(means - stds, 0.0, 1.0) if ylim else np.maximum(0.0, means - stds)
            high = np.clip(means + stds, 0.0, 1.0) if ylim else means + stds
            ax.fill_between(x, low, high, color=line.get_color(), alpha=0.14)
            print(
                f"  {log_prefix} {name:16s} | "
                f"Top-3: {format_top3(layers, means, stds, True, fmt=fmt, suffix=suffix)}"
            )
        ax.axhline(ref_y, color="gray", linestyle=":", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"L{i}" for i in layers], rotation=45)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)

    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_registers_single_scene(
    cache: dict,
    frame_idx: int,
    out_dir: Path,
    interpolation: str = "nearest",
) -> None:
    """Plot optional register & camera diagnostics for one scene (`02`, `02b`, `02c`)."""
    layers: list[int] = cache["global_indices"]
    rgb = cache["images_uint8"][frame_idx]
    gt_px = cache["gt_px"][frame_idx].numpy() if "gt_px" in cache else None

    panels: list[tuple[str, list[np.ndarray], str | None, str | None]] = [
        ("RGB", [rgb] * len(layers), None, None)
    ]
    if gt_px is not None:
        panels.append(("GT", [gt_px] * len(layers), "gray", "nearest"))
    for title, key in (
        ("reg→patch\n(mean in)", "reg_to_patch_in"),
        ("reg→patch\n(max in)", "reg_to_patch_max"),
        ("reg→patch\n(same frame)", "reg_to_patch_same"),
        ("cam→patch\n(mean in)", "cam_to_patch_in"),
    ):
        panels.append(
            (title, [cache[key][idx][frame_idx].float().numpy() for idx in layers], "viridis", interpolation)
        )

    plot_layer_grid(
        panels,
        layers,
        f"{cache['scene']} — Register & camera attention (frame {frame_idx})",
        out_dir / "registers_global_layers.png",
        col_width=2.2,
    )
    plot_register_mass_bars(
        np.array([cache["reg_stats"][i]["patch"] for i in layers]),
        np.array([cache["reg_stats"][i]["reg"] for i in layers]),
        np.array([cache["reg_stats"][i]["cam"] for i in layers]),
        layers,
        f"{cache['scene']} — Where the {cache['n_reg']} registers attend (sequence mean, {len(layers)} global layers)",
        "Attention mass share",
        out_dir / "register_mass.png",
    )

    if "gt_patch" in cache:
        gt_patch = cache["gt_patch"]
        auc_stats = {n: compute_layer_auc_stats(cache[k], layers, gt_patch) for n, k in REG_AUC_SPECS}
        enr_stats = {n: compute_layer_enrichment(cache[k], layers, gt_patch) for n, k in REG_ENR_SPECS}
        plot_register_metrics_panels(
            auc_stats,
            enr_stats,
            layers,
            f"{cache['scene']} — Register & camera diagnostics",
            "mean ± std across frames",
            cache["scene"],
            out_dir / "register_camera_auc_enrichment.png",
        )


def aggregate_scenes(
    aggregate_dir: Path,
    out_dir: Path,
    include_registers: bool = False,
) -> None:
    """Aggregate raw Gram-pair (and optionally register) stats with equal scene weight."""
    cache_paths = sorted(aggregate_dir.glob("*/probe_cache.pt"))
    if not cache_paths:
        raise FileNotFoundError(f"No */probe_cache.pt found under {aggregate_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    ref_layers: list[int] | None = None
    raw_mean_rows: dict[str, list[np.ndarray]] = {p: [] for p in PAIR_NAMES}
    raw_std_rows: dict[str, list[np.ndarray]] = {p: [] for p in PAIR_NAMES}
    mass_pat_rows, mass_reg_rows, mass_cam_rows = [], [], []
    reg_auc_rows: dict[str, list[np.ndarray]] = {name: [] for name, _ in REG_AUC_SPECS}
    reg_enr_rows: dict[str, list[np.ndarray]] = {name: [] for name, _ in REG_ENR_SPECS}
    gt_scenes = 0

    for cp in cache_paths:
        cache = torch.load(str(cp), map_location="cpu", weights_only=False)
        layers: list[int] = cache["global_indices"]
        if ref_layers is None:
            ref_layers = layers
        elif layers != ref_layers:
            print(f"Skipping {cache.get('scene', cp.parent.name)}: layer mismatch ({layers} != {ref_layers})")
            continue

        if include_registers:
            mass_pat_rows.append(np.array([cache["reg_stats"][i]["patch"] for i in layers]))
            mass_reg_rows.append(np.array([cache["reg_stats"][i]["reg"] for i in layers]))
            mass_cam_rows.append(np.array([cache["reg_stats"][i]["cam"] for i in layers]))

        if "gt_patch" not in cache:
            continue
        gt_scenes += 1
        gt_patch = cache["gt_patch"]
        mean_maps, std_maps, available = extract_pair_maps(cache)

        for pair in available:
            raw_mean_rows[pair].append(compute_layer_auc_stats(mean_maps[pair], layers, gt_patch)[0])
            raw_std_rows[pair].append(compute_layer_auc_stats(std_maps[pair], layers, gt_patch)[0])

        if include_registers:
            for name, key in REG_AUC_SPECS:
                reg_auc_rows[name].append(compute_layer_auc_stats(cache[key], layers, gt_patch)[0])
            for name, key in REG_ENR_SPECS:
                reg_enr_rows[name].append(compute_layer_enrichment(cache[key], layers, gt_patch)[0])

    assert ref_layers is not None

    if include_registers and mass_pat_rows:
        m_pat, _, n_mass = nan_mean_std_axis0(mass_pat_rows)
        m_reg, _, _ = nan_mean_std_axis0(mass_reg_rows)
        m_cam, _, _ = nan_mean_std_axis0(mass_cam_rows)
        plot_register_mass_bars(
            m_pat,
            m_reg,
            m_cam,
            ref_layers,
            f"Register attention mass across {n_mass} scenes (equal scene weight)",
            "Mean attention mass share",
            out_dir / "agg_register_mass.png",
        )

    if gt_scenes == 0:
        hint = "" if include_registers else " Pass --registers to plot register mass without GT."
        print(f"No GT masks found across {len(cache_paths)} scenes.{hint}")
        return

    mean_stats = {p: nan_mean_std_axis0(raw_mean_rows[p]) for p in PAIR_NAMES if raw_mean_rows[p]}
    std_stats = {p: nan_mean_std_axis0(raw_std_rows[p]) for p in PAIR_NAMES if raw_std_rows[p]}
    plot_pair_auc_panels(
        mean_stats,
        std_stats,
        ref_layers,
        f"Multi-scene raw Gram-pair separability (shaded = ±1 std across {gt_scenes} scenes)",
        "Raw ROC-AUC (mean across scenes)",
        "AGGREGATE",
        out_dir / "agg_raw_gram_auc.png",
    )

    if include_registers:
        auc_stats = {n: nan_mean_std_axis0(rows)[:2] for n, rows in reg_auc_rows.items()}
        enr_stats = {n: nan_mean_std_axis0(rows)[:2] for n, rows in reg_enr_rows.items()}
        plot_register_metrics_panels(
            auc_stats,
            enr_stats,
            ref_layers,
            f"Multi-scene register & camera diagnostics (n={gt_scenes} scenes)",
            "mean ± std across scenes",
            f"AGGREGATE (n={gt_scenes} scenes)",
            out_dir / "agg_register_camera_auc_enrichment.png",
        )

    print(f"Saved multi-scene summary plots to {out_dir}")


def main() -> None:
    """Parse CLI arguments and run single-scene or multi-scene visualizations."""
    parser = argparse.ArgumentParser(
        description="Visualize VGGT-Omega raw Gram-pair maps and optional register diagnostics."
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
    parser.add_argument(
        "--interpolation",
        type=str,
        default="nearest",
        choices=["nearest", "bilinear"],
        help="Display interpolation for spatial Gram/attention grids",
    )
    parser.add_argument(
        "--registers",
        action="store_true",
        help="Also generate optional register & camera diagnostic plots (02/02b/02c or agg_02/agg_03)",
    )
    args = parser.parse_args()

    if (args.cache is None) == (args.aggregate_dir is None):
        parser.error("Provide exactly one of --cache or --aggregate_dir.")

    if args.aggregate_dir is not None:
        agg_dir = Path(args.aggregate_dir)
        out_dir = Path(args.out_dir) if args.out_dir is not None else (agg_dir / "_summary")
        aggregate_scenes(agg_dir, out_dir, include_registers=args.registers)
        return

    cache_path = Path(args.cache)
    cache = torch.load(str(cache_path), map_location="cpu", weights_only=False)
    out_dir = cache_path.parent
    layers: list[int] = cache["global_indices"]
    n_frames = cache["images_uint8"].shape[0]
    frame_idx = n_frames // 2 if args.frame_idx < 0 else min(args.frame_idx, n_frames - 1)

    mean_maps, std_maps, available = extract_pair_maps(cache)
    rgb = cache["images_uint8"][frame_idx]
    gt_px = cache["gt_px"][frame_idx].numpy() if "gt_px" in cache else None

    plot_pair_grid(
        mean_maps,
        available,
        layers,
        rgb,
        gt_px,
        frame_idx,
        f"{cache['scene']} — Global Mean Map (Fig. 7 style, frame {frame_idx})",
        out_dir / "global_mean_map.png",
        interpolation=args.interpolation,
    )
    plot_pair_grid(
        std_maps,
        available,
        layers,
        rgb,
        gt_px,
        frame_idx,
        f"{cache['scene']} — Global Std Map (Fig. 8 style, frame {frame_idx})",
        out_dir / "global_std_map.png",
        interpolation=args.interpolation,
    )

    if "gt_patch" in cache:
        gt_patch = cache["gt_patch"]
        mean_stats = {p: (*compute_layer_auc_stats(mean_maps[p], layers, gt_patch), None) for p in available}
        std_stats = {p: (*compute_layer_auc_stats(std_maps[p], layers, gt_patch), None) for p in available}
        plot_pair_auc_panels(
            mean_stats,
            std_stats,
            layers,
            f"{cache['scene']} — Raw Gram-pair separability (shaded = ±1 std across frames)",
            "Raw ROC-AUC (no sign inversion)",
            cache["scene"],
            out_dir / "gram_pairs_auc_curves.png",
        )

    if args.registers:
        plot_registers_single_scene(cache, frame_idx, out_dir, interpolation=args.interpolation)

    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()

    """
    # single sequence 
    # plot global mean and std gram statistics attention map (+ gram_pairs_auc_curves.png if GT available)

    python vggt_omega_attention_vis.py --cache outputs/vggt_omega_probe/camel/vggt_omega_probe_cache.pt

    # single sequence 
    # same as above + registers diagnostic

    python vggt_omega_attention_vis.py --cache outputs/vggt_omega_probe/camel/vggt_omega_probe_cache.pt --registers

    # multi sequences

    python vggt_omega_attention_vis.py --aggregate_dir outputs/vggt_omega_probe

    # or

    python vggt_omega_attention_vis.py --aggregate_dir outputs/vggt_omega_probe --registers
    """