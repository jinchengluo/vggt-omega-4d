import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def norm01(t: torch.Tensor) -> np.ndarray:
    x = t.float().numpy()
    return (x - x.min()) / (x.max() - x.min() + 1e-6)


def compute_layer_aucs(maps_by_layer: dict[int, torch.Tensor], gt_patch: torch.Tensor, invert: bool = False) -> list[float]:
    n_frames = gt_patch.shape[0]
    gt_bin = (gt_patch.numpy() >= 0.5).astype(np.int32)
    aucs = []
    for idx, m in maps_by_layer.items():
        vals = []
        for t in range(n_frames):
            y = gt_bin[t].ravel()
            if y.min() == y.max():
                continue
            s = m[t].float().numpy().ravel()
            if invert:
                s = -s
            vals.append(roc_auc_score(y, s))
        aucs.append(float(np.mean(vals)) if vals else float("nan"))
    return aucs


def compute_layer_enrichment(maps_by_layer: dict[int, torch.Tensor], gt_patch: torch.Tensor) -> list[float]:
    n_frames = gt_patch.shape[0]
    gt_bin = gt_patch.numpy() >= 0.5
    ratios = []
    for _, m in maps_by_layer.items():
        vals = []
        for t in range(n_frames):
            mask = gt_bin[t]
            dyn_frac = mask.mean()
            if dyn_frac == 0.0 or dyn_frac == 1.0:
                continue
            a = m[t].float().numpy()
            attn_on_dyn = a[mask].sum() / (a.sum() + 1e-12)
            vals.append(attn_on_dyn / dyn_frac)
        ratios.append(float(np.mean(vals)) if vals else float("nan"))
    return ratios


def plot_global_gram_grid(cache: dict, frame_idx: int, out_path: Path) -> None:
    layers = cache["global_indices"]
    rgb = cache["images_uint8"][frame_idx]
    has_gt = "gt_px" in cache
    gt = cache["gt_px"][frame_idx].numpy() if has_gt else None

    cols = ["RGB"] + (["GT"] if has_gt else []) + ["1 - S_KK\n(shallow)", "V_QK\n(shallow)", "1 - S_QQ\n(middle)", "S_QQ\n(deep)", "1 - V_QQ\n(deep)"]
    fig, axes = plt.subplots(len(layers), len(cols), figsize=(2.1 * len(cols), 1.45 * len(layers)), squeeze=False)

    for r, idx in enumerate(layers):
        lm = cache["layer_maps"][idx]
        panels = [
            (rgb, None),
            *(([(gt, "gray")] if has_gt else [])),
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

    fig.suptitle(f"{cache['scene']} — 19 couches globales (frame {frame_idx})", fontsize=12, y=0.998)
    fig.tight_layout(rect=[0, 0, 1, 0.994])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_registers_global(cache: dict, frame_idx: int, out_path: Path) -> None:
    layers = cache["global_indices"]
    rgb = cache["images_uint8"][frame_idx]
    cols = ["RGB", "reg→patch\n(reçue moy)", "reg→patch\n(reçue max)", "reg→patch\n(même frame)", "cam→patch\n(reçue moy)"]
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

    fig.suptitle(f"{cache['scene']} — Attention registres & caméra (frame {frame_idx})", fontsize=12, y=0.998)
    fig.tight_layout(rect=[0, 0, 1, 0.994])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

    # Bar chart de la répartition de masse d'attention des registres
    x = np.arange(len(layers))
    m_cam = np.array([cache["reg_stats"][i]["cam"] for i in layers])
    m_reg = np.array([cache["reg_stats"][i]["reg"] for i in layers])
    m_pat = np.array([cache["reg_stats"][i]["patch"] for i in layers])

    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(x, m_pat, label="vers patches")
    ax.bar(x, m_reg, bottom=m_pat, label="vers registres")
    ax.bar(x, m_cam, bottom=m_pat + m_reg, label="vers camera")
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}" for i in layers])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Part de masse d'attention")
    ax.set_title(f"{cache['scene']} — Où regardent les 16 registres (19 couches globales)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path.with_name("02b_register_mass.png"), dpi=130)
    plt.close(fig)


def plot_register_only_blocks(cache: dict, out_path: Path) -> None:
    indices = cache["reg_block_indices"]
    fig, axes = plt.subplots(1, len(indices), figsize=(3.4 * len(indices), 3.2), squeeze=False)
    for c, idx in enumerate(indices):
        ax = axes[0, c]
        mat = cache["reg_block_attn"][idx].numpy()
        im = ax.imshow(mat, cmap="magma", aspect="auto")
        ax.set_title(f"Block {idx} (register)\ncam={cache['reg_block_cam_mass'][idx]:.2f}", fontsize=9)
        ax.set_xlabel("Frame source s")
        if c == 0:
            ax.set_ylabel("Frame ref t")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"{cache['scene']} — 5 blocs register-only (attention frame-à-frame)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_auc_curves(cache: dict, out_path: Path) -> None:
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
    ]
    specs.extend([
        ("reg→patch (same)", cache["reg_to_patch_same"], False),
        ("reg→patch (max)", cache["reg_to_patch_max"], False),
    ])

    fig, ax = plt.subplots(figsize=(11, 5))
    print(f"\n=== ROC-AUC moyen par frame ({cache['scene']}) ===")
    for name, maps, inv in specs:
        aucs = compute_layer_aucs(maps, gt_patch, invert=inv)
        ls = "--" if "→" in name else "-"
        ax.plot(x, aucs, marker="o", linestyle=ls, label=name)
        top3 = sorted(zip(layers, aucs), key=lambda kv: -kv[1])[:3]
        top_str = ", ".join([f"L{l}:{v:.3f}" for l, v in top3])
        print(f"  {name:16s} | Top-3: {top_str}")

    print(f"\n=== Enrichissement dynamique (attn_dyn / frac_dyn) ({cache['scene']}) ===")
    for name, maps in [
        ("reg→patch (in)", cache["reg_to_patch_in"]),
        ("reg→patch (same)", cache["reg_to_patch_same"]),
        ("cam→patch (in)", cache["cam_to_patch_in"]),
    ]:
        enr = compute_layer_enrichment(maps, gt_patch)
        top3 = sorted(zip(layers, enr), key=lambda kv: -kv[1])[:3]
        print(f"  {name:16s} | Top-3: " + ", ".join([f"L{l}:{v:.2f}x" for l, v in top3]))

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}" for i in layers])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("ROC-AUC (moyenne par frame)")
    ax.set_title(f"{cache['scene']} — Capacité de séparation dynamique/statique par couche")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=str, required=True, help="ex: outputs/probe_vggt_omega/car-shadow/probe_cache.pt")
    parser.add_argument("--frame_idx", type=int, default=-1, help="-1 = frame du milieu")
    args = parser.parse_args()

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
    print(f"Figures générées dans {out_dir}")


if __name__ == "__main__":
    main()