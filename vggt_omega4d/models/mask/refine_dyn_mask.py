"""Training-free refinement for coarse VGGT-Omega dynamic attention maps.

Refines patch-level dynamic scores `[S, n_h, n_w]` using cosine K-Means
clustering on cached encoder features (`tokens_qk/enc_feat.pt`), bilinear
upsampling to `[S, H, W]`, adaptive/fixed thresholding, and optional
morphological cleanup.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_enc_features(enc_path: Path, expected_s: int, expected_np: int) -> torch.Tensor:
    """Load cached encoder patch features as float32 `[S, n_p, C]` on CPU.

    Args:
        enc_path: path to `tokens_qk/enc_feat.pt`.
        expected_s: expected number of frames `S`.
        expected_np: expected number of patches per frame `n_h * n_w`.

    Returns:
        Float32 tensor of shape `[S, n_p, C]`.

    Raises:
        ValueError: if the loaded tensor shape does not match `(expected_s, expected_np)`.
    """
    feat = torch.load(str(enc_path), map_location="cpu", weights_only=True).float()
    if feat.ndim == 4 and feat.shape[0] == 1:
        feat = feat.squeeze(0)
    elif feat.ndim == 2 and feat.shape[0] == expected_s * expected_np:
        feat = feat.view(expected_s, expected_np, -1)

    if feat.ndim != 3 or feat.shape[0] != expected_s or feat.shape[1] != expected_np:
        raise ValueError(
            f"Unexpected enc_feat shape {tuple(feat.shape)}; "
            f"expected ({expected_s}, {expected_np}, C)."
        )
    return feat


def kmeans_cosine_torch(
    x: torch.Tensor,
    num_clusters: int,
    n_iters: int = 20,
    seed: int = 0,
    max_fit_samples: int = 12000,
) -> torch.Tensor:
    """Run cosine K-Means with k-means++ initialization on `[N, C]` vectors.

    Args:
        x: float32 tensor of shape `[N, C]`.
        num_clusters: target number of clusters `K`.
        n_iters: maximum Lloyd iterations.
        seed: random seed for reproducible initialization.
        max_fit_samples: maximum number of vectors used to fit centroids before
            assigning all `N` vectors.

    Returns:
        Long tensor of cluster assignments with shape `[N]`.
    """
    n_samples = x.shape[0]
    k = max(1, min(num_clusters, n_samples))
    if k == 1:
        return torch.zeros(n_samples, dtype=torch.long, device=x.device)

    x_norm = F.normalize(x, dim=-1)
    if n_samples > max_fit_samples:
        step = max(1, n_samples // max_fit_samples)
        x_fit = x_norm[::step][:max_fit_samples]
    else:
        x_fit = x_norm

    n_fit = x_fit.shape[0]
    gen = torch.Generator().manual_seed(seed)

    # K-means++ initialization on cosine distance (1 - cos_sim).
    first = int(torch.randint(0, n_fit, (1,), generator=gen).item())
    centroid_indices = [first]
    min_dist = (1.0 - (x_fit @ x_fit[first])).clamp_min(0.0)
    for _ in range(1, k):
        probs = min_dist.cpu()
        total = float(probs.sum().item())
        if total <= 1e-12:
            next_idx = int(torch.randint(0, n_fit, (1,), generator=gen).item())
        else:
            next_idx = int(torch.multinomial(probs / total, 1, generator=gen).item())
        centroid_indices.append(next_idx)
        d_new = (1.0 - (x_fit @ x_fit[next_idx])).clamp_min(0.0)
        min_dist = torch.minimum(min_dist, d_new)

    centroids = x_fit[torch.tensor(centroid_indices, device=x.device)].clone()
    prev_labels: torch.Tensor | None = None

    for _ in range(n_iters):
        labels = (x_fit @ centroids.T).argmax(dim=-1)
        if prev_labels is not None and torch.equal(labels, prev_labels):
            break
        prev_labels = labels

        new_centroids = torch.zeros_like(centroids)
        new_centroids.index_add_(0, labels, x_fit)
        counts = torch.bincount(labels, minlength=k).to(x_fit.dtype)
        non_empty = counts > 0
        if non_empty.any():
            new_centroids[non_empty] /= counts[non_empty].unsqueeze(-1)
        if (~non_empty).any():
            new_centroids[~non_empty] = centroids[~non_empty]
        centroids = F.normalize(new_centroids, dim=-1)

    if x_fit is x_norm:
        return (x_norm @ centroids.T).argmax(dim=-1)
    return (x_norm @ centroids.T).argmax(dim=-1)


def _mean_score_per_cluster(scores_1d: torch.Tensor, labels: torch.Tensor, k: int) -> torch.Tensor:
    """Replace each patch score by the mean score of its assigned cluster."""
    sums = torch.zeros(k, dtype=torch.float32, device=scores_1d.device)
    sums.index_add_(0, labels, scores_1d.float())
    counts = torch.bincount(labels, minlength=k).float().clamp_min(1.0)
    return (sums / counts)[labels]


@torch.inference_mode()
def cluster_attention_maps(
    feat_map: torch.Tensor,
    dyn_maps: torch.Tensor,
    num_clusters: int = 16,
    mode: str = "per_frame",
    blend: float = 1.0,
    n_iters: int = 20,
    seed: int = 0,
    device: str = "auto",
) -> torch.Tensor:
    """Smooth dynamic patch maps via cosine K-Means clustering on encoder features.

    Args:
        feat_map: patch embeddings `[S, n_p, C]` from `enc_feat.pt`.
        dyn_maps: coarse dynamic score maps `[S, n_h, n_w]` in `[0, 1]`.
        num_clusters: number of K-Means clusters `K`.
        mode: `"per_frame"` (independent clustering per frame) or `"sequence"`
            (joint clustering across frames, scored per frame).
        blend: interpolation weight in `[0, 1]` between raw (`0.0`) and pure
            cluster-averaged (`1.0`) scores.
        n_iters: maximum K-Means iterations.
        seed: random seed.
        device: `"auto"`, `"cuda"`, or `"cpu"`.

    Returns:
        Refined float32 tensor `[S, n_h, n_w]` on CPU.
    """
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    s, n_h, n_w = dyn_maps.shape
    n_p = n_h * n_w
    feat = feat_map.to(device=dev, dtype=torch.float32)
    scores = dyn_maps.to(device=dev, dtype=torch.float32).view(s, n_p)
    smoothed = torch.empty_like(scores)

    if mode == "per_frame":
        for t in range(s):
            labels = kmeans_cosine_torch(feat[t], num_clusters, n_iters=n_iters, seed=seed + t)
            k_eff = int(labels.max().item()) + 1
            smoothed[t] = _mean_score_per_cluster(scores[t], labels, k_eff)
    elif mode == "sequence":
        labels_all = kmeans_cosine_torch(feat.reshape(s * n_p, -1), num_clusters, n_iters=n_iters, seed=seed)
        labels_2d = labels_all.view(s, n_p)
        k_eff = int(labels_all.max().item()) + 1
        for t in range(s):
            smoothed[t] = _mean_score_per_cluster(scores[t], labels_2d[t], k_eff)
    else:
        raise ValueError(f"Unknown cluster mode '{mode}'; expected 'per_frame' or 'sequence'.")

    out = ((1.0 - blend) * scores + blend * smoothed).view(s, n_h, n_w)
    return out.cpu()


def upsample_maps(maps: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Bilinearly upsample `[S, n_h, n_w]` maps to pixel resolution `[S, H, W]`."""
    return F.interpolate(
        maps.unsqueeze(1).float(),
        size=target_hw,
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)


def otsu_threshold(arr: np.ndarray, n_bins: int = 256) -> float:
    """Compute Otsu's global threshold for a continuous score array."""
    x = arr[np.isfinite(arr)].ravel()
    if x.size == 0:
        return 0.5
    xmin, xmax = float(x.min()), float(x.max())
    if xmax - xmin < 1e-8:
        return xmin
    hist, bin_edges = np.histogram(x, bins=n_bins, range=(xmin, xmax))
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    hist_f = hist.astype(np.float64)
    w1 = np.cumsum(hist_f)
    w2 = np.cumsum(hist_f[::-1])[::-1]
    mu1 = np.cumsum(hist_f * centers) / np.maximum(w1, 1e-12)
    mu2 = (np.cumsum((hist_f * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var_between = w1[:-1] * w2[1:] * (mu1[:-1] - mu2[1:]) ** 2
    idx = int(np.argmax(var_between))
    return float(bin_edges[idx + 1])


def binarize_maps(
    maps: torch.Tensor,
    mode: str = "otsu_seq",
    thresh: float = 0.35,
    quantile: float = 0.90,
) -> tuple[np.ndarray, list[float]]:
    """Threshold `[S, H, W]` score maps into binary boolean masks.

    Args:
        maps: float tensor `[S, H, W]`.
        mode: `"otsu_seq"`, `"otsu_frame"`, `"fixed"`, or `"quantile"`.
        thresh: threshold used when `mode == "fixed"`.
        quantile: top-fraction cutoff in `(0, 1)` used when `mode == "quantile"`.

    Returns:
        Tuple `(masks, thresholds)` where `masks` is bool `[S, H, W]` and
        `thresholds` is a list of length `S`.
    """
    arr = maps.float().numpy()
    s = arr.shape[0]
    if mode == "otsu_seq":
        th = otsu_threshold(arr)
        return arr >= th, [th] * s
    if mode == "otsu_frame":
        masks = np.zeros_like(arr, dtype=bool)
        ths = []
        for t in range(s):
            th = otsu_threshold(arr[t])
            masks[t] = arr[t] >= th
            ths.append(th)
        return masks, ths
    if mode == "fixed":
        return arr >= thresh, [float(thresh)] * s
    if mode == "quantile":
        th = float(np.quantile(arr, quantile))
        return arr >= th, [th] * s
    raise ValueError(f"Unknown thresh_mode '{mode}'.")


def _dilate(m: torch.Tensor, k: int) -> torch.Tensor:
    k_odd = k if k % 2 == 1 else k + 1
    return F.max_pool2d(m.unsqueeze(1), kernel_size=k_odd, stride=1, padding=k_odd // 2).squeeze(1)


def _erode(m: torch.Tensor, k: int) -> torch.Tensor:
    return 1.0 - _dilate(1.0 - m, k)


def morphological_cleanup(masks: np.ndarray, open_k: int = 0, close_k: int = 0) -> np.ndarray:
    """Apply optional binary opening and closing on `[S, H, W]` boolean masks."""
    if open_k <= 1 and close_k <= 1:
        return masks
    m = torch.from_numpy(masks.astype(np.float32))
    if open_k > 1:
        m = _dilate(_erode(m, open_k), open_k)
    if close_k > 1:
        m = _erode(_dilate(m, close_k), close_k)
    return (m >= 0.5).numpy()


def refine_dynamic_maps(
    dyn_patch: torch.Tensor,
    target_hw: tuple[int, int],
    feat_map: torch.Tensor | None = None,
    num_clusters: int = 16,
    cluster_mode: str = "per_frame",
    blend: float = 1.0,
    thresh_mode: str = "otsu_seq",
    thresh: float = 0.35,
    quantile: float = 0.90,
    open_k: int = 0,
    close_k: int = 0,
    device: str = "auto",
) -> dict:
    """Run the full refinement pipeline on coarse `[S, n_h, n_w]` dynamic maps.

    Returns:
        Dictionary with `soft_patch` (`[S, n_h, n_w]`), `soft_px` (`[S, H, W]`),
        `mask_px` (bool `[S, H, W]`), `thresholds` (`list[float]`), and
        `used_clusters` (`bool`).
    """
    if feat_map is not None:
        soft_patch = cluster_attention_maps(
            feat_map,
            dyn_patch,
            num_clusters=num_clusters,
            mode=cluster_mode,
            blend=blend,
            device=device,
        )
        used_clusters = True
    else:
        soft_patch = dyn_patch.float().cpu()
        used_clusters = False

    soft_px = upsample_maps(soft_patch, target_hw)
    mask_px, thresholds = binarize_maps(soft_px, mode=thresh_mode, thresh=thresh, quantile=quantile)
    mask_px = morphological_cleanup(mask_px, open_k=open_k, close_k=close_k)
    return {
        "soft_patch": soft_patch,
        "soft_px": soft_px,
        "mask_px": mask_px,
        "thresholds": thresholds,
        "used_clusters": used_clusters,
    }