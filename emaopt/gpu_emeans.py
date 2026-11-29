"""Device-resident e-means: the streaming e-means loop with the device as the
destination of the work.

The host :func:`emaopt.algorithms.emeans.emeans` is the reference: it folds
EMA sufficient statistics (sums/counts) on every batch and decodes centroids
per step.  This module keeps the same *math* on the GPU -- the batch is
uploaded once per step, the E-step (distance + fold) runs on the device, and
only the final centroids, labels and objective cross PCIe -- so the device
arm stays fast at the LAION / MONET shapes.

Design contract:

* Init is a device k-means++ greedy pass over a subsample (``init_sample``).
  For very large ``k`` this is capped and the fit runs with a random-subsample
  seed instead (maternal-style): the fold still refines it, and the alternative
  -- an O(n k) greedy pass at k = 1e6 -- never pays.
* The fold is the host's EMA law: ``S <- (1-a) S + a s``, ``N <- (1-a) N + a n``
  with ``a`` from the same cosine schedule and fitted laws as the host
  (:func:`batch_size_from_law`, :func:`alpha0_from_law`).
* Opt-in on-device dead-cluster revival (``revival=True``): uses on-device
  Gumbel-top-k sampling proportional to cluster mass to split live donors into
  unused clusters (conserving mass and, in Euclidean mode, donor mean) with no
  host RNG walk.  ``revival_epsilon`` trades off degenerate-init recovery speed
  (larger steps separate faster) against natural-data objective (the default
  ``1e-4`` avoids excess splits); the host's opt-in ``revival_geometry=
  "anisotropic"`` is not ported here.
* Opt-in spherical mode (``spherical=True``): cosine nearest-centroid
  assignment, unit-norm centroids after every fold (algebraically equivalent to
  FAIR's spherical e-means update), and orthogonalized donor splitting on the
  unit sphere.
* Opt-in final-epoch closing means (``finalize=True``): accumulates exact
  final-pass sums and counts and decodes exact cluster means at epoch end.
* Out-of-core streaming: ``x`` is never cast to a full float64 host copy.
  Float16/float32 arrays, disk-backed ``np.memmap`` stores, and ``(read_block,
  gather, n, d)`` callback readers stream sequentially in shuffled blocks.
  Note that block streaming shuffles contiguous ``stream_block``-row blocks and
  rows within each block rather than a global permutation over all ``n`` rows,
  so seeded runs will not match the array path bit-for-bit.
* Distances are computed in row-chunks x centroid-chunks so an (n, k) distance
  matrix is never materialised.  ``dtype`` is the precision of the E-step;
  accumulators follow the host convention (float64 in the device path, float32
  optional).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .algorithms.kmeans import batch_size_from_law, alpha0_from_law

__all__ = ["GpuEmeansConfig", "GpuEmeansResult", "emeans_gpu_fit"]

_FLOOR = 1e-12
_MEMMAP_STREAM_THRESHOLD_BYTES = 256 * 1024 * 1024  # 256 MiB


@dataclass(frozen=True)
class GpuEmeansConfig:
    k: int
    nepochs: int = 5
    batch_size: int | None = None     # None -> the fitted law
    alpha0: float | None = None       # None -> the fitted law
    alpha_end_ratio: float = 0.1
    batch_law: str = "auto"
    init_sample: int = 100_000
    max_init_k: int = 25_000          # greedy k-means++ cap for large k
    seed: int = 0
    dtype: str = "float32"            # E-step precision
    stat_dtype: str = "float64"       # fold precision
    chunk_rows: int = 4096            # device row chunks
    cluster_chunk: int = 65536        # device centroid chunks
    revival: bool = False
    revival_threshold: float = 0.1
    revival_every: int = 5
    revival_epsilon: float = 1e-4
    spherical: bool = False
    finalize: bool = False
    stream_block: int = 65536
    stream_blocks: bool | None = None
    device: str | None = None

    def __post_init__(self) -> None:
        if int(self.k) < 1:
            raise ValueError("k must be >= 1")
        if int(self.nepochs) < 1:
            raise ValueError("nepochs must be >= 1")
        if float(self.revival_threshold) < 0.0:
            raise ValueError("revival_threshold must be >= 0")
        if self.revival and float(self.revival_threshold) <= 0.0:
            raise ValueError("revival=True requires revival_threshold > 0")
        if int(self.revival_every) < 1:
            raise ValueError("revival_every must be >= 1")
        if float(self.revival_epsilon) <= 0.0:
            raise ValueError("revival_epsilon must be > 0")
        if int(self.stream_block) < 1:
            raise ValueError("stream_block must be >= 1")


@dataclass
class GpuEmeansResult:
    centroids: np.ndarray       # (k, d) float64
    labels: np.ndarray          # (n,) int64
    objective: float            # mean min squared distance (2 - 2*cos when spherical)
    updates: int
    wall_time: float
    seed: int
    nepochs: int
    batch_size: int
    alpha0: float
    init: str
    method: str
    extras: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "algorithm": "emeans_gpu",
            "k": int(self.centroids.shape[0]),
            "d": int(self.centroids.shape[1]),
            "n": int(self.labels.shape[0]),
            "objective": float(self.objective),
            "batch_size": int(self.batch_size),
            "alpha0": float(self.alpha0),
            "nepochs": int(self.nepochs),
            "updates": int(self.updates),
            "wall_time": float(self.wall_time),
            "seed": int(self.seed),
            "init": self.init,
            "method": self.method,
        }


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover - import guard
        raise ImportError("emeans_gpu_fit needs torch") from e
    return torch


def _device_of(device: str | None):
    torch = _torch()
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _alpha_grid(alpha0: float, end_ratio: float, total_steps: int):
    """Cosine schedule matching :class:`CosineSchedule` exactly."""
    total = max(int(total_steps), 1)
    a0 = float(alpha0)
    a1 = a0 * float(end_ratio)
    steps = np.arange(total, dtype=np.float64)
    p = np.minimum(1.0, np.maximum(0.0, (steps + 1.0) / total))
    return a1 + 0.5 * (a0 - a1) * (1.0 + np.cos(np.pi * p))


def _normalize_rows(t, torch):
    """L2-normalize rows of ``t`` in place-safe fashion."""
    return t / torch.linalg.norm(t, dim=1, keepdim=True).clamp(min=_FLOOR)


def _kmeans_pp_device(x_t, k: int, rng, torch, chunk_rows: int = 8192,
                      max_centroids: int = 25_000, *, spherical: bool = False):
    """Greedy k-means++ on a device subsample."""
    n, d = x_t.shape
    k = min(int(k), n)
    centroids = torch.empty((k, d), device=x_t.device, dtype=x_t.dtype)
    first = int(torch.randint(0, n, (1,), generator=rng, device=x_t.device).item())
    centroids[0] = x_t[first]
    if spherical:
        closest = torch.clamp(2.0 - 2.0 * (x_t @ centroids[0]), min=0.0).to(torch.float32)
    else:
        closest = torch.sum((x_t - centroids[0:1]) ** 2, dim=1).to(torch.float32)
    for j in range(1, k):
        total = closest.sum()
        if not torch.isfinite(total) or total <= 0.0:
            centroids[j] = x_t[torch.randint(0, n, (1,), generator=rng, device=x_t.device).item()]
            continue
        probs = (closest / total).clamp(min=0.0)
        cum = torch.cumsum(probs, dim=0)
        draw = torch.rand(1, generator=rng, device=x_t.device).item()
        new_idx = int(torch.searchsorted(cum, draw).item())
        new_idx = min(new_idx, n - 1)
        centroids[j] = x_t[new_idx]
        if spherical:
            d2 = torch.clamp(2.0 - 2.0 * (x_t @ centroids[j]), min=0.0).to(torch.float32)
        else:
            d2 = torch.sum((x_t - centroids[j:j + 1]) ** 2, dim=1).to(torch.float32)
        closest = torch.minimum(closest, d2)
    return centroids


def _assign_labels(x_block, centroids, cluster_chunk: int, torch, *, spherical: bool = False):
    """Chunked top-1 assignment of ``x_block`` to ``centroids``.

    Returns ``(best_label, best_d2)``.  When ``spherical=True``, both inputs are
    expected to have unit-norm rows and ``best_d2 = clamp(2 - 2 * cos, 0)`` is
    the exact squared chord distance on the unit sphere.
    """
    n, _ = x_block.shape
    k = centroids.shape[0]
    best_label = torch.zeros((n,), device=x_block.device, dtype=torch.int64)
    if spherical:
        best_sim = torch.full((n,), -2.0, device=x_block.device, dtype=x_block.dtype)
        for c_start in range(0, k, int(cluster_chunk)):
            c_end = min(c_start + int(cluster_chunk), k)
            sim = x_block @ centroids[c_start:c_end].T
            local_max, local_arg = torch.max(sim, dim=1)
            improved = local_max > best_sim
            best_label = torch.where(improved, local_arg + c_start, best_label)
            best_sim = torch.where(improved, local_max, best_sim)
        best_d2 = torch.clamp(2.0 - 2.0 * best_sim.to(torch.float32), min=0.0)
        return best_label, best_d2

    best_d2 = torch.full((n,), float("inf"), device=x_block.device, dtype=torch.float32)
    x_norm = torch.sum(x_block * x_block, dim=1)
    for c_start in range(0, k, int(cluster_chunk)):
        c_end = min(c_start + int(cluster_chunk), k)
        c_block = centroids[c_start:c_end]
        c_norm = torch.sum(c_block * c_block, dim=1)
        d2 = x_norm[:, None] + c_norm[None, :] - 2.0 * (x_block @ c_block.T)
        d2 = torch.clamp(d2, min=0.0)
        local_min, local_arg = torch.min(d2, dim=1)
        improved = local_min < best_d2
        best_label = torch.where(improved, local_arg + c_start, best_label)
        best_d2 = torch.where(improved, local_min, best_d2)
    return best_label, best_d2


def _revive_device(
    centroids,
    sums,
    counts,
    *,
    revival_threshold: float,
    revival_epsilon: float,
    spherical: bool,
    gen,
    torch,
    batch_d2_mean: float | None = None,
) -> int:
    """On-device dead-cluster revival via Gumbel-top-k donor splitting.

    Samples donors without replacement with probability proportional to cluster
    mass using the Gumbel-Max trick (``log(count) - log(-log(u))``), splits each
    donor symmetrically into ``(donor, unused)``, and halves its mass.
    Returns the number of clusters revived.
    """
    k, d = centroids.shape
    total_mass = counts.sum()
    if float(total_mass.item()) <= 0.0:
        return 0
    thr = total_mass * (float(revival_threshold) / max(1, k))
    unused = counts < thr
    n_unused = int(unused.sum().item())
    if n_unused == 0:
        return 0

    # Prefer donors with at least 2x threshold mass so splitting keeps both halves alive.
    donors = counts >= (2.0 * thr)
    n_donors = int(donors.sum().item())
    if n_donors < n_unused:
        donors = (~unused) & (counts > 0.0)
        n_donors = int(donors.sum().item())
    nsplit = min(n_unused, n_donors)
    if nsplit <= 0:
        return 0

    u = torch.rand(k, device=counts.device, dtype=torch.float32, generator=gen).clamp(
        min=1e-12, max=1.0 - 1e-7
    )
    gumbel = -torch.log(-torch.log(u))
    keys = torch.where(
        donors,
        torch.log(counts.to(torch.float32).clamp(min=_FLOOR)) + gumbel,
        torch.tensor(float("-inf"), device=counts.device, dtype=torch.float32),
    )
    src = torch.topk(keys, nsplit).indices
    tgt = unused.nonzero(as_tuple=False).flatten()[:nsplit]

    base_c = centroids[src].clone()
    eps = float(revival_epsilon)
    v = torch.randn(base_c.shape, device=base_c.device, dtype=base_c.dtype, generator=gen)
    if spherical:
        if d >= 2:
            # Project perturbation onto tangent hyperplane of unit sphere at base_c
            # so even axis-aligned centroids split cleanly into distinct unit vectors.
            v = v - torch.sum(v * base_c, dim=1, keepdim=True) * base_c
            v = _normalize_rows(v, torch)
            c_src = _normalize_rows(base_c + eps * v, torch)
            c_tgt = _normalize_rows(base_c - eps * v, torch)
        else:
            # S^0 = {-1, +1} has no tangent space, so split antipodally.
            c_src = base_c
            c_tgt = -base_c
    else:
        v = _normalize_rows(v, torch)
        rms = math.sqrt(max(float(batch_d2_mean) / max(1, d), 1e-12)) if batch_d2_mean is not None else 1.0
        base_norm = torch.linalg.norm(base_c, dim=1, keepdim=True)
        step_scale = eps * torch.clamp(base_norm, min=max(rms, 1e-6))
        c_src = base_c + step_scale * v
        c_tgt = base_c - step_scale * v

    half = 0.5 * counts[src]
    counts[src] = half
    counts[tgt] = half
    centroids[src] = c_src
    centroids[tgt] = c_tgt
    sums[src] = c_src * half[:, None]
    sums[tgt] = c_tgt * half[:, None]
    return nsplit


def emeans_gpu_fit(
    x: np.ndarray | None = None,
    k: int | None = None,
    *,
    config: GpuEmeansConfig | None = None,
    nepochs: int = 5,
    batch_size: int | None = None,
    alpha0: float | None = None,
    alpha_end_ratio: float = 0.1,
    batch_law: str = "auto",
    init_sample: int = 100_000,
    init_centroids: np.ndarray | None = None,
    max_init_k: int = 25_000,
    seed: int = 0,
    dtype: str = "float32",
    stat_dtype: str = "float64",
    chunk_rows: int = 4096,
    cluster_chunk: int = 65536,
    revival: bool = False,
    revival_threshold: float = 0.1,
    revival_every: int = 5,
    revival_epsilon: float = 1e-4,
    spherical: bool = False,
    finalize: bool = False,
    stream_block: int = 65536,
    stream_blocks: bool | None = None,
    read_block: Callable[[int, int], np.ndarray] | None = None,
    gather: Callable[[np.ndarray], np.ndarray] | None = None,
    n: int | None = None,
    d: int | None = None,
    device: str | None = None,
    status: Callable[[int, int, float], None] | None = None,
) -> GpuEmeansResult:
    """Fit e-means entirely on the device.

    Accepts either a 2-D array / ``np.memmap`` / ``torch.Tensor`` ``x`` (never
    copied into a full float64 host array -- each batch or block is converted
    on the fly to ``dtype`` on device) OR out-of-core ``(read_block, gather,
    n, d)`` callbacks.  Pass ``config=GpuEmeansConfig(...)`` to supply the
    hyperparameters as a validated config object (cannot be combined with a
    conflicting explicit ``k``).

    ``init_centroids`` (k, d) starts from given centroids (maternal).
    ``revival=True`` enables on-device Gumbel-top-k donor-split revival.
    ``spherical=True`` runs spherical (cosine) e-means with unit-norm centroids.
    ``finalize=True`` closes with exact final-epoch cluster means.
    """
    t0 = time.perf_counter()
    torch = _torch()

    if config is not None:
        if k is not None and int(k) != int(config.k):
            raise ValueError(f"conflicting k={k} and config.k={config.k}")
        k = config.k
        nepochs = config.nepochs
        batch_size = config.batch_size
        alpha0 = config.alpha0
        alpha_end_ratio = config.alpha_end_ratio
        batch_law = config.batch_law
        init_sample = config.init_sample
        max_init_k = config.max_init_k
        seed = config.seed
        dtype = config.dtype
        stat_dtype = config.stat_dtype
        chunk_rows = config.chunk_rows
        cluster_chunk = config.cluster_chunk
        revival = config.revival
        revival_threshold = config.revival_threshold
        revival_every = config.revival_every
        revival_epsilon = config.revival_epsilon
        spherical = config.spherical
        finalize = config.finalize
        stream_block = config.stream_block
        stream_blocks = config.stream_blocks
        if device is None:
            device = config.device
    elif k is None:
        raise ValueError("k is required when config is not provided")

    if x is not None:
        is_tensor = isinstance(x, torch.Tensor)
        if not is_tensor and not isinstance(x, np.ndarray):
            x = np.asarray(x)
        if x.ndim != 2:
            raise ValueError("x must be (n, d)")
        n_rows, dim = int(x.shape[0]), int(x.shape[1])
    else:
        if read_block is None or gather is None or n is None or d is None:
            raise ValueError("provide x, or all of (read_block, gather, n, d)")
        is_tensor = False
        n_rows, dim = int(n), int(d)

    if read_block is not None and stream_blocks is False:
        raise ValueError("stream_blocks=False cannot be combined with read_block")

    if n_rows < 1:
        raise ValueError("x is empty")
    k = int(k)
    if k < 1:
        raise ValueError("k must be >= 1")
    if int(nepochs) < 1:
        raise ValueError("nepochs must be >= 1")
    if float(revival_threshold) < 0.0:
        raise ValueError("revival_threshold must be >= 0")
    if revival and float(revival_threshold) <= 0.0:
        raise ValueError("revival=True requires revival_threshold > 0")
    if int(revival_every) < 1:
        raise ValueError("revival_every must be >= 1")
    if float(revival_epsilon) <= 0.0:
        raise ValueError("revival_epsilon must be > 0")
    if int(stream_block) < 1:
        raise ValueError("stream_block must be >= 1")

    if n_rows < k and init_centroids is None:
        k = n_rows  # degenerate; centroids == rows

    dev = _device_of(device)
    dtype_t = torch.float64 if dtype == "float64" else torch.float32
    stat_t = torch.float64 if stat_dtype == "float64" else torch.float32
    stat_dtype_name = "float64" if stat_t is torch.float64 else "float32"

    use_block_stream = (
        read_block is not None
        or stream_blocks is True
        or (
            stream_blocks is None
            and isinstance(x, np.memmap)
            and int(x.nbytes) > _MEMMAP_STREAM_THRESHOLD_BYTES
        )
    )

    def _to_device_batch(arr):
        if isinstance(arr, torch.Tensor):
            t = arr.to(device=dev, dtype=dtype_t)
        else:
            arr_c = np.ascontiguousarray(arr)
            if not arr_c.flags.writeable:
                arr_c = arr_c.copy()
            t = torch.as_tensor(arr_c, device=dev, dtype=dtype_t)
        if spherical:
            t = _normalize_rows(t, torch)
        return t

    def _read_slice(start: int, end: int):
        if x is not None:
            return x[start:end]
        return read_block(start, end)

    def _gather_rows(indices: np.ndarray):
        if x is not None:
            if is_tensor:
                return x[torch.as_tensor(indices, device=x.device, dtype=torch.long)]
            return x[indices]
        return gather(indices)

    rng = np.random.default_rng(int(seed))
    gen_dev = torch.Generator(device=dev)
    gen_dev.manual_seed((int(seed) * 1000003 + 17) % (2**63 - 1))

    bs = int(batch_size) if batch_size is not None else batch_size_from_law(
        n_rows, k, nepochs, batch_law=batch_law, d=dim
    )
    bs = int(np.clip(bs, 1, n_rows))
    total_steps = int(math.ceil(n_rows / bs)) * int(nepochs)
    a0 = float(alpha0) if alpha0 is not None else alpha0_from_law(n_rows, k, bs, nepochs)
    a0 = float(np.clip(a0, 1e-4, 1.0))
    alphas = _alpha_grid(a0, alpha_end_ratio, total_steps)

    with torch.no_grad():
        # ---- init ------------------------------------------------------- #
        init_method = "maternal" if init_centroids is not None else "kmeans++"
        sub_n = min(n_rows, int(init_sample))
        if init_centroids is not None:
            given = np.asarray(init_centroids, dtype=np.float64)
            if given.shape != (k, dim):
                raise ValueError(f"init_centroids shape {given.shape} != {(k, dim)}")
            centroids = torch.as_tensor(given, device=dev, dtype=stat_t).clone()
            if spherical:
                centroids = _normalize_rows(centroids, torch)
            init_method = "maternal"
        else:
            sub = rng.choice(n_rows, size=sub_n, replace=False)
            if use_block_stream:
                sub = np.sort(sub)
            x_sub_t = _to_device_batch(_gather_rows(sub))
            if k <= int(max_init_k):
                rng_t = torch.Generator(device=dev)
                rng_t.manual_seed(int(seed))
                centroids = _kmeans_pp_device(
                    x_sub_t, k, rng_t, torch, chunk_rows, int(max_init_k), spherical=spherical
                ).to(stat_t)
            else:
                # large k: maternal-style random seed from the subsample
                init_method = "random"
                idx = torch.as_tensor(rng.choice(sub_n, size=k, replace=False), device=dev)
                centroids = x_sub_t[idx].to(stat_t).clone()
            if spherical:
                centroids = _normalize_rows(centroids, torch)
            del x_sub_t

        # Warm start: give each centroid ``1e-6`` units of mass so the first
        # decode is finite and the maternal seed survives the first fold.
        sums = centroids * 1e-6
        counts = torch.full((k,), 1e-6, device=dev, dtype=stat_t)

        # ---- streaming fit ---------------------------------------------- #
        per_epoch = int(math.ceil(n_rows / bs))
        order = np.arange(n_rows) if not use_block_stream else None
        updates = 0
        step = 0
        n_revivals = 0
        status_interval = max(1, total_steps // 20)

        def _apply_batch(
            block_sums,
            block_counts,
            d2_mean_t,
            *,
            is_last_epoch: bool,
            final_sums,
            final_counts,
        ):
            nonlocal sums, counts, centroids, updates, step, n_revivals
            if is_last_epoch and finalize:
                final_sums.add_(block_sums.to(stat_t))
                final_counts.add_(block_counts.to(stat_t))
            alpha = float(alphas[step]) if step < len(alphas) else float(alphas[-1])
            sums = (1.0 - alpha) * sums + alpha * block_sums.to(stat_t)
            counts = (1.0 - alpha) * counts + alpha * block_counts.to(stat_t)
            updates += 1
            step += 1
            if status is not None and (updates % status_interval == 0):
                status(updates, total_steps, float(d2_mean_t.item()))
            centroids = sums / torch.clamp(counts, min=_FLOOR)[:, None]
            if spherical:
                centroids = _normalize_rows(centroids, torch)
                # Keep EMA sums aligned with unit-norm centroids so subsequent
                # steps match FAIR's spherical EMA interpolation law exactly.
                sums = centroids * counts[:, None]
            if (
                revival
                and revival_threshold > 0.0
                and (step % int(revival_every) == 0)
                and (step < total_steps)
            ):
                batch_mse = None if spherical else float(d2_mean_t.item())
                n_revivals += _revive_device(
                    centroids,
                    sums,
                    counts,
                    revival_threshold=revival_threshold,
                    revival_epsilon=revival_epsilon,
                    spherical=spherical,
                    gen=gen_dev,
                    torch=torch,
                    batch_d2_mean=batch_mse,
                )

        for epoch in range(int(nepochs)):
            is_last = (epoch == int(nepochs) - 1)
            final_sums = (
                torch.zeros((k, dim), device=dev, dtype=stat_t)
                if (is_last and finalize)
                else None
            )
            final_counts = (
                torch.zeros((k,), device=dev, dtype=stat_t)
                if (is_last and finalize)
                else None
            )

            if not use_block_stream:
                perm = rng.permutation(n_rows) if epoch > 0 else order
                for start in range(0, n_rows, bs):
                    end = min(start + bs, n_rows)
                    idx = perm[start:end]
                    rows = _to_device_batch(_gather_rows(idx))
                    labels, d2min = _assign_labels(
                        rows, centroids.to(dtype_t), int(cluster_chunk), torch, spherical=spherical
                    )
                    block_sums = torch.zeros((k, dim), device=dev, dtype=dtype_t)
                    block_sums.index_add_(0, labels, rows)
                    block_counts = torch.zeros((k,), device=dev, dtype=dtype_t)
                    block_counts.index_add_(0, labels, torch.ones_like(labels, dtype=dtype_t))
                    _apply_batch(
                        block_sums,
                        block_counts,
                        d2min.mean(),
                        is_last_epoch=is_last,
                        final_sums=final_sums,
                        final_counts=final_counts,
                    )
            else:
                sblk = int(stream_block)
                nblk = (n_rows + sblk - 1) // sblk
                blk_order = rng.permutation(nblk) if epoch > 0 else np.arange(nblk)
                acc_sums = torch.zeros((k, dim), device=dev, dtype=dtype_t)
                acc_counts = torch.zeros((k,), device=dev, dtype=dtype_t)
                acc_d2 = torch.zeros((), device=dev, dtype=torch.float64)
                in_batch = 0
                fed = 0
                for bj in blk_order:
                    ba = int(bj) * sblk
                    bb = min(n_rows, ba + sblk)
                    blk = _to_device_batch(_read_slice(ba, bb))
                    if epoch > 0 and blk.shape[0] > 1:
                        bperm = torch.as_tensor(
                            rng.permutation(blk.shape[0]), device=dev, dtype=torch.long
                        )
                        blk = blk[bperm]
                    pos = 0
                    while pos < blk.shape[0]:
                        take = min(bs - in_batch, n_rows - fed, blk.shape[0] - pos)
                        piece = blk[pos : pos + take]
                        labels, d2min = _assign_labels(
                            piece, centroids.to(dtype_t), int(cluster_chunk), torch, spherical=spherical
                        )
                        acc_sums.index_add_(0, labels, piece)
                        acc_counts.index_add_(0, labels, torch.ones_like(labels, dtype=dtype_t))
                        acc_d2.add_(d2min.to(torch.float64).sum())
                        pos += take
                        in_batch += take
                        fed += take
                        if in_batch == bs or fed == n_rows:
                            _apply_batch(
                                acc_sums,
                                acc_counts,
                                acc_d2 / max(1, in_batch),
                                is_last_epoch=is_last,
                                final_sums=final_sums,
                                final_counts=final_counts,
                            )
                            acc_sums.zero_()
                            acc_counts.zero_()
                            acc_d2.zero_()
                            in_batch = 0

            if is_last and finalize:
                occ = final_counts > 0
                if bool(occ.any().item()):
                    centroids[occ] = final_sums[occ] / final_counts[occ, None]
                    if spherical:
                        centroids[occ] = _normalize_rows(centroids[occ], torch)

        # ---- final state ------------------------------------------------ #
        if not finalize:
            centroids = sums / torch.clamp(counts, min=_FLOOR)[:, None]
            if spherical:
                centroids = _normalize_rows(centroids, torch)
        dead = counts <= 1e-9

        # ---- labels + objective ----------------------------------------- #
        labels_all = np.empty((n_rows,), dtype=np.int64)
        obj_sum_t = torch.zeros((), device=dev, dtype=torch.float64)
        c_eval = centroids.to(dtype_t)
        for start in range(0, n_rows, int(chunk_rows)):
            end = min(start + int(chunk_rows), n_rows)
            rows = _to_device_batch(_read_slice(start, end))
            lab, d2min = _assign_labels(rows, c_eval, int(cluster_chunk), torch, spherical=spherical)
            labels_all[start:end] = lab.to("cpu", dtype=torch.int64).numpy()
            obj_sum_t.add_(d2min.to(torch.float64).sum())
        objective = float(obj_sum_t.item() / max(1, n_rows))
        c_cpu = centroids.to("cpu", dtype=torch.float64).numpy()
        dead_count = int(dead.sum().item())

    total = time.perf_counter() - t0
    extras: dict[str, Any] = {
        "dtype": dtype,
        "stat_dtype": stat_dtype_name,
        "init_sample": int(sub_n),
        "per_epoch": int(per_epoch),
        "dead_clusters": dead_count,
        "revival": bool(revival),
        "revivals": int(n_revivals),
        "spherical": bool(spherical),
        "finalize": bool(finalize),
        "streamed": bool(use_block_stream),
        "n": int(n_rows),
        "d": int(dim),
        "k": int(k),
        "device": str(dev),
    }
    if spherical:
        extras["mean_cosine"] = float(1.0 - 0.5 * objective)

    return GpuEmeansResult(
        centroids=c_cpu,
        labels=labels_all,
        objective=objective,
        updates=int(updates),
        wall_time=float(total),
        seed=int(seed),
        nepochs=int(nepochs),
        batch_size=int(bs),
        alpha0=float(a0),
        init=init_method,
        method="device",
        extras=extras,
    )
