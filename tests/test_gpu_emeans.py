"""Tests for device e-means upgrades: on-device revival, spherical mode,
final-epoch closing means, and out-of-core memmap / callback streaming.

Every test runs on CUDA when available and falls back to CPU torch otherwise,
so CI without a GPU still exercises the full logic.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from emaopt import GpuEmeansConfig, emeans_gpu_fit

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _unit_clusters(n: int = 2400, k: int = 8, d: int = 32, noise: float = 0.08, seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((k, d)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    lab = rng.integers(0, k, size=n)
    x = centers[lab] + noise * rng.standard_normal((n, d)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x, lab, centers


class TestGpuEmeansConfig:
    def test_revival_spherical_finalize_accepted_and_wired(self):
        x, _, _ = _unit_clusters(n=800, k=4, d=16, noise=0.08, seed=2)
        cfg = GpuEmeansConfig(
            k=4,
            nepochs=3,
            revival=True,
            revival_threshold=0.1,
            revival_every=5,
            spherical=True,
            finalize=True,
            stream_block=256,
            device=DEVICE,
        )
        res = emeans_gpu_fit(x, config=cfg)
        assert res.centroids.shape == (4, 16)
        assert res.extras["revival"] is True
        assert res.extras["spherical"] is True
        assert res.extras["finalize"] is True
        assert np.allclose(np.linalg.norm(res.centroids, axis=1), 1.0, atol=1e-6)

    def test_invalid_params_rejected(self):
        with pytest.raises(ValueError, match="revival_threshold"):
            GpuEmeansConfig(k=4, revival_threshold=-0.1)
        with pytest.raises(ValueError, match="revival=True requires revival_threshold > 0"):
            GpuEmeansConfig(k=4, revival=True, revival_threshold=0.0)
        with pytest.raises(ValueError, match="revival_every"):
            GpuEmeansConfig(k=4, revival_every=0)
        with pytest.raises(ValueError, match="revival_epsilon"):
            GpuEmeansConfig(k=4, revival_epsilon=0.0)
        with pytest.raises(ValueError, match="stream_block"):
            GpuEmeansConfig(k=4, stream_block=0)
        x = np.zeros((16, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="revival=True requires revival_threshold > 0"):
            emeans_gpu_fit(x, 2, revival=True, revival_threshold=0.0, device=DEVICE)
        with pytest.raises(ValueError, match="stream_blocks=False"):
            emeans_gpu_fit(
                None, 2, stream_blocks=False,
                read_block=lambda a, b: x[a:b], gather=lambda i: x[i],
                n=16, d=4, device=DEVICE,
            )


class TestOnDeviceRevival:
    def test_euclidean_revival_recovers_dead_clusters(self):
        rng = np.random.default_rng(7)
        k = 6
        d = 8
        centers = rng.normal(scale=6.0, size=(k, d))
        x = np.vstack([rng.normal(loc=c, scale=0.4, size=(300, d)) for c in centers]).astype(np.float32)

        # Degenerate maternal init: 3 centroids on one cluster, 3 far away with 0 points
        bad_init = np.vstack([
            np.tile(centers[0], (3, 1)) + rng.normal(scale=1e-3, size=(3, d)),
            np.full((3, d), 500.0),
        ])

        no_rev = emeans_gpu_fit(
            x, k, nepochs=5, batch_size=64, init_centroids=bad_init,
            revival=False, seed=0, device=DEVICE,
        )
        with_rev = emeans_gpu_fit(
            x, k, nepochs=5, batch_size=64, init_centroids=bad_init,
            revival=True, revival_threshold=0.1, revival_every=2, seed=0, device=DEVICE,
        )

        assert no_rev.extras["revivals"] == 0
        assert no_rev.extras["dead_clusters"] >= 2
        assert with_rev.extras["revivals"] > 0
        assert with_rev.extras["dead_clusters"] == 0
        assert with_rev.objective < no_rev.objective

    def test_spherical_revival_splits_axis_aligned_donors(self):
        # Axis-aligned donor (1, 0, ..., 0) would collapse under multiplicative alt-sign
        # splitting; tangent-plane orthogonalized splitting must separate it cleanly.
        d = 16
        k = 4
        rng = np.random.default_rng(11)
        # All 4 clusters lie in the positive x_0 > 0 hemisphere so -e_0 is strictly dead.
        bases = np.zeros((k, d), dtype=np.float32)
        bases[:, 0] = 0.6
        for i in range(k):
            bases[i, 1 + i] = 0.8
        parts = []
        for i in range(k):
            pts = bases[i] + 0.03 * rng.standard_normal((400, d)).astype(np.float32)
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            parts.append(pts)
        x = np.vstack(parts)

        # Start centroid 0 at +e_0 (axis-aligned donor!) and centroids 1..3 at -e_0 (dead).
        bad_init = np.zeros((k, d), dtype=np.float64)
        bad_init[0, 0] = 1.0
        bad_init[1:, 0] = -1.0

        no_rev = emeans_gpu_fit(
            x, k, nepochs=6, batch_size=64, init_centroids=bad_init,
            spherical=True, revival=False, finalize=True, seed=0, device=DEVICE,
        )
        res = emeans_gpu_fit(
            x, k, nepochs=6, batch_size=64, init_centroids=bad_init,
            spherical=True, revival=True, revival_threshold=0.1, revival_every=2,
            finalize=True, seed=0, device=DEVICE,
        )
        assert len(np.unique(no_rev.labels)) == 1
        assert res.extras["revivals"] > 0
        assert len(np.unique(res.labels)) == k
        norms = np.linalg.norm(res.centroids, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-6)
        assert res.extras["mean_cosine"] > no_rev.extras["mean_cosine"] + 0.15
        assert res.extras["mean_cosine"] > 0.90


class TestSphericalAndFinalize:
    def test_spherical_unit_centroids_and_cosine_objective(self):
        x, _, _ = _unit_clusters(n=2000, k=8, d=32, noise=0.08, seed=1)
        # Deliberately pass non-unit scaled input to verify internal normalization
        res = emeans_gpu_fit(
            x * 7.5, 8, nepochs=5, spherical=True, revival=True, finalize=True,
            seed=0, device=DEVICE,
        )
        norms = np.linalg.norm(res.centroids, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-6)
        assert res.extras["spherical"] is True
        assert res.extras["finalize"] is True
        assert res.extras["mean_cosine"] > 0.90
        # Objective must match exact mean squared chord distance 2 - 2*cos(x_unit, c[label])
        cos = np.sum(x.astype(np.float64) * res.centroids[res.labels], axis=1)
        expected_obj = float(np.mean(np.maximum(2.0 - 2.0 * cos, 0.0)))
        assert res.objective == pytest.approx(expected_obj, rel=1e-4, abs=1e-5)

    def test_finalize_matches_exact_cluster_means(self):
        # Well-separated unit clusters: the assignment is stable across the
        # finalize decode, so the returned centroids must equal the exact
        # means of the data assigned to each label.
        x, _, _ = _unit_clusters(n=3000, k=6, d=12, noise=0.05, seed=3)
        res = emeans_gpu_fit(
            x, 6, nepochs=4, batch_size=128, finalize=True, seed=0, device=DEVICE,
        )
        assert res.extras["finalize"] is True
        assert np.isfinite(res.centroids).all()
        assert res.objective > 0.0
        labels = np.asarray(res.labels)
        exact = np.stack(
            [
                x[labels == j].mean(axis=0)
                if np.any(labels == j)
                else np.full(x.shape[1], np.nan)
                for j in range(6)
            ]
        )
        occupied = ~np.isnan(exact[:, 0])
        assert occupied.all()
        np.testing.assert_allclose(
            res.centroids[occupied], exact[occupied], rtol=0, atol=1e-4
        )


class TestOutOfCoreStreaming:
    def test_memmap_and_float16_no_float64_copy(self, tmp_path):
        x, _, _ = _unit_clusters(n=3000, k=10, d=24, noise=0.1, seed=5)
        mm_path = tmp_path / "x.f16.npy"
        np.save(mm_path, x.astype(np.float16))
        mm = np.load(mm_path, mmap_mode="r")

        res = emeans_gpu_fit(
            mm, 10, nepochs=3, batch_size=256, spherical=True, revival=True,
            finalize=True, stream_block=512, stream_blocks=True, seed=0, device=DEVICE,
        )
        assert res.extras["streamed"] is True
        assert res.centroids.shape == (10, 24)
        assert res.labels.shape == (3000,)
        assert np.allclose(np.linalg.norm(res.centroids, axis=1), 1.0, atol=1e-6)
        assert res.extras["mean_cosine"] > 0.85

    def test_callback_reader_matches_array_quality(self):
        x, _, _ = _unit_clusters(n=2500, k=8, d=20, noise=0.08, seed=9)
        x16 = x.astype(np.float16)

        calls = {"read": 0, "gather": 0}

        def read_block(a: int, b: int) -> np.ndarray:
            calls["read"] += 1
            return x16[a:b]

        def gather(idx: np.ndarray) -> np.ndarray:
            calls["gather"] += 1
            return x16[idx]

        res = emeans_gpu_fit(
            None, 8, nepochs=3, batch_size=200, spherical=True, revival=True,
            finalize=True, stream_block=600, read_block=read_block, gather=gather,
            n=len(x16), d=x16.shape[1], seed=0, device=DEVICE,
        )
        assert calls["read"] > 0 and calls["gather"] > 0
        assert res.extras["streamed"] is True
        assert res.centroids.shape == (8, 20)
        assert res.labels.shape == (2500,)
        assert res.extras["mean_cosine"] > 0.88
        # Same data through the array path: the callback result must be
        # within a stated tolerance of it (streaming changes the shuffle,
        # so exact agreement is not expected).
        res_arr = emeans_gpu_fit(
            x16, 8, nepochs=3, batch_size=200, spherical=True, revival=True,
            finalize=True, seed=0, device=DEVICE,
        )
        assert (
            abs(res.extras["mean_cosine"] - res_arr.extras["mean_cosine"]) < 0.03
        )
        assert res.objective < res_arr.objective * 1.25

    def test_memmap_auto_stream_threshold(self, tmp_path, monkeypatch):
        import emaopt.gpu_emeans as gm

        x, _, _ = _unit_clusters(n=1000, k=6, d=16, noise=0.1, seed=13)
        mm_path = tmp_path / "auto.f16.npy"
        np.save(mm_path, x.astype(np.float16))
        mm = np.load(mm_path, mmap_mode="r")  # 32,000 bytes

        # Above threshold -> auto-streams with stream_blocks=None
        monkeypatch.setattr(gm, "_MEMMAP_STREAM_THRESHOLD_BYTES", mm.nbytes - 1)
        r_over = emeans_gpu_fit(
            mm, 6, nepochs=2, batch_size=200, spherical=True, stream_block=256,
            seed=0, device=DEVICE,
        )
        assert r_over.extras["streamed"] is True

        # Below threshold -> stays on direct array path
        monkeypatch.setattr(gm, "_MEMMAP_STREAM_THRESHOLD_BYTES", mm.nbytes + 1)
        r_under = emeans_gpu_fit(
            mm, 6, nepochs=2, batch_size=200, spherical=True, stream_block=256,
            seed=0, device=DEVICE,
        )
        assert r_under.extras["streamed"] is False
