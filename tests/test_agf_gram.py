"""Tests for AGF M=1 support in gram_cpu / gram_gpu solvers.

Run with:
    conda run -n sc_cpu python3 -m pytest tests/test_agf_gram.py -v

GPU tests are skipped if cupy is not importable.
"""
import os
import sys
import tempfile

import numpy as np
import scipy.sparse as sp

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(_REPO, 'src', 'banksy'))   # banksy_pca_asym etc.
sys.path.insert(0, os.path.join(_REPO, 'src'))             # banksy package
sys.path.insert(0, os.path.expanduser(
    '~/scratch/spatial_omics_crc/scripts'))                 # banksy_pca_multi

try:
    import cupy as cp
    _HAS_GPU = True
except ImportError:
    _HAS_GPU = False

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_synthetic_dataset(rng, n_per_sample=200, n_genes=20, n_samples=2,
                              sparsity=0.85, k0=5, k1=10, center_agf=True,
                              lambda_val=0.2):
    """Return (adata, W0, W1, sample_slices) for a 2-sample synthetic dataset."""
    import anndata

    n_total = n_per_sample * n_samples
    # Sparse count-like matrix
    X = rng.random((n_total, n_genes)).astype(np.float32)
    X[rng.random(X.shape) < sparsity] = 0.0
    # Two all-zero genes
    X[:, 0] = 0.0
    X[:, 1] = 0.0
    # One spatially constant gene (all ones → after z-score, should be ~0)
    X[:, 2] = 1.0

    obs = {
        'sample': np.repeat([f's{i}' for i in range(n_samples)], n_per_sample),
    }
    coords = rng.random((n_total, 2)).astype(np.float64)
    adata = anndata.AnnData(X=sp.csr_matrix(X))
    adata.obs['sample'] = obs['sample']
    adata.obs['sample'] = adata.obs['sample'].astype('category')
    adata.obsm['spatial'] = coords

    # Build W0 and W1 via fast builder
    from banksy_pca_multi import build_W_block, get_sorted_idx
    sorted_idx = get_sorted_idx(adata, batch_key='sample')
    adata = adata[sorted_idx].copy()
    W0, W1 = build_W_block(adata, batch_key='sample',
                            num_neighbours=k0,
                            nbr_weight_decay='scaled_gaussian',
                            max_m=1,
                            num_neighbours_agf=k1,
                            center_agf=center_agf)
    sample_slices = [(i * n_per_sample, (i + 1) * n_per_sample)
                     for i in range(n_samples)]
    return adata, W0, W1, sample_slices, lambda_val


def _dense_reference(adata, W0, W1, lambda_val, sample_slices):
    """Build exact dense B = [sqrt(1-lam)*Z(X), sqrt(2/3*lam)*Z(W0X), sqrt(1/3*lam)*Z(|W1X|)]
    per sample (ddof=0, eps=1e-10), concatenate rows, run SVD.
    Returns (embeddings, ev, evr).
    """
    n_cells, n_genes = adata.shape
    scale_own = np.sqrt(1.0 - lambda_val)
    scale_h0  = np.sqrt((2.0 / 3.0) * lambda_val)
    scale_a   = np.sqrt((1.0 / 3.0) * lambda_val)

    B_rows = []
    for start, end in sample_slices:
        n_s   = end - start
        X_s   = np.array(adata.X[start:end].todense(), dtype=np.float64)
        W0_s  = W0[start:end, start:end].toarray().astype(np.float64)
        W1_s  = W1[start:end, start:end]
        W1_re = W1_s.data.real
        W1_im = W1_s.data.imag
        W1_re_csr = sp.csr_matrix((W1_re, W1_s.indices, W1_s.indptr), shape=W1_s.shape)
        W1_im_csr = sp.csr_matrix((W1_im, W1_s.indices, W1_s.indptr), shape=W1_s.shape)

        H0_s = W0_s @ X_s
        A_s  = np.hypot(W1_re_csr @ X_s, W1_im_csr @ X_s)

        def zscore_block(M):
            mu  = M.mean(axis=0)
            std = np.sqrt(np.maximum(((M - mu) ** 2).mean(axis=0), 0.0)) + 1e-10
            return (M - mu) / std

        ZX  = zscore_block(X_s)
        ZH0 = zscore_block(H0_s)
        ZA  = zscore_block(A_s)

        B_rows.append(np.hstack([scale_own * ZX, scale_h0 * ZH0, scale_a * ZA]))

    B = np.vstack(B_rows)  # (n_cells, 3*n_genes)
    _, sv, Vt = np.linalg.svd(B, full_matrices=False)
    n_comps = min(sv.shape[0], 10)
    ev_ref  = (sv[:n_comps] ** 2) / n_cells
    total_var = (sv ** 2).sum() / n_cells
    evr_ref = ev_ref / total_var
    emb_ref = B @ Vt[:n_comps, :].T  # (n_cells, n_comps)
    return emb_ref, ev_ref, evr_ref


# ---------------------------------------------------------------------------
# Test 1: Exactness vs dense reference (CPU)
# ---------------------------------------------------------------------------

def test_agf_cpu_exactness():
    rng = np.random.default_rng(42)
    adata, W0, W1, sample_slices, lambda_val = _make_synthetic_dataset(
        rng, n_per_sample=1000, n_genes=20, n_samples=2, k0=5, k1=10)

    from banksy_pca_asym import run_banksy_pca

    n_comps = 5

    # Dense reference
    emb_ref, ev_ref, evr_ref = _dense_reference(adata, W0, W1, lambda_val, sample_slices)
    emb_ref  = emb_ref[:, :n_comps]
    ev_ref   = ev_ref[:n_comps]
    evr_ref  = evr_ref[:n_comps]

    # gram_cpu in-memory
    emb, ev, evr = run_banksy_pca(
        adata, W0,
        lambda_val=lambda_val,
        n_comps=n_comps,
        zscore='per_batch',
        solver='gram_cpu',
        W_agf=W1,
    )

    # AGF uses float32 hypot — expect slightly more numerical error than M=0
    assert np.allclose(ev,  ev_ref,  rtol=5e-3, atol=1e-4), \
        f"ev mismatch: got {ev}, want {ev_ref}"
    assert np.allclose(evr, evr_ref, rtol=5e-3, atol=1e-4), \
        f"evr mismatch"
    for k in range(n_comps):
        corr = abs(np.corrcoef(emb[:, k], emb_ref[:, k])[0, 1])
        # CPU path uses float32 matmul; float64 ref expects ~0.998-0.999 agreement
        assert corr > 0.995, f"PC{k} corr={corr:.4f} < 0.995"


# ---------------------------------------------------------------------------
# Test 2: Per-cell AGF centering invariant (spatially constant gene)
# ---------------------------------------------------------------------------

def test_agf_centering_invariant():
    rng = np.random.default_rng(7)
    adata, W0, W1, sample_slices, lambda_val = _make_synthetic_dataset(
        rng, n_per_sample=200, n_genes=20, n_samples=2, k0=5, k1=10,
        center_agf=True)

    # Gene 2 in fixture is spatially constant (all ones)
    x_const = np.asarray(adata.X[:, 2].todense()).ravel().astype(np.float64)

    for start, end in sample_slices:
        W1_s = W1[start:end, start:end]
        x_s  = x_const[start:end]
        W1_re = W1_s.data.real
        W1_im = W1_s.data.imag
        W1_re_csr = sp.csr_matrix((W1_re, W1_s.indices, W1_s.indptr), shape=W1_s.shape)
        W1_im_csr = sp.csr_matrix((W1_im, W1_s.indices, W1_s.indptr), shape=W1_s.shape)
        A_const = np.hypot(W1_re_csr @ x_s, W1_im_csr @ x_s)
        # With centering, row-sums of re/im are zero → A approaches zero for constant field
        # Allow small tolerance due to irregular geometry
        assert A_const.max() < 0.1, \
            f"AGF of constant gene too large: max={A_const.max():.4f} (expected ~0)"


# ---------------------------------------------------------------------------
# Test 3 (GPU): Spatial tiling + AGF equivalence
# ---------------------------------------------------------------------------

def test_agf_gpu_tiling_equivalence():
    if not _HAS_GPU:
        print('SKIP: test_agf_gpu_tiling_equivalence — cupy not available')
        return
    rng = np.random.default_rng(99)
    adata, W0, W1, sample_slices, lambda_val = _make_synthetic_dataset(
        rng, n_per_sample=200, n_genes=20, n_samples=2, k0=5, k1=10)

    with tempfile.TemporaryDirectory() as tmpdir:
        import zarr
        from anndata.experimental import write_elem
        zarr_path = os.path.join(tmpdir, 'test.zarr')
        z = zarr.open_group(zarr_path, mode='w')
        write_elem(z, '/', adata)

        from banksy_pca_asym import run_banksy_pca

        n_comps = 5

        emb_base, ev_base, evr_base = run_banksy_pca(
            adata, W0,
            lambda_val=lambda_val,
            n_comps=n_comps,
            zscore='per_batch',
            solver='gram_gpu',
            input_zarr=zarr_path,
            n_tiles=1,
            W_agf=W1,
        )

        emb_t4, ev_t4, evr_t4 = run_banksy_pca(
            adata, W0,
            lambda_val=lambda_val,
            n_comps=n_comps,
            zscore='per_batch',
            solver='gram_gpu',
            input_zarr=zarr_path,
            n_tiles=4,
            W_agf=W1,
        )

        emb_auto, ev_auto, evr_auto = run_banksy_pca(
            adata, W0,
            lambda_val=lambda_val,
            n_comps=n_comps,
            zscore='per_batch',
            solver='gram_gpu',
            input_zarr=zarr_path,
            max_tile_nnz=30_000,
            W_agf=W1,
        )

    for emb_cmp, lbl in [(emb_t4, 'n_tiles=4'), (emb_auto, 'auto')]:
        assert not np.any(np.isnan(emb_cmp)), f"NaN in embeddings ({lbl})"
        assert not np.any(np.isinf(emb_cmp)), f"Inf in embeddings ({lbl})"
        assert np.allclose(ev_base, ev_t4, rtol=1e-4), f"ev mismatch {lbl}"
        for k in range(n_comps):
            corr = abs(np.corrcoef(emb_base[:, k], emb_cmp[:, k])[0, 1])
            assert corr > 0.999, f"{lbl} PC{k} corr={corr:.4f} < 0.999"


# ---------------------------------------------------------------------------
# Test 4: Regression — M=0 path unchanged
# ---------------------------------------------------------------------------

def _dense_reference_m0(adata, W0, lambda_val, sample_slices):
    """Dense brute-force reference for M=0 BANKSY: B = [sqrt(1-lam)*Z(X), sqrt(lam)*Z(W0X)]."""
    n_cells, n_genes = adata.shape
    scale_own = np.sqrt(1.0 - lambda_val)
    scale_nbr = np.sqrt(lambda_val)

    B_rows = []
    for start, end in sample_slices:
        n_s  = end - start
        X_s  = np.array(adata.X[start:end].todense(), dtype=np.float64)
        W0_s = W0[start:end, start:end].toarray().astype(np.float64)
        H0_s = W0_s @ X_s

        def zscore_block(M):
            mu  = M.mean(axis=0)
            std = np.sqrt(np.maximum(((M - mu) ** 2).mean(axis=0), 0.0)) + 1e-10
            return (M - mu) / std

        B_rows.append(np.hstack([scale_own * zscore_block(X_s),
                                  scale_nbr * zscore_block(H0_s)]))

    B = np.vstack(B_rows)
    _, sv, Vt = np.linalg.svd(B, full_matrices=False)
    n_comps = min(sv.shape[0], 5)
    ev_ref   = (sv[:n_comps] ** 2) / n_cells
    total_var = (sv ** 2).sum() / n_cells
    evr_ref  = ev_ref / total_var
    emb_ref  = B @ Vt[:n_comps].T
    return emb_ref, ev_ref, evr_ref


def test_m0_regression():
    """M=0: build_W_block returns single CSR; gram_cpu matches dense SVD reference."""
    from banksy_pca_multi import build_W_block, get_sorted_idx
    from banksy_pca_asym import run_banksy_pca
    import anndata

    rng = np.random.default_rng(13)
    n_per = 100
    n_genes = 20
    lambda_val = 0.2
    n_comps = 5

    X = rng.random((n_per * 2, n_genes)).astype(np.float32)
    X[rng.random(X.shape) < 0.7] = 0.0
    X[:, 0] = 0.0  # all-zero gene edge case

    adata = anndata.AnnData(X=sp.csr_matrix(X))
    adata.obs['sample'] = np.repeat(['a', 'b'], n_per).tolist()
    adata.obs['sample'] = adata.obs['sample'].astype('category')
    adata.obsm['spatial'] = rng.random((n_per * 2, 2))

    idx = get_sorted_idx(adata, batch_key='sample')
    adata = adata[idx].copy()

    W = build_W_block(adata, batch_key='sample', num_neighbours=5, max_m=0)
    assert isinstance(W, sp.csr_matrix), "max_m=0 must return a single csr_matrix, not a tuple"

    sample_slices = [(0, n_per), (n_per, n_per * 2)]
    emb_ref, ev_ref, evr_ref = _dense_reference_m0(adata, W, lambda_val, sample_slices)

    emb, ev, evr = run_banksy_pca(
        adata, W,
        lambda_val=lambda_val,
        n_comps=n_comps,
        zscore='per_batch',
        solver='gram_cpu',
        W_agf=None,
    )

    assert emb.shape == (n_per * 2, n_comps)
    assert not np.any(np.isnan(emb)), "NaN in M=0 embeddings"
    assert np.allclose(ev,  ev_ref,  rtol=1e-3, atol=1e-4), f"ev mismatch: {ev} vs {ev_ref}"
    assert np.allclose(evr, evr_ref, rtol=1e-3, atol=1e-4), "evr mismatch"
    for k in range(n_comps):
        corr = abs(np.corrcoef(emb[:, k], emb_ref[:, k])[0, 1])
        assert corr > 0.999, f"M=0 PC{k} corr={corr:.4f} < 0.999"
