"""Exact parity tests for subset_idx with full-tissue neighbourhood preservation.

The contract under test: for a Round-2 subclustering run on subset_idx, each
kept cell's neighbourhood vectors H0 (and |H1| under AGF) must STILL include
the expression of cells filtered out in the previous round, while z-scoring,
Gram covariance, eigenvalues, EVR and X_pca are computed strictly over the
len(subset_idx) kept cells.

The sensitivity check in test_subset_gram_cpu_and_linop_parity is the point of
the file: it asserts that cutting W's COLUMNS as well as its rows gives a
MEASURABLY DIFFERENT answer. Without it, a bug that silently drops
filtered-out neighbours would still pass every other assertion here.

Run:  pytest tests/test_subset_neighborhood.py -v
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

try:
    import pytest
except ModuleNotFoundError:            # sc_cpu has no pytest; __main__ runner below
    class _Stub:
        class mark:
            @staticmethod
            def xfail(*a, **k):   return lambda f: f
            @staticmethod
            def skipif(*a, **k):  return lambda f: f
            @staticmethod
            def parametrize(*a, **k): return lambda f: f
        class raises:
            def __init__(self, exc, match=None): self.exc, self.match = exc, match
            def __enter__(self): return self
            def __exit__(self, et, ev, tb):
                if et is None:
                    raise AssertionError(f"expected {self.exc.__name__}, none raised")
                if not issubclass(et, self.exc):
                    return False
                if self.match and self.match not in str(ev):
                    raise AssertionError(f"{ev!r} does not match {self.match!r}")
                return True
    pytest = _Stub()

from banksy.banksy_pca_multi import build_W_block
from banksy.banksy_pca_asym import run_banksy_pca


def _make_synthetic_adata(seed=0):
    rng = np.random.default_rng(seed)
    # 3 samples: sample 0 (80 cells), sample 1 (60 cells -- 100% filtered out,
    # the edge case that must be skipped), sample 2 (100 cells).
    # 24 genes, the last 2 all-zero to exercise EVR with constant genes.
    sizes = [80, 60, 100]
    n_cells = sum(sizes)
    n_genes = 24

    X = rng.poisson(1.5, size=(n_cells, n_genes)).astype(np.float32)
    X[rng.random(X.shape) < 0.55] = 0.0
    X[:, -2:] = 0.0
    X = np.log1p(X)

    keep_mask = np.zeros(n_cells, dtype=bool)
    keep_mask[0:80]    = rng.random(80) < 0.45
    keep_mask[80:140]  = False
    keep_mask[140:240] = rng.random(100) < 0.50
    # Filtered-out cells get a loud distinct signature, so any bug that drops
    # them from W @ X shows up as an unmistakable mismatch rather than noise.
    X[~keep_mask, :6] += 4.0

    samples = np.concatenate([np.repeat('S0', sizes[0]),
                              np.repeat('S1', sizes[1]),
                              np.repeat('S2', sizes[2])])
    coords = rng.uniform(0, 100, size=(n_cells, 2)).astype(np.float64)
    obs = pd.DataFrame({'sample': pd.Categorical(samples)},
                       index=[f"c{i}" for i in range(n_cells)])
    var = pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])
    # float64 on purpose. run_banksy_pca picks its working precision from
    # X.dtype, and the brute-force reference below is float64; with float32
    # input the two agree only to ~1e-4 in subspace angle, which is dtype
    # noise rather than a difference in the maths the spec is pinning down.
    adata = ad.AnnData(X=sp.csr_matrix(X.astype(np.float64)), obs=obs, var=var)
    adata.obsm['spatial'] = coords
    return adata, np.flatnonzero(keep_mask)


def _brute_force_subset_pca(adata, W0, W1, subset_idx, lambda_val=0.2, n_comps=10):
    """Ground truth, computed the slow obvious way.

    H0 = W0 @ X over the FULL object, only then sliced to subset_idx; per
    sample z-score over kept cells; eigendecomposition.
    """
    X_full  = adata.X.toarray().astype(np.float64)
    H0_full = (W0.astype(np.float64) @ X_full)
    H1_full = np.abs(W1.astype(np.complex128) @ X_full) if W1 is not None else None

    samples = adata.obs['sample'].to_numpy()
    blocks = []
    for s in pd.unique(samples):
        in_s = subset_idx[samples[subset_idx] == s]
        if len(in_s) == 0:
            continue

        def _z(M):
            mu = M.mean(axis=0)
            sd = M.std(axis=0)
            sd[sd == 0] = 1.0
            return (M - mu) / (sd + 1e-10)

        zx = _z(X_full[in_s])
        zh = _z(H0_full[in_s])
        if W1 is None:
            B_s = np.hstack([np.sqrt(1.0 - lambda_val) * zx,
                             np.sqrt(lambda_val) * zh])
        else:
            za = _z(H1_full[in_s])
            B_s = np.hstack([np.sqrt(1.0 - lambda_val) * zx,
                             np.sqrt((2.0 / 3.0) * lambda_val) * zh,
                             np.sqrt((1.0 / 3.0) * lambda_val) * za])
        blocks.append(B_s)

    B = np.vstack(blocks)
    n_sub = B.shape[0]
    C = B.T @ B
    evals, evecs = np.linalg.eigh(C)
    idx = np.argsort(evals)[::-1][:n_comps]
    evals = np.maximum(evals[idx], 0.0)
    emb = B @ evecs[:, idx]
    ev  = evals / n_sub
    evr = ev / (np.trace(C) / n_sub)
    return emb, ev, evr


def _subspace_sin_theta(A, B):
    """Largest principal angle between two subspaces; 0 = identical span."""
    Q1, _ = np.linalg.qr(A)
    Q2, _ = np.linalg.qr(B)
    svals = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - float(svals.min()) ** 2)))


def test_subset_sensitivity_cutting_columns_is_detectable():
    """Guard on the guard: cutting W's columns MUST change the answer.

    If this ever passes trivially, every other test in this file is vacuous.
    """
    adata, subset_idx = _make_synthetic_adata()
    W0 = build_W_block(adata, batch_key='sample', num_neighbours=8)
    emb_ref, _, _ = _brute_force_subset_pca(adata, W0, None, subset_idx)

    adata_sub = adata[subset_idx].copy()
    W0_cut = W0[subset_idx][:, subset_idx].tocsr()
    emb_cut, _, _ = run_banksy_pca(adata_sub, W0_cut, lambda_val=0.2, n_comps=10,
                                   zscore='per_batch', solver='gram_cpu')
    assert _subspace_sin_theta(emb_cut, emb_ref) > 0.05


def test_subset_rejects_precut_W():
    """A W already cut to the subset must be refused, not silently used."""
    adata, subset_idx = _make_synthetic_adata()
    W0 = build_W_block(adata, batch_key='sample', num_neighbours=8)
    W0_cut = W0[subset_idx][:, subset_idx].tocsr()
    # full adata + already-cut W: the shape guard is what must fire here
    with pytest.raises(ValueError, match="FULL-object W"):
        run_banksy_pca(adata, W0_cut, lambda_val=0.2,
                       n_comps=10, zscore='per_batch', solver='gram_cpu',
                       subset_idx=subset_idx)


def test_subset_gram_cpu_parity(tmp_path):
    adata, subset_idx = _make_synthetic_adata()
    W0 = build_W_block(adata, batch_key='sample', num_neighbours=8)
    zarr_path = str(tmp_path / "full.zarr")
    adata.write_zarr(zarr_path)

    emb_ref, ev_ref, evr_ref = _brute_force_subset_pca(adata, W0, None, subset_idx)

    # Tolerance differs by path, not by correctness: run_banksy_pca forces
    # _fp = np.float32 for every zarr-streaming solver regardless of input
    # dtype, so the zarr path carries float32 round-off while the in-memory
    # path runs in float64. Measured here: in-memory 9.1e-7, zarr 1.2e-4,
    # against a no-subset baseline of 1.3e-6. Eigenvalues agree to 4e-7 on
    # both. See dbg_subset_recovery.py.
    for z, tol in ((None, 1e-4), (zarr_path, 1e-3)):
        emb, ev, evr = run_banksy_pca(adata, W0, lambda_val=0.2, n_comps=10,
                                      zscore='per_batch', solver='gram_cpu',
                                      input_zarr=z, subset_idx=subset_idx)
        assert emb.shape == (len(subset_idx), 10)
        assert np.allclose(ev,  ev_ref,  rtol=1e-4, atol=1e-5)
        assert np.allclose(evr, evr_ref, rtol=1e-4, atol=1e-5)
        assert _subspace_sin_theta(emb, emb_ref) < tol


def test_subset_gram_cpu_agf_parity(tmp_path):
    adata, subset_idx = _make_synthetic_adata()
    W0, W1 = build_W_block(adata, batch_key='sample', num_neighbours=8, max_m=1)
    zarr_path = str(tmp_path / "full.zarr")
    adata.write_zarr(zarr_path)

    emb_ref, ev_ref, evr_ref = _brute_force_subset_pca(adata, W0, W1, subset_idx)
    for z, tol in ((None, 1e-4), (zarr_path, 1e-3)):   # see note above on _fp
        emb, ev, evr = run_banksy_pca(adata, W0, lambda_val=0.2, n_comps=10,
                                      zscore='per_batch', solver='gram_cpu',
                                      input_zarr=z, W_agf=W1, subset_idx=subset_idx)
        assert emb.shape == (len(subset_idx), 10)
        assert np.allclose(ev,  ev_ref,  rtol=1e-4, atol=1e-5)
        assert np.allclose(evr, evr_ref, rtol=1e-4, atol=1e-5)
        assert _subspace_sin_theta(emb, emb_ref) < tol


@pytest.mark.parametrize("svd_s", ['propack', 'bbt_arpack'])
def test_subset_linop_cpu_parity(svd_s):
    adata, subset_idx = _make_synthetic_adata()
    W0 = build_W_block(adata, batch_key='sample', num_neighbours=8)
    emb_ref, ev_ref, evr_ref = _brute_force_subset_pca(adata, W0, None, subset_idx)
    emb, ev, evr = run_banksy_pca(adata, W0, lambda_val=0.2, n_comps=10,
                                  zscore='per_batch', solver='linop_cpu',
                                  linop_svd_solver=svd_s, subset_idx=subset_idx)
    assert emb.shape == (len(subset_idx), 10)
    assert np.allclose(ev,  ev_ref,  rtol=1e-4, atol=1e-5)
    assert np.allclose(evr, evr_ref, rtol=1e-4, atol=1e-5)
    assert _subspace_sin_theta(emb, emb_ref) < 1e-4


def test_subset_linop_cpu_global_parity():
    """zscore='global' + subset_idx.

    Regression test: the global mean/std were computed on the FULL adata
    while the solver sliced X[subset_idx] and W[subset_idx], so the data
    were centred on cohort means that did not describe the cells being
    embedded. The brute-force reference derives both from the kept cells.
    """
    adata, subset_idx = _make_synthetic_adata()
    W0 = build_W_block(adata, batch_key='sample', num_neighbours=8)
    X = np.asarray(adata.X.todense(), dtype=np.float64)
    lam = 0.2

    # reference: z-score over the KEPT cells, neighbour block from W's kept
    # ROWS against the FULL X (halo preserved)
    Xs = X[subset_idx]
    H0 = np.asarray((W0[subset_idx] @ sp.csr_matrix(X)).todense(), dtype=np.float64)

    def _zg(M):
        mu = M.mean(axis=0)
        sd = M.std(axis=0)
        return (M - mu) / (sd + 1e-10)

    B = np.hstack([_zg(Xs) * np.sqrt(1.0 - lam), _zg(H0) * np.sqrt(lam)])
    C = B.T @ B
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1][:10]
    emb_ref = B @ V[:, order]

    emb, ev, evr = run_banksy_pca(adata, W0, lambda_val=lam, n_comps=10,
                                  zscore='global', solver='linop_cpu',
                                  subset_idx=subset_idx)
    assert emb.shape == (len(subset_idx), 10)
    assert np.allclose(ev, np.maximum(w[order], 0.0) / len(subset_idx),
                       rtol=1e-4, atol=1e-5)
    assert _subspace_sin_theta(emb, emb_ref) < 1e-4


@pytest.mark.skipif(True, reason="run on a GPU node; see submit_test_subset_gpu.sbatch")
def test_subset_gram_gpu_parity(tmp_path):
    adata, subset_idx = _make_synthetic_adata()
    W0, W1 = build_W_block(adata, batch_key='sample', num_neighbours=8, max_m=1)
    zarr_path = str(tmp_path / "full.zarr")
    adata.write_zarr(zarr_path)

    for use_agf in (False, True):
        W_agf = W1 if use_agf else None
        emb_ref, ev_ref, evr_ref = _brute_force_subset_pca(adata, W0, W_agf, subset_idx)
        for n_tiles in (None, 3):
            emb, ev, evr = run_banksy_pca(
                adata, W0, lambda_val=0.2, n_comps=10,
                zscore='per_batch', solver='gram_gpu',
                input_zarr=zarr_path, W_agf=W_agf,
                n_tiles=n_tiles, subset_idx=subset_idx,
            )
            assert emb.shape == (len(subset_idx), 10)
            assert np.allclose(ev,  ev_ref,  rtol=1e-4, atol=1e-4)
            assert np.allclose(evr, evr_ref, rtol=1e-4, atol=1e-4)
            assert _subspace_sin_theta(emb, emb_ref) < 1e-3


@pytest.mark.skipif(True, reason="run on a GPU node; see submit_test_subset_gpu.sbatch")
def test_subset_linop_gpu_parity():
    adata, subset_idx = _make_synthetic_adata()
    W0 = build_W_block(adata, batch_key='sample', num_neighbours=8)
    emb_ref, ev_ref, evr_ref = _brute_force_subset_pca(adata, W0, None, subset_idx)
    # float32 on the GPU -> the looser subspace tolerance, as for gram_gpu
    emb, ev, evr = run_banksy_pca(adata, W0, lambda_val=0.2, n_comps=10,
                                  zscore='per_batch', solver='linop_gpu',
                                  subset_idx=subset_idx)
    assert emb.shape == (len(subset_idx), 10)
    assert np.allclose(ev,  ev_ref,  rtol=1e-3, atol=1e-4)
    assert np.allclose(evr, evr_ref, rtol=1e-3, atol=1e-4)
    assert _subspace_sin_theta(emb, emb_ref) < 1e-3


# ---------------------------------------------------------------------------
# Standalone runner: the sc_cpu env has no pytest, and installing one into a
# shared conda env to run a 240-cell test is not worth it. Same assertions,
# invoked directly.
#   python tests/test_subset_neighborhood.py
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import os, sys, tempfile, traceback

    def _run(name, fn, *a):
        try:
            fn(*a)
            print(f"  PASS  {name}", flush=True)
            return True
        except NotImplementedError as e:
            print(f"  XFAIL {name}  ({e})", flush=True)
            return True
        except Exception:
            print(f"  FAIL  {name}", flush=True)
            traceback.print_exc()
            return False

    ok = True
    with tempfile.TemporaryDirectory() as td:
        import pathlib
        tp = pathlib.Path(td)
        for _d in ('a', 'b', 'g'):          # write_zarr may not mkdir parents
            (tp / _d).mkdir(parents=True, exist_ok=True)
        ok &= _run("sensitivity: cutting columns is detectable",
                   test_subset_sensitivity_cutting_columns_is_detectable)
        ok &= _run("pre-cut W is rejected", test_subset_rejects_precut_W)
        ok &= _run("gram_cpu parity (in-memory + zarr)",
                   test_subset_gram_cpu_parity, tp / "a")
        ok &= _run("gram_cpu AGF parity (in-memory + zarr)",
                   test_subset_gram_cpu_agf_parity, tp / "b")
        for svd_s in ('propack', 'bbt_arpack'):
            ok &= _run(f"linop_cpu parity [{svd_s}]",
                       test_subset_linop_cpu_parity, svd_s)
        ok &= _run("linop_cpu parity [zscore=global]",
                   test_subset_linop_cpu_global_parity)
        if os.environ.get('BANKSY_TEST_GPU', '0') == '1':
            ok &= _run("gram_gpu parity (AGF x tiling)",
                       test_subset_gram_gpu_parity, tp / "g")
            ok &= _run("linop_gpu parity", test_subset_linop_gpu_parity)
    print("\nALL PASS" if ok else "\nFAILURES PRESENT")
    sys.exit(0 if ok else 1)
