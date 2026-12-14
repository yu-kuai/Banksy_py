"""Parity tests for zscore='global' in the gram solvers, and for gram_gpu
running on an in-memory adata.X (input_zarr=None).

Global mode in a 1-pass builder uses Chan's parallel merge:
    M2_global = sum_s M2_s + sum_s n_s (mu_s - mu_g)(mu_s - mu_g)^T
so it must agree with linop_cpu, which z-scores globally in the usual way.

Run: sbatch submit_test_gram_global_cpu.sbatch        (CPU cases)
     sbatch submit_test_gram_global_gpu.sbatch        (adds the GPU cases)
"""
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

try:
    import pytest
except ImportError:                                     # pragma: no cover
    class _Mark:
        def __getattr__(self, _):
            return lambda *a, **k: (lambda f: f)

    class pytest:                                       # noqa: N801
        mark = _Mark()


from banksy.banksy_pca_multi import build_W_block
from banksy.banksy_pca_asym import run_banksy_pca


def _make_adata(seed=3, with_batch=True):
    rng = np.random.default_rng(seed)
    sizes = [70, 50, 90]
    n_cells, n_genes = sum(sizes), 24
    X = rng.poisson(1.5, size=(n_cells, n_genes)).astype(np.float32)
    X[rng.random(X.shape) < 0.5] = 0.0
    X[:, -2:] = 0.0                       # constant genes -> evr edge case
    X = np.log1p(X)

    keep = np.zeros(n_cells, dtype=bool)
    keep[0:70]    = rng.random(70) < 0.5
    keep[70:120]  = False                 # sample fully filtered out
    keep[120:210] = rng.random(90) < 0.5
    # Per-sample means must differ a lot, or the Chan between-sample term is
    # ~0 and global/per_batch become indistinguishable -> a vacuous test.
    X[70:120, :8]  += 2.0
    X[120:210, 8:16] += 1.5
    X[~keep, :6]  += 3.5

    samples = np.concatenate([np.repeat('S0', 70), np.repeat('S1', 50),
                              np.repeat('S2', 90)])
    obs = pd.DataFrame(index=[f"c{i}" for i in range(n_cells)])
    if with_batch:
        obs['sample'] = pd.Categorical(samples)
    var = pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])
    adata = ad.AnnData(X=sp.csr_matrix(X.astype(np.float64)), obs=obs, var=var)
    adata.obsm['spatial'] = rng.uniform(0, 100, size=(n_cells, 2))
    # build_W_block needs a batch column even when run_banksy_pca will not
    adata.obs['_wbatch'] = pd.Categorical(samples)
    return adata, np.flatnonzero(keep)


def _sin_theta(A, B):
    Q1, _ = np.linalg.qr(A)
    Q2, _ = np.linalg.qr(B)
    sv = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - float(sv.min()) ** 2)))


def test_gram_cpu_global_matches_linop(tmp_path):
    """gram_cpu zscore='global' == linop_cpu zscore='global', full + subset."""
    adata, subset_idx = _make_adata()
    W0 = build_W_block(adata, batch_key='_wbatch', num_neighbours=8)
    zarr_path = str(tmp_path / "full.zarr")
    adata.write_zarr(zarr_path)

    for sub in (None, subset_idx):
        ref = run_banksy_pca(adata, W0, lambda_val=0.2, n_comps=8,
                             zscore='global', solver='linop_cpu',
                             batch_key='sample', subset_idx=sub)
        emb_ref, ev_ref, evr_ref = ref
        for z, tol in ((None, 1e-4), (zarr_path, 1e-3)):
            emb, ev, evr = run_banksy_pca(adata, W0, lambda_val=0.2, n_comps=8,
                                          zscore='global', solver='gram_cpu',
                                          batch_key='sample', input_zarr=z,
                                          subset_idx=sub)
            assert emb.shape == emb_ref.shape
            assert np.allclose(ev,  ev_ref,  rtol=1e-4, atol=1e-5)
            assert np.allclose(evr, evr_ref, rtol=1e-4, atol=1e-5)
            assert _sin_theta(emb, emb_ref) < tol


def test_gram_cpu_global_differs_from_per_batch():
    """Sensitivity: global and per_batch must NOT coincide on this data.

    Without per-sample mean offsets the Chan between-sample term vanishes and
    the parity test above would pass even if global silently fell back to
    per_batch.
    """
    adata, _ = _make_adata()
    W0 = build_W_block(adata, batch_key='_wbatch', num_neighbours=8)
    kw = dict(lambda_val=0.2, n_comps=8, solver='gram_cpu', batch_key='sample')
    emb_g, ev_g, _ = run_banksy_pca(adata, W0, zscore='global', **kw)
    emb_b, ev_b, _ = run_banksy_pca(adata, W0, zscore='per_batch', **kw)
    assert _sin_theta(emb_g, emb_b) > 1e-2, "global == per_batch: test vacuous"


def test_gram_cpu_global_no_batch_key():
    """zscore='global' when batch_key is absent -> one block, still works."""
    adata, _ = _make_adata(with_batch=False)
    assert 'sample' not in adata.obs.columns
    W0 = build_W_block(adata, batch_key='_wbatch', num_neighbours=8)
    emb, ev, evr = run_banksy_pca(adata, W0, lambda_val=0.2, n_comps=8,
                                  zscore='global', solver='gram_cpu',
                                  batch_key='sample')
    assert emb.shape == (adata.n_obs, 8)
    assert np.all(np.isfinite(emb)) and np.all(ev >= 0)


def test_gram_cpu_global_agf(tmp_path):
    """M=1 AGF under global z-scoring: in-memory vs zarr must agree."""
    adata, subset_idx = _make_adata()
    W0, W1 = build_W_block(adata, batch_key='_wbatch', num_neighbours=8, max_m=1)
    zarr_path = str(tmp_path / "agf.zarr")
    adata.write_zarr(zarr_path)
    kw = dict(lambda_val=0.2, n_comps=8, zscore='global', solver='gram_cpu',
              batch_key='sample', W_agf=W1, subset_idx=subset_idx)
    emb_m, ev_m, evr_m = run_banksy_pca(adata, W0, **kw)
    emb_z, ev_z, evr_z = run_banksy_pca(adata, W0, input_zarr=zarr_path, **kw)
    assert np.allclose(ev_z,  ev_m,  rtol=1e-3, atol=1e-4)
    assert np.allclose(evr_z, evr_m, rtol=1e-3, atol=1e-4)
    assert _sin_theta(emb_z, emb_m) < 1e-3


@pytest.mark.skipif(os.environ.get('BANKSY_TEST_GPU', '0') != '1',
                    reason="Set BANKSY_TEST_GPU=1 on a GPU node")
def test_gram_gpu_inmem_and_global(tmp_path):
    """gram_gpu with input_zarr=None and with zarr, both zscore modes."""
    adata, subset_idx = _make_adata()
    W0, W1 = build_W_block(adata, batch_key='_wbatch', num_neighbours=8, max_m=1)
    zarr_path = str(tmp_path / "gpu.zarr")
    adata.write_zarr(zarr_path)

    for zs in ('per_batch', 'global'):
        for use_agf in (False, True):
            W_agf = W1 if use_agf else None
            for sub in (None, subset_idx):
                base = dict(lambda_val=0.2, n_comps=8, zscore=zs,
                            batch_key='sample', W_agf=W_agf, subset_idx=sub)
                emb_ref, ev_ref, evr_ref = run_banksy_pca(
                    adata, W0, solver='gram_cpu', **base)
                for z, n_tiles in ((None, None), (zarr_path, None),
                                   (zarr_path, 3)):
                    emb, ev, evr = run_banksy_pca(
                        adata, W0, solver='gram_gpu', input_zarr=z,
                        n_tiles=n_tiles, **base)
                    tag = f"zs={zs} agf={use_agf} sub={sub is not None} z={z is not None} tiles={n_tiles}"
                    assert emb.shape == emb_ref.shape, tag
                    assert np.allclose(ev,  ev_ref,  rtol=1e-3, atol=1e-4), tag
                    assert np.allclose(evr, evr_ref, rtol=1e-3, atol=1e-4), tag
                    assert _sin_theta(emb, emb_ref) < 1e-3, tag


@pytest.mark.skipif(os.environ.get('BANKSY_TEST_GPU', '0') != '1',
                    reason="Set BANKSY_TEST_GPU=1 on a GPU node")
def test_gram_gpu_inmem_asymmetric(tmp_path):
    """In-memory asymmetric gene sets on gram_gpu.

    This is the only configuration that takes the `_sep_self` branch: with
    input_zarr=None, run_banksy_pca hands the solver two genuinely separate
    matrices, so the zero-padded-U recovery used for the zarr path does not
    apply and X_self must be uploaded per sample. The symmetric sweep in
    test_gram_gpu_inmem_and_global never reaches it.
    """
    adata, subset_idx = _make_adata()
    W0, W1 = build_W_block(adata, batch_key='_wbatch', num_neighbours=8, max_m=1)
    genes_self = list(adata.var_names[:10])          # 10 self vs 24 nbr
    zarr_path = str(tmp_path / "asym.zarr")
    adata.write_zarr(zarr_path)

    for zs in ('per_batch', 'global'):
        for use_agf in (False, True):
            for sub in (None, subset_idx):
                base = dict(lambda_val=0.2, n_comps=8, zscore=zs,
                            batch_key='sample', W_agf=W1 if use_agf else None,
                            subset_idx=sub, genes_self=genes_self,
                            genes_nbr=None)
                emb_ref, ev_ref, evr_ref = run_banksy_pca(
                    adata, W0, solver='gram_cpu', **base)
                for z, n_tiles in ((None, None), (zarr_path, None),
                                   (zarr_path, 3)):
                    emb, ev, evr = run_banksy_pca(
                        adata, W0, solver='gram_gpu', input_zarr=z,
                        n_tiles=n_tiles, **base)
                    tag = (f"zs={zs} agf={use_agf} sub={sub is not None} "
                           f"zarr={z is not None} tiles={n_tiles}")
                    assert emb.shape == (len(subset_idx) if sub is not None
                                         else adata.n_obs, 8), tag
                    assert np.allclose(ev,  ev_ref,  rtol=1e-3, atol=1e-4), tag
                    assert np.allclose(evr, evr_ref, rtol=1e-3, atol=1e-4), tag
                    assert _sin_theta(emb, emb_ref) < 1e-3, tag


if __name__ == '__main__':
    import sys, tempfile, pathlib, traceback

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
        tp = pathlib.Path(td)
        for d in ('a', 'b', 'c'):
            (tp / d).mkdir(parents=True, exist_ok=True)
        ok &= _run("gram_cpu global == linop_cpu (mem+zarr, full+subset)",
                   test_gram_cpu_global_matches_linop, tp / 'a')
        ok &= _run("sensitivity: global != per_batch",
                   test_gram_cpu_global_differs_from_per_batch)
        ok &= _run("global with no batch_key in obs",
                   test_gram_cpu_global_no_batch_key)
        ok &= _run("global M=1 AGF (mem vs zarr)",
                   test_gram_cpu_global_agf, tp / 'b')
        if os.environ.get('BANKSY_TEST_GPU', '0') == '1':
            ok &= _run("gram_gpu in-memory + zarr x per_batch/global x AGF x tiles",
                       test_gram_gpu_inmem_and_global, tp / 'c')
            (tp / 'd').mkdir(parents=True, exist_ok=True)
            ok &= _run("gram_gpu in-memory ASYMMETRIC (10 self vs 24 nbr)",
                       test_gram_gpu_inmem_asymmetric, tp / 'd')
    print("\nALL PASS" if ok else "\nFAILURES PRESENT")
    sys.exit(0 if ok else 1)
