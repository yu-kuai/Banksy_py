"""Exact parity tests for asymmetric gene sets (genes_self != genes_nbr) in gram_cpu / gram_gpu."""
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

# ---------------------------------------------------------------------------
# pytest is not installed in sc_cpu; keep the file importable and runnable.
# ---------------------------------------------------------------------------
try:
    import pytest                                       # noqa: F811
except ImportError:                                     # pragma: no cover
    class _Mark:
        def __getattr__(self, _):
            def deco(*a, **k):
                return (lambda f: f) if (a and callable(a[0])) else (lambda f: f)
            return deco

    class pytest:                                       # noqa: N801
        mark = _Mark()

        @staticmethod
        def skip(*a, **k):
            raise NotImplementedError(a[0] if a else 'skipped')

        class raises:
            def __init__(self, exc, match=None):
                self.exc, self.match = exc, match

            def __enter__(self):
                return self

            def __exit__(self, t, v, tb):
                if t is None:
                    raise AssertionError(f"{self.exc.__name__} not raised")
                return issubclass(t, self.exc)

from banksy.banksy_pca_multi import build_W_block
from banksy.banksy_pca_asym import run_banksy_pca


def _make_adata(seed=1):
    rng = np.random.default_rng(seed)
    sizes = [70, 50, 90]
    n_cells, n_genes = sum(sizes), 24
    X = rng.poisson(1.5, size=(n_cells, n_genes)).astype(np.float32)
    X[rng.random(X.shape) < 0.5] = 0.0
    X = np.log1p(X)

    keep = np.zeros(n_cells, dtype=bool)
    keep[0:70]    = rng.random(70) < 0.5
    keep[70:120]  = False   # empty sample edge case
    keep[120:210] = rng.random(90) < 0.5
    X[~keep, :6] += 3.5     # distinct filtered-out neighbour signal

    samples = np.concatenate([np.repeat('S0', 70), np.repeat('S1', 50), np.repeat('S2', 90)])
    obs = pd.DataFrame({'sample': pd.Categorical(samples)},
                       index=[f"c{i}" for i in range(n_cells)])
    var = pd.DataFrame(index=[f"g{j}" for j in range(n_genes)])
    adata = ad.AnnData(X=sp.csr_matrix(X.astype(np.float64)), obs=obs, var=var)
    adata.obsm['spatial'] = rng.uniform(0, 100, size=(n_cells, 2))
    return adata, np.flatnonzero(keep)


def _subspace_sin_theta(A, B):
    Q1, _ = np.linalg.qr(A)
    Q2, _ = np.linalg.qr(B)
    svals = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - float(svals.min()) ** 2)))


def test_asymmetric_gram_cpu_matches_linop(tmp_path):
    adata, subset_idx = _make_adata()
    W0, W1 = build_W_block(adata, batch_key='sample', num_neighbours=8, max_m=1)
    zarr_path = str(tmp_path / "full.zarr")
    adata.write_zarr(zarr_path)

    genes_self = [f"g{j}" for j in [0, 2, 5, 7, 9, 11, 14, 16, 19, 22]]  # 10 HVGs

    for sub in (None, subset_idx):
        for genes_nbr in (None, [f"g{j}" for j in range(5, 20)]):
            emb_ref, ev_ref, evr_ref = run_banksy_pca(
                adata, W0, genes_self=genes_self, genes_nbr=genes_nbr,
                lambda_val=0.2, n_comps=8, zscore='per_batch',
                solver='linop_cpu', subset_idx=sub,
            )
            for z, tol in ((None, 1e-4), (zarr_path, 1e-3)):
                emb, ev, evr = run_banksy_pca(
                    adata, W0, genes_self=genes_self, genes_nbr=genes_nbr,
                    lambda_val=0.2, n_comps=8, zscore='per_batch',
                    solver='gram_cpu', input_zarr=z, subset_idx=sub,
                )
                assert emb.shape == emb_ref.shape
                assert np.allclose(ev,  ev_ref,  rtol=1e-4, atol=1e-4)
                assert np.allclose(evr, evr_ref, rtol=1e-4, atol=1e-4)
                assert _subspace_sin_theta(emb, emb_ref) < tol

    # Also check M=1 AGF asymmetric (in-memory vs zarr parity)
    emb_mem, ev_mem, evr_mem = run_banksy_pca(
        adata, W0, genes_self=genes_self, genes_nbr=None,
        lambda_val=0.2, n_comps=8, zscore='per_batch',
        solver='gram_cpu', W_agf=W1, subset_idx=subset_idx,
    )
    emb_zr, ev_zr, evr_zr = run_banksy_pca(
        adata, W0, genes_self=genes_self, genes_nbr=None,
        lambda_val=0.2, n_comps=8, zscore='per_batch',
        solver='gram_cpu', input_zarr=zarr_path, W_agf=W1, subset_idx=subset_idx,
    )
    assert np.allclose(ev_zr,  ev_mem,  rtol=1e-4, atol=1e-4)
    assert np.allclose(evr_zr, evr_mem, rtol=1e-4, atol=1e-4)
    assert _subspace_sin_theta(emb_zr, emb_mem) < 1e-3


@pytest.mark.skipif(os.environ.get('BANKSY_TEST_GPU', '0') != '1',
                    reason="Set BANKSY_TEST_GPU=1 on a GPU node")
def test_asymmetric_gram_gpu_parity(tmp_path):
    adata, subset_idx = _make_adata()
    W0, W1 = build_W_block(adata, batch_key='sample', num_neighbours=8, max_m=1)
    zarr_path = str(tmp_path / "full.zarr")
    adata.write_zarr(zarr_path)

    genes_self = [f"g{j}" for j in [0, 2, 5, 7, 9, 11, 14, 16, 19, 22]]
    # genes_nbr=None  -> nbr_rel is None, the --n_hvg_self production case.
    # genes_nbr=range -> nbr_rel is a strict subset of the loaded union, so
    #   the builders narrow X to n_nbr while recovery must keep n_load. That
    #   asymmetry is what the CPU test covers and the GPU one previously did
    #   not, which is why two width bugs went unseen here.
    for genes_nbr in (None, [f"g{j}" for j in range(5, 20)]):
        for use_agf in (False, True):
            W_agf = W1 if use_agf else None
            for sub in (None, subset_idx):
                emb_ref, ev_ref, evr_ref = run_banksy_pca(
                    adata, W0, genes_self=genes_self, genes_nbr=genes_nbr,
                    lambda_val=0.2, n_comps=8, zscore='per_batch',
                    solver='gram_cpu', W_agf=W_agf, subset_idx=sub,
                )
                for n_tiles in (None, 3):
                    emb, ev, evr = run_banksy_pca(
                        adata, W0, genes_self=genes_self, genes_nbr=genes_nbr,
                        lambda_val=0.2, n_comps=8, zscore='per_batch',
                        solver='gram_gpu', input_zarr=zarr_path,
                        W_agf=W_agf, n_tiles=n_tiles, subset_idx=sub,
                    )
                    tag = (f"nbr={'None' if genes_nbr is None else 'subset'} "
                           f"agf={use_agf} sub={sub is not None} "
                           f"tiles={n_tiles}")
                    assert emb.shape == emb_ref.shape, tag
                    assert np.allclose(ev,  ev_ref,  rtol=1e-4, atol=1e-4), tag
                    assert np.allclose(evr, evr_ref, rtol=1e-4, atol=1e-4), tag
                    assert _subspace_sin_theta(emb, emb_ref) < 1e-3, tag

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
        for _d in ('cpu', 'gpu'):
            (tp / _d).mkdir(parents=True, exist_ok=True)
        ok &= _run("gram_cpu asymmetric == linop_cpu (zarr+mem, M0+AGF, full+subset)",
                   test_asymmetric_gram_cpu_matches_linop, tp / 'cpu')
        if os.environ.get('BANKSY_TEST_GPU', '0') == '1':
            ok &= _run("gram_gpu asymmetric parity (AGF x tiling x subset)",
                       test_asymmetric_gram_gpu_parity, tp / 'gpu')
    print("\nALL PASS" if ok else "\nFAILURES PRESENT")
    sys.exit(0 if ok else 1)
