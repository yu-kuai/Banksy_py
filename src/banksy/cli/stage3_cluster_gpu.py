"""
step2_banksy_cluster_gpu.py

GPU twin of step2_banksy_cluster_cpu.py: same seven phases, same arguments,
same outputs -- BANKSY PCA through leiden in one script.

    Phase 1  load stacked.zarr
    Phase 2  build W + run_banksy_pca(--solver, default linop_gpu)
    Phase 3  Harmony      (rapids_singlecell, GPU)
    Phase 4  Neighbors    (GPU)
    Phase 5  UMAP         (GPU)
    Phase 6  Leiden       (GPU)
    Phase 7  Plots

Built by splicing the two scripts it replaces, so each half stays identical
to the version that produced the published runs:
  Phases 1-2 from sc_dask_pipeline_post_pca_linop_zarr_h5ad_v3.py (CPU)
  Phases 3-7 from sc_dask_pipeline_post_pca_linop_zarr_h5ad_v2_rapids.py

WHY THIS EXISTS. Until now the GPU route needed two submissions: a CPU job
for the PCA, then a rapids job for everything after it, because the PCA
solver and the clustering stack live in different scripts. That split was an
accident of how the code grew, not a requirement -- run_banksy_pca already
has GPU solvers. This runs the whole of step 2 in one job.

NOT interchangeable with the CPU script run for run: the GPU solvers use
float32, while the CPU path can take --fp64 for double-precision PROPACK.
Embeddings will differ in the last digits and leiden labels can differ at
cluster boundaries. Pick one per cohort and stay with it.
"""

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import anndata as ad
import scanpy as sc
import zarr
import cupy as cp
import rapids_singlecell as rsc
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator

# Pool allocator up front: rsc Harmony and UMAP allocate and free large
# blocks repeatedly, and without a pool cupy returns them to the driver
# each time, which fragments VRAM and OOMs on a full-cohort run.
rmm.reinitialize(managed_memory=False, pool_allocator=True)
cp.cuda.set_allocator(rmm_cupy_allocator)

from anndata._io.specs import read_elem, write_elem

pd.options.mode.string_storage = "python"
pd.options.future.infer_string = False

# banksy_pca_multi and banksy_pca_asym live one level up in scripts/
_SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.abspath(_SCRIPTS_DIR))

from banksy_pca_multi import get_sorted_idx, build_W_block
from banksy_pca_asym import run_banksy_pca


def format_elapsed(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m:02d}m {s:02d}s"


def write_to_stacked(stacked_zarr_path, key, value):
    z = zarr.open_group(stacked_zarr_path, mode='a', zarr_format=2)
    write_elem(z, key, value)
    print(f"  → stacked.zarr/{key}")



def _to_scipy(m):
    return m.get() if hasattr(m, 'get') else m


def _to_numpy(a):
    return cp.asnumpy(a) if isinstance(a, cp.ndarray) else np.array(a)


def _adata_to_cpu_safe(adata):
    """Convert all cupy arrays in adata obsm/obsp to numpy/scipy in-place."""
    for k in list(adata.obsm.keys()):
        if isinstance(adata.obsm[k], cp.ndarray):
            adata.obsm[k] = cp.asnumpy(adata.obsm[k])
    for k in list(adata.obsp.keys()):
        adata.obsp[k] = _to_scipy(adata.obsp[k])


def _fix_string_dtypes(adata):
    """Fix Arrow string dtypes that h5ad cannot serialize."""
    for col in adata.obs.columns:
        if hasattr(adata.obs[col], 'array') and isinstance(
            adata.obs[col].array, pd.arrays.ArrowStringArray
        ):
            adata.obs[col] = adata.obs[col].astype(str)
    if hasattr(adata.obs.index, 'dtype'):
        adata.obs.index = adata.obs.index.astype(str)


def write_h5ad_checkpoint(adata, h5ad_path):
    """Convert GPU arrays to CPU and write h5ad."""
    _adata_to_cpu_safe(adata)
    _fix_string_dtypes(adata)
    adata.write_h5ad(h5ad_path)
    size_gb = os.path.getsize(h5ad_path) / 1e9
    print(f"  → stacked.h5ad  ({size_gb:.2f} GB)")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output_dir', required=True,
                        help='Directory containing stacked.zarr and sample_lambda_vals.csv')
    parser.add_argument('--save_dir', required=False, default=None,
                        help='Where to write plots and params. Defaults to --output_dir.')
    parser.add_argument('--harmony_cols', required=False, default='sample')
    parser.add_argument('--no_harmony', action='store_true')
    parser.add_argument('--harmony_theta', type=float, default=2.0)
    parser.add_argument('--n_neighbors', type=int, default=30)
    parser.add_argument('--metric', default='cosine')
    parser.add_argument('--min_dist', type=float, default=0.3)
    parser.add_argument('--cluster_n_neighbors', type=int, default=20)
    parser.add_argument('--cluster_metric', default='euclidean')
    parser.add_argument('--cluster_n_pcs', type=int, default=10)
    parser.add_argument('--n_comps', type=int, default=50)
    parser.add_argument('--fp64', action='store_true', default=True,
                        help='promote X to float64 before the PCA, forcing '
                             'double-precision PROPACK. DEFAULT ON since '
                             '2026-09-24. banksy_pca_asym.py:813 takes its '
                             'working dtype from X, and the zarrs hold float32, '
                             'so without this svds runs in single precision. '
                             'That is unsatisfiable at scale: svds is asked to '
                             'converge to machine epsilon (tol=0), but float32 '
                             'accumulation error over millions of cells is '
                             '~1e-4, orders of magnitude worse. Observed as '
                             '"k=50 singular triplets did not converge within '
                             'kmax=500" at 2.38M cells (job 993650) and 4.32M '
                             'cells (job 971750), and a segfault at 11.9M '
                             '(job 913949). kmax is fixed at 10*k inside the '
                             'package, so precision is the only lever here.')
    parser.add_argument('--fp32', dest='fp64', action='store_false',
                        help='keep X in float32, halving the memory of the '
                             'values array. Needed for the 100M-cell scale '
                             'test, where Lanczos memory is the binding '
                             'constraint; unreliable above ~1M cells.')
    parser.add_argument('--leiden_resolution', type=float, default=0.6)
    parser.add_argument('--num_neighbours', type=int, default=15,
                        help='Spatial k-NN for BANKSY graph (default: 15)')
    parser.add_argument('--nbr_weight_decay', default='scaled_gaussian',
                        help='Spatial kernel (default: scaled_gaussian)')
    parser.add_argument('--zscore', default='per_batch',
                        choices=['global', 'per_batch'],
                        help='Z-scoring mode for run_banksy_pca (default: per_sample)')
    parser.add_argument('--lambda_val', type=float, default=None,
                        help='Override lambda (default: read from sample_lambda_vals.csv)')
    parser.add_argument('--resume', action='store_true',
                        help='Skip stages whose outputs already exist in stacked.zarr.')
    parser.add_argument('--solver', default='linop_gpu',
                        choices=['linop_gpu', 'dask_gpu', 'sparse_cov_gpu',
                                 'linop_cpu', 'dask_cpu', 'sparse_cov_cpu'],
                        help='BANKSY PCA solver. Default linop_gpu. The CPU '
                             'solvers are accepted so this script can be run '
                             'end-to-end on a node without a GPU for the PCA '
                             'while still using rapids for the rest.')
    parser.add_argument('--spread', type=float, default=1.0,
                        help='UMAP spread. From the rapids post-PCA script; '
                             'the CPU script has no equivalent because its '
                             'scanpy UMAP call does not expose it.')
    parser.add_argument('--leiden_graph', default='umap',
                        choices=['umap', 'cluster'],
                        help="which neighbour graph Leiden clusters on. "
                             "DEFAULT CHANGED 2026-09-17 from 'cluster' to "
                             "'umap'. 'umap' is the k=30 / 20-PC / cosine "
                             "graph that also positions the UMAP, so clusters "
                             "look coherent in the embedding. 'cluster' is the "
                             "k=20 / 10-PC / euclidean graph that every run "
                             "before that date used -- pass it explicitly to "
                             "reproduce an older result.")
    parser.add_argument('--leiden_use_umap_graph', action='store_true',
                        help='deprecated no-op; umap is now the default. Kept '
                             'so older callers do not break.')
    args = parser.parse_args()

    output_dir      = args.output_dir
    save_dir        = args.save_dir if args.save_dir is not None else output_dir
    stacked_zarr_path = f"{output_dir}/stacked.zarr"
    harmony_cols    = [c.strip() for c in args.harmony_cols.split(',')]

    os.makedirs(save_dir, exist_ok=True)

    params = {
        "script": "sc_dask_pipeline_post_pca_linop_zarr_h5ad_v2.py",
        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "args": {**vars(args), "save_dir_resolved": save_dir,
                 "harmony_cols_resolved": harmony_cols},
    }
    with open(f"{save_dir}/params_post_pca_linop_v2.json", 'w') as _f:
        json.dump(params, _f, indent=2)
    print(f"Saved params_post_pca_linop.json")

    script_start = time.time()

    # ============================================================================
    # Phase 1: Load stacked.zarr
    # ============================================================================
    print("\n" + "=" * 60)
    print("[Phase 1] Loading stacked.zarr")
    print("=" * 60)
    phase1_start = time.time()

    # stacked.zarr was built by concatenating h5ads in sample order → cells are already
    # sample-contiguous.  No sorting needed: load adata directly, then build W.
    # This avoids the 2× X sort peak entirely.

    z_load = zarr.open_group(stacked_zarr_path, mode='r', zarr_format=2)
    has_spatial = ('obsm' in z_load and 'spatial' in z_load['obsm'])

    print(f"  Loading X, obs, var, spatial ...")
    X_load       = read_elem(z_load['X'])
    obs_load     = read_elem(z_load['obs'])
    var_load     = read_elem(z_load['var'])
    spatial_load = read_elem(z_load['obsm/spatial']) if has_spatial else None
    del z_load; gc.collect()

    adata = ad.AnnData(X=X_load, obs=obs_load, var=var_load)
    del X_load, obs_load, var_load; gc.collect()
    if spatial_load is not None:
        adata.obsm['spatial'] = spatial_load
        del spatial_load; gc.collect()

    print(f"  shape: {adata.shape}")
    print(f"  obs columns: {list(adata.obs.columns)}")
    print(f"  X type: {type(adata.X)}  dtype: {adata.X.dtype}")
    print(f"  obsm keys: {list(adata.obsm.keys())}")

    if 'sample' not in adata.obs.columns:
        adata.obs['sample'] = adata.obs_names.str.rsplit('_', n=1).str[-1]
        print(f"  Derived 'sample' from obs_names")

    # Read lambda
    if args.lambda_val is not None:
        lambda_val = args.lambda_val
        print(f"  lambda_val: {lambda_val}  (from --lambda_val)")
    else:
        lam_csv = pd.read_csv(f"{output_dir}/sample_lambda_vals.csv")
        unique_lambdas = lam_csv['lambda'].unique()
        assert len(unique_lambdas) == 1, \
            f"Multiple lambda values found: {unique_lambdas}. Use --lambda_val to override."
        lambda_val = float(unique_lambdas[0])
        print(f"  lambda_val: {lambda_val}  (from sample_lambda_vals.csv)")

    phase1_elapsed = time.time() - phase1_start
    print(f"[Phase 1 complete] {format_elapsed(phase1_elapsed)}")

    # ============================================================================
    # Phase 2: Build W + PCA (linop_cpu)
    # ============================================================================
    print("\n" + "=" * 60)
    print(f"[Phase 2] Build W + run_banksy_pca({args.solver})"
          f"  n_comps={args.n_comps}  zscore={args.zscore}  lambda={lambda_val}")
    print("=" * 60)
    phase2_start = time.time()

    z_stacked  = zarr.open_group(stacked_zarr_path, mode='r', zarr_format=2)
    pca_exists = args.resume and 'obsm' in z_stacked and 'X_pca' in z_stacked['obsm']

    if pca_exists:
        print(f"  [RESUME] Loading X_pca from stacked.zarr")
        X_pca       = np.asarray(read_elem(z_stacked['obsm/X_pca']))
        obs_metadata = read_elem(z_stacked['obs'])
        var_metadata = read_elem(z_stacked['var'])
        print(f"  X_pca: {X_pca.shape}")
    else:
        # Build W directly from adata.  The zarr was created by concatenating samples
        # in order, so adata is already sample-contiguous — block_diag is correct.
        t_w = time.time()
        print(f"  Building spatial graph (k={args.num_neighbours}, "
              f"decay={args.nbr_weight_decay}) ...")
        w_path = f"{output_dir}/W_block.npz"
        if os.path.exists(w_path):
            print(f"  Loading W from {w_path} ...")
            W = sp.load_npz(w_path)
            print(f"  W loaded  ({format_elapsed(time.time() - t_w)})"
                  f"  shape={W.shape}  nnz={W.nnz}")
        else:
            W = build_W_block(adata, batch_key='sample',
                              num_neighbours=args.num_neighbours,
                              nbr_weight_decay=args.nbr_weight_decay)
            print(f"  W built  ({format_elapsed(time.time() - t_w)})"
                  f"  shape={W.shape}  nnz={W.nnz}")
            print(f"  Saving W to {w_path} ...")
            sp.save_npz(w_path, W)
            print(f"  W saved.")

        # In-place data-only conversion uint16 → float32.
        # Only reallocates the .data array (47.7 GB → 95.4 GB); indices/indptr unchanged.
        # Float32 throughout: X(192 GB) + Wt(10 GB) + PROPACK(43 GB) ≈ 325 GB peak < 400 GB.
        # Float64 throughout would need ≈ 463 GB — does not fit.
        import ctypes
        rss_before = int(open('/proc/self/status').read().split('VmRSS:')[1].split()[0]) // 1024
        ctypes.CDLL('libc.so.6').malloc_trim(0); gc.collect()
        rss_after  = int(open('/proc/self/status').read().split('VmRSS:')[1].split()[0]) // 1024
        print(f"  RSS before/after malloc_trim: {rss_before} MB / {rss_after} MB")
        print(f"  Converting X dtype: uint16 → float32 (data-only in-place) ...")
        adata.X = adata.X.tocsr()
        adata.X.data = adata.X.data.astype(np.float32)
        gc.collect()
        print(f"  X dtype: {adata.X.dtype}  shape: {adata.X.shape}  nnz: {adata.X.nnz}")
        # adata.X is float32 (192 GB); run_banksy_pca preserves float32 throughout

        print(f"  Running linop PCA ...")
        t_pca = time.time()
        # Force double-precision PROPACK. See --fp64's help text: float32
        # cannot satisfy svds' machine-epsilon tolerance at this scale.
        # Casting .data alone leaves indices/indptr untouched, so this is one
        # reallocation of the values array, not a full sparse copy.
        if args.fp64:
            import scipy.sparse as _sp
            if _sp.issparse(adata.X) and adata.X.dtype != np.float64:
                print(f"  --fp64: casting X {{adata.X.dtype}} -> float64 "
                      f"(nnz={{adata.X.nnz:,}})")
                adata.X = adata.X.tocsr()
                adata.X.data = adata.X.data.astype(np.float64)
                print(f"    X dtype now {{adata.X.dtype}}")
        else:
            print(f"  --fp32: X stays {{adata.X.dtype}} "
                  f"-- PROPACK may not converge")

        embeddings, ev, evr = run_banksy_pca(
            adata, W,
            lambda_val=lambda_val,
            n_comps=args.n_comps,
            zscore=args.zscore,
            batch_key='sample',
            solver=args.solver,
        )
        del adata, W; gc.collect()
        print(f"  PCA done  ({format_elapsed(time.time() - t_pca)})"
              f"  shape={embeddings.shape}")
        print(f"  EVR first 10: {evr[:10]}")
        print(f"  Total variance explained: {evr.sum():.4f}")

        X_pca = embeddings   # zarr cell order is original order — no un-sorting needed

        obs_metadata = read_elem(z_stacked['obs'])
        var_metadata = read_elem(z_stacked['var'])

        print("\n  Writing PCA results to stacked.zarr ...")
        write_to_stacked(stacked_zarr_path, 'obsm/X_pca', X_pca)
        write_to_stacked(stacked_zarr_path, 'uns/pca',
                         {'variance': ev, 'variance_ratio': evr})

        del embeddings

    phase2_elapsed = time.time() - phase2_start
    print(f"[Phase 2 complete] {format_elapsed(phase2_elapsed)}")

    # ========================================================================
    # Bridge: PCA output -> AnnData for the GPU phases
    # ========================================================================
    # Phases 3-7 below come from the rapids post-PCA script, which expects an
    # AnnData rather than the loose arrays the PCA phase produces. Building it
    # here keeps those phases byte-identical to the standalone GPU script, so
    # the two cannot drift apart.
    h5ad_path = f"{save_dir}/stacked.h5ad"
    for col in obs_metadata.columns:
        if obs_metadata[col].dtype == object:
            obs_metadata[col] = pd.Categorical(obs_metadata[col])
    if 'sample' not in obs_metadata.columns:
        obs_metadata['sample'] = obs_metadata.index.str.rsplit('_', n=1).str[-1]
    adata_umap = ad.AnnData(obs=obs_metadata, var=var_metadata)
    adata_umap.obsm['X_pca'] = np.asarray(X_pca, dtype=np.float32)
    has_harmony = False
    has_umap    = False
    has_leiden  = False
    print(f"  handing {adata_umap.n_obs:,} x {adata_umap.obsm['X_pca'].shape[1]} PCA to the GPU phases")

    # ============================================================================
    # Phase 3: Harmony (GPU)
    # ============================================================================
    print("\n" + "=" * 60)
    print(f"[Phase 3] Harmony  (cols={harmony_cols}  theta={args.harmony_theta})")
    print("=" * 60)
    phase3_start = time.time()

    if has_harmony:
        print(f"  [RESUME] X_pca_harmony already present — skipping")
        X_pca_harmony = adata_umap.obsm['X_pca_harmony'].astype(np.float32)
    elif args.no_harmony:
        print("  --no_harmony: using raw PCA as X_pca_harmony")
        X_pca_harmony = np.asarray(adata_umap.obsm['X_pca'], dtype=np.float32)
        adata_umap.obsm['X_pca_harmony'] = X_pca_harmony
        write_h5ad_checkpoint(adata_umap, h5ad_path)
    else:
        X_pca_np = np.asarray(adata_umap.obsm['X_pca'], dtype=np.float32)
        adata_umap.obsm['X_pca'] = cp.asarray(X_pca_np)

        print(f"  Input: {X_pca_np.shape}  dtype={X_pca_np.dtype}")
        print(f"  Running rsc Harmony: cols={harmony_cols}  theta={args.harmony_theta}")
        rsc.pp.harmony_integrate(
            adata_umap,
            key=harmony_cols,
            basis='X_pca',
            adjusted_basis='X_pca_harmony',
            max_iter_harmony=20,
            random_state=42,
            theta=args.harmony_theta,
            verbose=True,
        )

        X_pca_harmony = _to_numpy(adata_umap.obsm['X_pca_harmony'])
        adata_umap.obsm['X_pca']         = X_pca_np         # back to numpy
        adata_umap.obsm['X_pca_harmony'] = X_pca_harmony
        cp.get_default_memory_pool().free_all_blocks()

        print(f"  Harmony output: {X_pca_harmony.shape}")
        print(f"  Saving checkpoint → stacked.h5ad ...")
        write_h5ad_checkpoint(adata_umap, h5ad_path)

    phase3_elapsed = time.time() - phase3_start
    print(f"[Phase 3 complete] {format_elapsed(phase3_elapsed)}")

    # ============================================================================
    # Phase 4: Neighbors (GPU)
    # ============================================================================
    print("\n" + "=" * 60)
    print(f"[Phase 4] Neighbors")
    print("=" * 60)
    phase4_start = time.time()

    # Check if neighbors already present (from h5ad resume)
    has_nbr_umap    = 'neighbors_umap_connectivities'    in adata_umap.obsp
    has_nbr_cluster = 'neighbors_cluster_connectivities' in adata_umap.obsp

    if has_umap and has_nbr_umap and has_nbr_cluster:
        print(f"  [RESUME] Neighbor matrices already present — skipping")
        # Ensure uns is populated correctly
        if 'neighbors_umap' not in adata_umap.uns:
            adata_umap.uns['neighbors_umap'] = {
                'connectivities_key': 'neighbors_umap_connectivities',
                'distances_key':      'neighbors_umap_distances',
                'params': {'n_neighbors': args.n_neighbors, 'method': 'umap',
                           'metric': args.metric, 'n_pcs': 20, 'use_rep': 'X_pca_harmony'},
            }
        if 'neighbors_cluster' not in adata_umap.uns:
            adata_umap.uns['neighbors_cluster'] = {
                'connectivities_key': 'neighbors_cluster_connectivities',
                'distances_key':      'neighbors_cluster_distances',
                'params': {'n_neighbors': args.cluster_n_neighbors, 'method': 'umap',
                           'metric': args.cluster_metric, 'n_pcs': args.cluster_n_pcs,
                           'use_rep': 'X_pca_harmony'},
            }
    else:
        adata_umap.obsm['X_pca_harmony'] = cp.asarray(
            np.asarray(X_pca_harmony, dtype=np.float32)
        )

        print(f"  UMAP graph:    n_neighbors={args.n_neighbors}, n_pcs=20, metric={args.metric}")
        rsc.pp.neighbors(
            adata_umap,
            use_rep='X_pca_harmony',
            n_neighbors=args.n_neighbors,
            n_pcs=20,
            metric=args.metric,
            random_state=42,
            key_added='neighbors_umap',
        )

        print(f"  Cluster graph: n_neighbors={args.cluster_n_neighbors}, "
              f"n_pcs={args.cluster_n_pcs}, metric={args.cluster_metric}")
        rsc.pp.neighbors(
            adata_umap,
            use_rep='X_pca_harmony',
            n_neighbors=args.cluster_n_neighbors,
            n_pcs=args.cluster_n_pcs,
            metric=args.cluster_metric,
            random_state=42,
            key_added='neighbors_cluster',
        )

    phase4_elapsed = time.time() - phase4_start
    print(f"[Phase 4 complete] {format_elapsed(phase4_elapsed)}")

    # ============================================================================
    # Phase 5: UMAP (GPU)
    # ============================================================================
    print("\n" + "=" * 60)
    print(f"[Phase 5] UMAP  (min_dist={args.min_dist})")
    print("=" * 60)
    phase5_start = time.time()

    if has_umap:
        print(f"  [RESUME] X_umap already present — skipping")
    else:
        rsc.tl.umap(
            adata_umap,
            neighbors_key='neighbors_umap',
            min_dist=args.min_dist,
            spread=args.spread,
            random_state=42,
        )
        print(f"  X_umap: {adata_umap.obsm['X_umap'].shape}")

    phase5_elapsed = time.time() - phase5_start
    print(f"[Phase 5 complete] {format_elapsed(phase5_elapsed)}")

    # ============================================================================
    # Phase 6: Leiden (GPU)
    # ============================================================================
    print("\n" + "=" * 60)
    print(f"[Phase 6] Leiden  (resolution={args.leiden_resolution})")
    print("=" * 60)
    phase6_start = time.time()

    leiden_graph = f'neighbors_{args.leiden_graph}'
    print(f"  Using graph: {leiden_graph}")

    if has_leiden:
        print(f"  [RESUME] leiden already present — skipping")
        n_clusters = adata_umap.obs['leiden'].nunique()
        print(f"  {n_clusters} clusters")
    else:
        rsc.tl.leiden(
            adata_umap,
            neighbors_key=leiden_graph,
            n_iterations=100,
            resolution=args.leiden_resolution,
        )
        n_clusters = adata_umap.obs['leiden'].nunique()
        print(f"  {n_clusters} clusters")
        print(adata_umap.obs['leiden'].value_counts())

    # Convert all GPU arrays to CPU, then save final h5ad
    print(f"\n  Converting GPU → CPU ...")
    rsc.get.anndata_to_CPU(adata_umap)
    cp.get_default_memory_pool().free_all_blocks()

    if not (has_umap and has_leiden):
        print(f"  Saving final h5ad → stacked.h5ad ...")
        write_h5ad_checkpoint(adata_umap, h5ad_path)

    phase6_elapsed = time.time() - phase6_start
    print(f"[Phase 6 complete] {format_elapsed(phase6_elapsed)}")

    # ============================================================================
    # Phase 7: Plots
    # ============================================================================
    print("\n" + "=" * 60)
    print(f"[Phase 7] Plots")
    print("=" * 60)
    phase7_start = time.time()

    plt_dir = f"{save_dir}/plot"
    os.makedirs(plt_dir, exist_ok=True)

    # PCA variance plot
    if 'pca' in adata_umap.uns:
        evr    = np.asarray(adata_umap.uns['pca']['variance_ratio'])
        cumevr = np.cumsum(evr)
        n_pcs  = len(evr)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].bar(range(1, n_pcs + 1), evr * 100, color='steelblue', edgecolor='none')
        axes[0].set_xlabel('PC')
        axes[0].set_ylabel('Explained variance (%)')
        axes[0].set_title('Per-PC explained variance')
        axes[1].plot(range(1, n_pcs + 1), cumevr * 100, marker='.', color='steelblue')
        axes[1].axhline(90, color='red', linestyle='--', linewidth=0.8, label='90%')
        axes[1].axhline(95, color='orange', linestyle='--', linewidth=0.8, label='95%')
        axes[1].set_xlabel('Number of PCs')
        axes[1].set_ylabel('Cumulative explained variance (%)')
        axes[1].set_title('Cumulative explained variance')
        axes[1].legend()
        plt.tight_layout()
        plt.savefig(f"{plt_dir}/pca_variance_explained.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved pca_variance_explained.png")

    if 'sample' in adata_umap.obs.columns:
        adata_umap.obs['sample'] = adata_umap.obs['sample'].astype('category')
    if 'leiden' in adata_umap.obs.columns:
        adata_umap.obs['leiden'] = adata_umap.obs['leiden'].astype('category')

    fig, ax = plt.subplots(figsize=(8, 6))
    sc.pl.umap(adata_umap, ax=ax, show=False, color='sample', size=0.2)
    plt.tight_layout()
    plt.savefig(f"{plt_dir}/umap_sample.png", dpi=300, bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 6))
    sc.pl.umap(adata_umap, ax=ax, show=False, color='leiden', size=0.2)
    plt.tight_layout()
    plt.savefig(f"{plt_dir}/umap_leiden.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved umap_sample.png + umap_leiden.png → {plt_dir}/")

    phase7_elapsed = time.time() - phase7_start
    print(f"[Phase 7 complete] {format_elapsed(phase7_elapsed)}")

    # ============================================================================
    # Summary
    # ============================================================================
    total_elapsed = time.time() - script_start
    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETE: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print(f"\nTiming Summary:")
    print(f"  Phase 1 (Load X_pca):       {format_elapsed(phase1_elapsed)}")
    print(f"  Phase 2 (Harmony GPU):      {format_elapsed(phase3_elapsed)}")
    print(f"  Phase 3 (Neighbors GPU):    {format_elapsed(phase4_elapsed)}")
    print(f"  Phase 4 (UMAP GPU):         {format_elapsed(phase5_elapsed)}")
    print(f"  Phase 5 (Leiden + save):    {format_elapsed(phase6_elapsed)}")
    print(f"  Phase 6 (Plots):            {format_elapsed(phase7_elapsed)}")
    print(f"  {'─'*35}")
    print(f"  Total:                      {format_elapsed(total_elapsed)}")
    print("=" * 60)
    print(f"\nOutput: {h5ad_path}")
    print(f"  obsm: {list(adata_umap.obsm.keys())}")
    print(f"  obsp: {list(adata_umap.obsp.keys())}")
    print(f"  obs columns: {list(adata_umap.obs.columns)}")
    print(f"\nPlots: {plt_dir}/")

    timing_df = pd.DataFrame({
        'stage': ['load_pca', 'harmony_gpu', 'neighbors_gpu', 'umap_gpu',
                  'leiden_save', 'plotting', 'total'],
        'time_seconds': [phase1_elapsed, phase3_elapsed, phase4_elapsed,
                         phase5_elapsed, phase6_elapsed, phase7_elapsed, total_elapsed]
    })
    timing_df.to_csv(f"{save_dir}/pipeline_timing_rapids.csv", index=False)
    print(f"Timing saved to: {save_dir}/pipeline_timing_rapids.csv")
