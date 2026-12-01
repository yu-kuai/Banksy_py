
"""
sc_dask_pipeline_post_pca_linop_zarr_h5ad_v2_rapids.py

GPU-accelerated post-PCA pipeline (rapids_singlecell).
Reads X_pca from stacked.zarr (read-only — written by linop v2 CPU script).
All results accumulate in adata and are checkpointed to stacked.h5ad.
No writes to stacked.zarr.

Phases:
  1  Load X_pca + metadata from stacked.zarr (read-only)
  2  Harmony (rsc, GPU)   → checkpoint: stacked.h5ad
  3  Neighbors (rsc, GPU)
  4  UMAP (rsc, GPU)
  5  Leiden (rsc, GPU)    → final save: stacked.h5ad  (obsm + obsp + obs, no X)
  6  Plots
"""

import argparse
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
import zarr
import cupy as cp
import rapids_singlecell as rsc
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator
import scanpy as sc

from anndata._io.specs import read_elem

pd.options.mode.string_storage = "python"
pd.options.future.infer_string = False

rmm.reinitialize(
    managed_memory=False,
    pool_allocator=False,
    devices=0,
)
cp.cuda.set_allocator(rmm_cupy_allocator)
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)


def format_elapsed(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m:02d}m {s:02d}s"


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
                        help='Directory containing stacked.zarr with obsm/X_pca already written')
    parser.add_argument('--save_dir', required=False, default=None,
                        help='Where to write stacked.h5ad and plots. Defaults to --output_dir.')
    parser.add_argument('--harmony_cols', required=False, default='sample')
    parser.add_argument('--no_harmony', action='store_true')
    parser.add_argument('--harmony_theta', type=float, default=2.0)
    parser.add_argument('--n_neighbors', type=int, default=30)
    parser.add_argument('--metric', type=str, default='cosine')
    parser.add_argument('--min_dist', type=float, default=0.3)
    parser.add_argument('--spread', type=float, default=1.0)
    parser.add_argument('--cluster_n_neighbors', type=int, default=20)
    parser.add_argument('--cluster_metric', type=str, default='euclidean')
    parser.add_argument('--cluster_n_pcs', type=int, default=10)
    parser.add_argument('--leiden_resolution', type=float, default=0.6)
    parser.add_argument('--leiden_graph', default='umap',
                        choices=['umap', 'cluster'],
                        help="which neighbour graph Leiden clusters on. DEFAULT CHANGED 2026-09-17 from 'cluster' to 'umap'. 'umap' is the k=30 / 20-PC / cosine graph that also positions the UMAP, so clusters look coherent in the embedding and in the density grid. 'cluster' is the k=20 / 10-PC / euclidean graph, which every run before that date used -- pass it explicitly to reproduce an older result. Each run's params_post_pca*.json records the value used.")
    parser.add_argument('--leiden_use_umap_graph', action='store_true',
                        help='deprecated no-op; umap is now the default. Kept '
                             'so older callers do not break.')
    parser.add_argument('--resume', action='store_true',
                        help='Load stacked.h5ad and skip phases already present.')
    args = parser.parse_args()

    output_dir        = args.output_dir
    save_dir          = args.save_dir if args.save_dir is not None else output_dir
    stacked_zarr_path = f"{output_dir}/stacked.zarr"
    h5ad_path         = f"{save_dir}/stacked.h5ad"
    harmony_cols      = [c.strip() for c in args.harmony_cols.split(',')]

    os.makedirs(save_dir, exist_ok=True)

    params = {
        "script": "sc_dask_pipeline_post_pca_linop_zarr_h5ad_v2_rapids.py",
        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "args": {**vars(args), "save_dir_resolved": save_dir,
                 "harmony_cols_resolved": harmony_cols},
    }
    with open(f"{save_dir}/params_post_pca_rapids.json", 'w') as _f:
        json.dump(params, _f, indent=2)
    print(f"Saved params_post_pca_rapids.json")

    script_start = time.time()

    # ============================================================================
    # Phase 1: Load X_pca + metadata from stacked.zarr (read-only)
    # ============================================================================
    print("\n" + "=" * 60)
    print("[Phase 1] Loading X_pca + metadata from stacked.zarr")
    print("=" * 60)
    phase1_start = time.time()

    # Check if we can resume from h5ad
    h5ad_exists  = os.path.exists(h5ad_path)
    has_harmony  = False
    has_umap     = False
    has_leiden   = False

    if args.resume and h5ad_exists:
        print(f"  [RESUME] Loading stacked.h5ad ...")
        adata_umap = ad.read_h5ad(h5ad_path)
        has_harmony = 'X_pca_harmony' in adata_umap.obsm
        has_umap    = 'X_umap'        in adata_umap.obsm
        has_leiden  = 'leiden'        in adata_umap.obs.columns
        print(f"  Loaded: {adata_umap.shape}")
        print(f"  obsm: {list(adata_umap.obsm.keys())}")
        print(f"  obsp: {list(adata_umap.obsp.keys())}")
        print(f"  has_harmony={has_harmony}  has_umap={has_umap}  has_leiden={has_leiden}")
    else:
        z_load = zarr.open_group(stacked_zarr_path, mode='r', zarr_format=2)

        if 'obsm' not in z_load or 'X_pca' not in z_load['obsm']:
            raise RuntimeError(
                f"stacked.zarr/obsm/X_pca not found.\n"
                f"Run sc_dask_pipeline_post_pca_linop_zarr_h5ad_v2.py first."
            )

        obs_metadata = read_elem(z_load['obs'])
        var_metadata = read_elem(z_load['var'])
        X_pca        = np.asarray(read_elem(z_load['obsm/X_pca']), dtype=np.float32)

        for col in obs_metadata.columns:
            if obs_metadata[col].dtype == object:
                obs_metadata[col] = pd.Categorical(obs_metadata[col])

        print(f"  obs: {obs_metadata.shape}  var: {var_metadata.shape}")
        print(f"  X_pca: {X_pca.shape}  dtype: {X_pca.dtype}")

        if 'sample' not in obs_metadata.columns:
            obs_metadata['sample'] = obs_metadata.index.str.rsplit('_', n=1).str[-1]
            print(f"  Derived 'sample' from obs_names")

        adata_umap = ad.AnnData(obs=obs_metadata, var=var_metadata)
        adata_umap.obsm['X_pca'] = X_pca

        # Copy PCA variance info if available
        if 'uns' in z_load and 'pca' in z_load['uns']:
            pca_uns = read_elem(z_load['uns/pca'])
            adata_umap.uns['pca'] = {
                'variance':       np.asarray(pca_uns['variance']),
                'variance_ratio': np.asarray(pca_uns['variance_ratio']),
            }

    phase1_elapsed = time.time() - phase1_start
    print(f"[Phase 1 complete] {format_elapsed(phase1_elapsed)}")

    # ============================================================================
    # Phase 2: Harmony (GPU)
    # ============================================================================
    print("\n" + "=" * 60)
    print(f"[Phase 2] Harmony  (cols={harmony_cols}  theta={args.harmony_theta})")
    print("=" * 60)
    phase2_start = time.time()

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

    phase2_elapsed = time.time() - phase2_start
    print(f"[Phase 2 complete] {format_elapsed(phase2_elapsed)}")

    # ============================================================================
    # Phase 3: Neighbors (GPU)
    # ============================================================================
    print("\n" + "=" * 60)
    print(f"[Phase 3] Neighbors")
    print("=" * 60)
    phase3_start = time.time()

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

    phase3_elapsed = time.time() - phase3_start
    print(f"[Phase 3 complete] {format_elapsed(phase3_elapsed)}")

    # ============================================================================
    # Phase 4: UMAP (GPU)
    # ============================================================================
    print("\n" + "=" * 60)
    print(f"[Phase 4] UMAP  (min_dist={args.min_dist})")
    print("=" * 60)
    phase4_start = time.time()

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

    phase4_elapsed = time.time() - phase4_start
    print(f"[Phase 4 complete] {format_elapsed(phase4_elapsed)}")

    # ============================================================================
    # Phase 5: Leiden (GPU)
    # ============================================================================
    print("\n" + "=" * 60)
    print(f"[Phase 5] Leiden  (resolution={args.leiden_resolution})")
    print("=" * 60)
    phase5_start = time.time()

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

    phase5_elapsed = time.time() - phase5_start
    print(f"[Phase 5 complete] {format_elapsed(phase5_elapsed)}")

    # ============================================================================
    # Phase 6: Plots
    # ============================================================================
    print("\n" + "=" * 60)
    print(f"[Phase 6] Plots")
    print("=" * 60)
    phase6_start = time.time()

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

    phase6_elapsed = time.time() - phase6_start
    print(f"[Phase 6 complete] {format_elapsed(phase6_elapsed)}")

    # ============================================================================
    # Summary
    # ============================================================================
    total_elapsed = time.time() - script_start
    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETE: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print(f"\nTiming Summary:")
    print(f"  Phase 1 (Load X_pca):       {format_elapsed(phase1_elapsed)}")
    print(f"  Phase 2 (Harmony GPU):      {format_elapsed(phase2_elapsed)}")
    print(f"  Phase 3 (Neighbors GPU):    {format_elapsed(phase3_elapsed)}")
    print(f"  Phase 4 (UMAP GPU):         {format_elapsed(phase4_elapsed)}")
    print(f"  Phase 5 (Leiden + save):    {format_elapsed(phase5_elapsed)}")
    print(f"  Phase 6 (Plots):            {format_elapsed(phase6_elapsed)}")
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
        'time_seconds': [phase1_elapsed, phase2_elapsed, phase3_elapsed,
                         phase4_elapsed, phase5_elapsed, phase6_elapsed, total_elapsed]
    })
    timing_df.to_csv(f"{save_dir}/pipeline_timing_rapids.csv", index=False)
    print(f"Timing saved to: {save_dir}/pipeline_timing_rapids.csv")
