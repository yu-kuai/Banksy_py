"""
stage3_cluster.py  —  unified BANKSY PCA → Leiden pipeline

Replaces stage3_cluster_cpu.py, stage3_cluster_gpu.py, and
stage3_cluster_cpu_subset.py.  Select the backend with --device cpu|gpu.
Subset cells (after full-cohort W build) with --subset_indices.

Phases
------
  0  (--subset_indices only) write output_dir/stacked.zarr with subset cells
  1  load stacked.zarr  (X only when needed; obs/var/spatial always)
  2  build W + run_banksy_pca → stacked.zarr/obsm/X_pca
  3  Harmony  (harmonypy on CPU; rsc on GPU)
  4  Neighbors  (scanpy on CPU; rsc on GPU)
       --leiden_graph umap  → only the UMAP graph is built (default)
       --leiden_graph cluster → both graphs built, Leiden uses cluster graph
  5  UMAP
  6  Leiden → stacked.zarr/obs/leiden
  7  Plots (PNG + SVG)

Fixes vs the three scripts this replaces
-----------------------------------------
  * input_zarr passed to run_banksy_pca for gram_gpu solvers (was missing
    → crash)
  * rmm pool_allocator re-enabled after PCA on GPU path (PCA resets it to False
    via banksy_pca_asym; Harmony/UMAP OOM without the pool)
  * --resume propagated correctly to all phases (Phases 3-6 were hardcoded
    False in stage3_cluster_gpu.py)
  * X never loaded for gram_gpu (it streams via input_zarr)
  * X stays float32 for GPU solvers; fp64 only on CPU where PROPACK needs it
  * neighbors_cluster graph skipped when --leiden_graph umap (was always built)
  * W saved only with explicit --save_w (build is now ~30-60s; default skip)
  * _build_W_from_sorted_fast is the default (fast=True in build_W_block)
  * subset runs preserve the FULL-TISSUE neighbourhood. W is built on the
    full object and stays at full shape; run_banksy_pca(subset_idx=...)
    slices its ROWS only, so H0 = W[keep] @ X_full and cells filtered out
    upstream still contribute their real expression to their neighbours'
    neighbour block. X is streamed from src_zarr (full), not dst_zarr.
    Two earlier versions of this path were wrong: building W on the subset
    alone (the neighbour block then described only other subset cells), and
    cutting W to subset x subset (which deletes filtered-out cells from
    every neighbourhood and breaks W's row normalisation -- sum_j W_ij < 1
    at the boundary of the kept set, 0 for a kept cell whose neighbours
    were all removed). See notes/subset_neighborhood_preservation_spec.md.

Usage
-----
  python stage3_cluster.py \\
      --device gpu \\
      --output_dir /path/to/merged_normalised \\
      --solver gram_gpu \\
      --lambda_val 0.2

  python stage3_cluster.py \\
      --device cpu \\
      --output_dir /path/to/merged_normalised \\
      --solver linop_cpu \\
      --lambda_val 0.2 --fp32

  python stage3_cluster.py \\
      --device cpu \\
      --output_dir /path/to/subset_run \\
      --input_dir  /path/to/merged_normalised \\
      --subset_indices /path/to/epi_indices.npy \\
      --solver linop_cpu --lambda_val 0.2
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['svg.fonttype'] = 'none'
import anndata as ad
import scanpy as sc
import zarr
from anndata._io.specs import read_elem, write_elem

pd.options.mode.string_storage = "python"
pd.options.future.infer_string = False

_SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.abspath(_SCRIPTS_DIR))

from banksy_pca_multi import get_sorted_idx, build_W_block
from banksy_pca_asym import run_banksy_pca

_GPU_SOLVERS = {'linop_gpu', 'dask_gpu', 'gram_gpu'}
_ZARR_STREAM_SOLVERS = {'gram_gpu', 'gram_cpu', 'dask_cpu'}


def _fmt(s):
    s = int(s)
    h, r = divmod(s, 3600); m, s = divmod(r, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m:02d}m {s:02d}s"


def _write_zarr(zarr_path, key, value):
    z = zarr.open_group(zarr_path, mode='a', zarr_format=2)
    # anndata >= 0.13 rejects '/' in keys ("Forward slashes are not allowed");
    # older anndata created the parent groups implicitly. Resolve the parent
    # group here so 'obsm/X_pca' etc. work on both.
    parent, _, leaf = key.rpartition('/')
    if parent:
        z = z.require_group(parent)
    write_elem(z, leaf, value)
    print(f"  → stacked.zarr/{key}")


def _fix_obs_dtypes(df):
    for col in df.columns:
        if hasattr(df[col], 'array') and isinstance(
                df[col].array, pd.arrays.ArrowStringArray):
            df[col] = df[col].astype(str)
    if hasattr(df.index, 'dtype') and str(df.index.dtype) in ('string',
                                                                'large_string'):
        df.index = df.index.astype(str)
    return df


def _rss_mb():
    try:
        return int(open('/proc/self/status').read()
                   .split('VmRSS:')[1].split()[0]) // 1024
    except Exception:
        return -1


# ── GPU helpers (imported lazily so CPU path works without RAPIDS) ────────────

def _gpu_imports():
    import cupy as cp
    import rapids_singlecell as rsc
    import rmm
    from rmm.allocators.cupy import rmm_cupy_allocator
    return cp, rsc, rmm, rmm_cupy_allocator


def _seed_kw(fn, seed=42):
    """Seed kwarg the installed rapids_singlecell function accepts.

    rsc <= 0.15 takes ``random_state``; newer releases moved several functions
    to ``rng`` (legacy ``random_state`` may or may not still be accepted).
    """
    import inspect
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {'random_state': seed}
    if 'random_state' in params:
        return {'random_state': seed}
    if 'rng' in params:
        return {'rng': seed}
    return {'random_state': seed}


def _harmony_gpu_kwargs(rsc, args, harmony_cols):
    """Build rsc.pp.harmony_integrate kwargs for old (<=0.15, Harmony1 only,
    float64 default) and new (>=0.18, flavor=harmony2|harmony1, float32
    default) rapids_singlecell. With all --harmony_* flags at 'auto'/None on
    an old rsc, the call is identical to the pre-Harmony2 version of this
    script. Returns (kwargs, resolved-info dict)."""
    import inspect
    fn = rsc.pp.harmony_integrate
    params = inspect.signature(fn).parameters
    has_flavor = 'flavor' in params
    flavor = args.harmony_flavor
    if flavor == 'auto':
        flavor = 'harmony2' if has_flavor else 'harmony1'
    if flavor == 'harmony2' and not has_flavor:
        sys.exit(f"ERROR: --harmony_flavor harmony2 needs rapids_singlecell "
                 f">= 0.18 (Harmony2); installed {rsc.__version__} only has "
                 f"Harmony1. Use --harmony_flavor harmony1 or a newer image.")
    kw = dict(key=harmony_cols, basis='X_pca', adjusted_basis='X_pca_harmony',
              max_iter_harmony=20, theta=args.harmony_theta, verbose=True)
    if has_flavor:
        kw['flavor'] = flavor
    if args.harmony_dtype != 'auto':
        kw['dtype'] = {'float32': np.float32, 'float64': np.float64}[args.harmony_dtype]
    if args.harmony_n_clusters is not None:
        kw['n_clusters'] = args.harmony_n_clusters
    kw.update(_seed_kw(fn, 42))
    dflt = params['dtype'].default if 'dtype' in params else None
    info = {'rsc_version': getattr(rsc, '__version__', 'unknown'),
            'flavor': flavor,
            'dtype': args.harmony_dtype if args.harmony_dtype != 'auto'
                     else f"library default ({getattr(dflt, '__name__', dflt)})",
            'n_clusters': args.harmony_n_clusters or 'library default (min(100, N/30))',
            'seed_kw': [k for k in ('random_state', 'rng') if k in kw][0]}
    return kw, info


def _to_numpy(a):
    try:
        import cupy as cp
        return cp.asnumpy(a) if isinstance(a, cp.ndarray) else np.asarray(a)
    except ImportError:
        return np.asarray(a)


def _adata_to_cpu(adata):
    try:
        import cupy as cp
        for k in list(adata.obsm.keys()):
            if isinstance(adata.obsm[k], cp.ndarray):
                adata.obsm[k] = cp.asnumpy(adata.obsm[k])
        for k in list(adata.obsp.keys()):
            m = adata.obsp[k]
            if hasattr(m, 'get'):
                adata.obsp[k] = m.get()
    except ImportError:
        pass


def _umap_palette(k):
    """k distinct hex colours: scanpy's default palettes, then an HSV wheel."""
    from scanpy.plotting import palettes
    for pal in (palettes.default_20, palettes.default_28, palettes.default_102):
        if k <= len(pal):
            return list(pal[:k])
    from matplotlib.colors import hsv_to_rgb, to_hex
    rng = np.random.default_rng(0)
    h = (np.arange(k) * 0.618033988749895) % 1.0
    sv = rng.uniform([0.55, 0.65], [0.95, 0.95], size=(k, 2))
    return [to_hex(hsv_to_rgb((h[i], sv[i, 0], sv[i, 1]))) for i in range(k)]


def _umap_raster_plot(xy, labels, col, out_png, mode, label_centroids=False,
                      res=2000):
    """Fast categorical UMAP image for tens of millions of cells.

    mode='datashader': datashader aggregation; 'raster': numpy only. Each
    pixel takes the colour of the first cell after a random shuffle (seed 0),
    so no category is systematically drawn on top. Legend when <= 60
    categories; category labels at medians if label_centroids.
    """
    from matplotlib.lines import Line2D
    t = time.time()
    xy = np.asarray(xy, dtype=np.float32)[:, :2]
    cat = pd.Categorical(np.asarray(labels).astype(str))
    try:
        cat = cat.reorder_categories(sorted(cat.categories, key=int))
    except ValueError:
        cat = cat.reorder_categories(sorted(cat.categories))
    cats = list(cat.categories)
    codes = cat.codes.astype(np.int32)
    pal = _umap_palette(len(cats))
    lut = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in pal],
                   np.uint8)

    lo, hi = xy.min(0), xy.max(0)
    pad = (hi - lo) * 0.02
    lo, hi = lo - pad, hi + pad
    W = res
    H = max(200, int(round(W * (hi[1] - lo[1]) / (hi[0] - lo[0]))))
    perm = np.random.default_rng(0).permutation(len(codes))

    if mode == 'datashader':
        import datashader as ds
        df = pd.DataFrame({'x': xy[perm, 0], 'y': xy[perm, 1],
                           'c': codes[perm].astype(np.float32)})
        cvs = ds.Canvas(plot_width=W, plot_height=H,
                        x_range=(float(lo[0]), float(hi[0])),
                        y_range=(float(lo[1]), float(hi[1])))
        first = cvs.points(df, 'x', 'y', agg=ds.first('c')).to_numpy()
        img_code = np.where(np.isnan(first), -1, first).astype(np.int32)
        del df
    else:
        px = ((xy[perm, 0] - lo[0]) / (hi[0] - lo[0]) * W).astype(np.int64)
        py = ((xy[perm, 1] - lo[1]) / (hi[1] - lo[1]) * H).astype(np.int64)
        np.clip(px, 0, W - 1, out=px); np.clip(py, 0, H - 1, out=py)
        pix = py * W + px
        del px, py
        _, first_idx = np.unique(pix, return_index=True)  # first cell per pixel
        img_code = np.full(H * W, -1, np.int32)
        img_code[pix[first_idx]] = codes[perm[first_idx]]
        img_code = img_code.reshape(H, W)
        del pix, first_idx

    rgba = np.zeros((H, W, 4), np.uint8)
    ok = img_code >= 0
    rgba[ok, :3] = lut[img_code[ok]]
    rgba[ok, 3] = 255

    many = len(cats) > 60
    fig, ax = plt.subplots(figsize=(10 if many else 12, 9))
    ax.imshow(rgba, extent=(lo[0], hi[0], lo[1], hi[1]), origin='lower',
              interpolation='none')
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    ax.set_xlabel('UMAP1'); ax.set_ylabel('UMAP2')
    if label_centroids:
        med = pd.DataFrame({'x': xy[:, 0], 'y': xy[:, 1], 'c': codes}) \
            .groupby('c')[['x', 'y']].median()
        for c, r in med.iterrows():
            ax.text(r.x, r.y, cats[c], fontsize=9, fontweight='bold',
                    ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none',
                              alpha=0.7))
    if not many:
        n = np.bincount(codes, minlength=len(cats))
        handles = [Line2D([], [], marker='o', ls='', ms=6, mfc=pal[i], mec='none',
                          label=f"{c}  ({n[i]/1e6:.2f}M)" if n[i] >= 1e5
                          else f"{c}  ({n[i]/1e3:.1f}k)")
                   for i, c in enumerate(cats)]
        ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.0),
                  ncol=1 if len(cats) <= 30 else 2, frameon=False, fontsize=8,
                  handletextpad=0.2, labelspacing=0.25)
    ax.set_title(f"UMAP: {col} (n={len(cats)}), {len(codes)/1e6:.1f}M cells, "
                 f"random draw order ({mode})" + ("; legend omitted" if many else ""),
                 loc='left', fontsize=11)
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {os.path.basename(out_png)} ({mode}, {time.time()-t:.0f}s)",
          flush=True)


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', required=True, choices=['cpu', 'gpu'])
    p.add_argument('-o', '--output_dir', required=True,
                   help='Destination for all outputs and stacked.zarr writes.')
    p.add_argument('--input_dir', default=None,
                   help='Source stacked.zarr when different from --output_dir '
                        '(e.g. subset runs). Defaults to --output_dir.')
    p.add_argument('--save_dir', default=None,
                   help='Where to write plots / params. Defaults to '
                        '--output_dir.')
    # W
    p.add_argument('--num_neighbours', type=int, default=15)
    p.add_argument('--nbr_weight_decay', default='scaled_gaussian')
    p.add_argument('--save_w', action='store_true',
                   help='Save W_block.npz to --output_dir after building '
                        '(opt-in; build is ~30-60 s so default is skip).')
    # PCA
    p.add_argument('--solver', default=None,
                   choices=['linop_gpu', 'dask_gpu', 'gram_gpu',
                            'gram_gpu',
                            'linop_cpu', 'dask_cpu', 'gram_cpu'],
                   help='Default: gram_gpu for --device gpu, '
                        'linop_cpu for --device cpu.')
    p.add_argument('--lambda_val', type=float, default=None,
                   help='Override lambda. Default: read sample_lambda_vals.csv')
    p.add_argument('--n_comps', type=int, default=50)
    p.add_argument('--max_tile_nnz', type=int, default=800_000_000,
                   help='Auto-tile any sample whose nnz exceeds this in gram_gpu '
                        'solvers. Default 800M (~6.4 GB float32+int32).')
    p.add_argument('--n_tiles', type=int, default=None,
                   help='Explicit tile count per sample (overrides --max_tile_nnz). '
                        'None = automatic.')
    p.add_argument('--use_agf', action='store_true', default=False,
                   help='Enable M=1 Azimuthal Gabor Filter (3g features).')
    p.add_argument('--num_neighbours_agf', type=int, default=None,
                   help='Spatial k-NN for AGF W1 (default: 2 * num_neighbours).')
    p.add_argument('--no_center_agf', action='store_true', default=False,
                   help='Disable per-cell centering of AGF weights (default: centered).')
    p.add_argument('--zscore', default='per_batch',
                   choices=['global', 'per_batch'])
    p.add_argument('--fp64', action='store_true', default=True,
                   help='Cast X to float64 before PCA (default ON for CPU '
                        'PROPACK convergence). Ignored for GPU solvers '
                        '(always float32).')
    p.add_argument('--fp32', dest='fp64', action='store_false',
                   help='Keep X float32. Needed for 100M+ cell CPU runs.')
    # Subset (cpu_subset feature)
    p.add_argument('--subset_indices', default=None,
                   help='.npy file with row indices to keep. W is built on '
                        'ALL cells first, then subset applied.')
    p.add_argument('--n_hvg_self', type=int, default=None,
                   help='HVGs for self half only (asymmetric BANKSY). '
                        'None = use all genes.')
    p.add_argument('--hvg_flavor', default='seurat_v3',
                   choices=['seurat_v3', 'seurat', 'cell_ranger'])
    p.add_argument('--hvg_counts_layer', default='counts',
                   help='Zarr layer with raw counts for seurat_v3 HVG.')
    p.add_argument('--hvg_subsample', type=int, default=None,
                   help='Rank HVGs on a random subsample of this many cells '
                        '(gene list only; cell order is irrelevant).')
    # Harmony
    p.add_argument('--harmony_cols', default='sample')
    p.add_argument('--no_harmony', action='store_true')
    p.add_argument('--harmony_theta', type=float, default=2.0)
    p.add_argument('--harmony_flavor', default='auto',
                   choices=['auto', 'harmony2', 'harmony1'],
                   help="GPU only. 'auto': harmony2 if the installed "
                        "rapids_singlecell has it (>=0.18), else harmony1 "
                        "(old rsc, call unchanged).")
    p.add_argument('--harmony_dtype', default='auto',
                   choices=['auto', 'float32', 'float64'],
                   help="GPU only. 'auto' = library default (float64 in rsc "
                        "<=0.15, float32 in >=0.18).")
    p.add_argument('--harmony_n_clusters', type=int, default=None,
                   help='GPU only. Default: library default min(100, N/30).')
    # Neighbors / UMAP / Leiden
    p.add_argument('--n_neighbors', type=int, default=30)
    p.add_argument('--metric', default='cosine')
    p.add_argument('--knn_algorithm', default='brute',
                   help="GPU only: rsc.pp.neighbors algorithm (brute = exact, "
                        "rsc default; e.g. cagra / ivfpq / ivfflat / nn_descent "
                        "are approximate and much faster at ~1e8 cells). "
                        "Checked against the installed rsc.")
    p.add_argument('--rmm_managed', action='store_true',
                   help='GPU only: RMM pool on CUDA managed (unified) memory after '
                        'PCA, so allocations larger than free VRAM spill to host RAM '
                        '(needed for the UMAP connectivity graph at ~8e7 cells).')
    p.add_argument('--min_dist', type=float, default=0.3)
    p.add_argument('--spread', type=float, default=1.0)
    p.add_argument('--cluster_n_neighbors', type=int, default=20)
    p.add_argument('--cluster_metric', default='euclidean')
    p.add_argument('--cluster_n_pcs', type=int, default=10)
    p.add_argument('--leiden_resolution', type=float, default=0.6)
    p.add_argument('--leiden_graph', default='umap',
                   choices=['umap', 'cluster'],
                   help="Graph Leiden clusters on. 'umap' (default): reuse "
                        "the UMAP k-NN graph — no second neighbors build. "
                        "'cluster': separate k=cluster_n_neighbors graph.")
    p.add_argument('--umap_plot', default='auto',
                   choices=['auto', 'datashader', 'raster', 'scanpy'],
                   help="Phase 7 UMAP plots. 'auto' (default): datashader if "
                        "installed, else 'raster' (numpy rasteriser, same idea, "
                        "no extra dependency). 'scanpy': sc.pl.umap scatter "
                        "(slow: ~11 min on 80M cells).")
    # Resume / output
    p.add_argument('--resume', action='store_true',
                   help='Skip phases whose outputs already exist in zarr.')
    p.add_argument('--save_h5ad', action='store_true',
                   help='Also write save_dir/stacked.h5ad (OFF by default).')
    p.add_argument('--h5ad_name', default='stacked.h5ad')
    args = p.parse_args()

    # Resolve paths & defaults
    input_dir  = args.input_dir  if args.input_dir  else args.output_dir
    output_dir = args.output_dir
    save_dir   = args.save_dir   if args.save_dir   else args.output_dir
    src_zarr   = f"{input_dir}/stacked.zarr"
    dst_zarr   = f"{output_dir}/stacked.zarr"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(save_dir,   exist_ok=True)

    if args.solver is None:
        args.solver = ('gram_gpu' if args.device == 'gpu'
                       else 'linop_cpu')

    if args.device == 'gpu' and args.solver not in _GPU_SOLVERS:
        print(f"WARNING: --device gpu but solver={args.solver} is a CPU solver "
              f"— GPU Harmony/UMAP will still run after PCA.", flush=True)

    use_zarr_stream = args.solver in _ZARR_STREAM_SOLVERS
    harmony_cols    = [c.strip() for c in args.harmony_cols.split(',')]
    is_subset_run   = args.subset_indices is not None
    if is_subset_run:
        if os.path.abspath(src_zarr) == os.path.abspath(dst_zarr):
            raise ValueError(
                "--subset_indices requires --input_dir != --output_dir "
                "(dst_zarr stores the subset while src_zarr keeps the full "
                "cohort, which is what the neighbour block is built from)")
        subset_idx = np.load(args.subset_indices)
        if subset_idx.dtype == bool:
            subset_idx = np.flatnonzero(subset_idx)
        subset_idx = np.asarray(subset_idx, dtype=np.int64).ravel()
        if len(subset_idx) == 0:
            raise ValueError("--subset_indices is empty")
        if len(subset_idx) > 1 and np.any(subset_idx[1:] <= subset_idx[:-1]):
            raise ValueError(
                "--subset_indices must be strictly increasing (sorted, unique)")
    else:
        subset_idx = None

    # Read lambda
    if args.lambda_val is not None:
        lambda_val = args.lambda_val
    else:
        lam_csv = pd.read_csv(f"{input_dir}/sample_lambda_vals.csv")
        unique_lambdas = lam_csv['lambda'].unique()
        assert len(unique_lambdas) == 1, \
            f"Multiple lambdas: {unique_lambdas}. Use --lambda_val."
        lambda_val = float(unique_lambdas[0])

    params = {"script": "stage3_cluster.py",
              "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
              "args": {**vars(args), "lambda_val_resolved": lambda_val,
                       "input_dir": input_dir, "save_dir": save_dir,
                       "harmony_cols_resolved": harmony_cols}}
    with open(f"{save_dir}/params_stage3.json", 'w') as _f:
        json.dump(params, _f, indent=2)
    print(f"Saved params_stage3.json  device={args.device}  "
          f"solver={args.solver}  lambda={lambda_val}", flush=True)

    script_start = time.time()

    # =========================================================================
    # Phase 0: subset zarr (only if --subset_indices)
    # =========================================================================
    if is_subset_run and not os.path.exists(dst_zarr):
        print(f"\n{'='*60}", flush=True)
        print("[Phase 0] Writing subset stacked.zarr", flush=True)
        print(f"{'='*60}", flush=True)
        t0 = time.time()
        z_src = zarr.open_group(src_zarr, mode='r', zarr_format=2)
        X_all = read_elem(z_src['X'])
        obs_all = read_elem(z_src['obs'])
        var_all = read_elem(z_src['var'])
        X_sub = X_all[subset_idx]
        obs_sub = obs_all.iloc[subset_idx].reset_index(drop=False)
        spatial_sub = None
        if 'obsm' in z_src and 'spatial' in z_src['obsm']:
            spatial_sub = read_elem(z_src['obsm/spatial'])[subset_idx]
        del X_all, obs_all; gc.collect()
        zg = zarr.open_group(dst_zarr, mode='w', zarr_format=2)
        write_elem(zg, 'X',   X_sub)
        write_elem(zg, 'obs', obs_sub)
        write_elem(zg, 'var', var_all)
        if spatial_sub is not None:
            zg.require_group('obsm')
            write_elem(zg['obsm'], 'spatial', spatial_sub)
        # copy counts layer for HVG if present
        if 'layers' in z_src and args.hvg_counts_layer in z_src['layers']:
            lyr = read_elem(z_src[f'layers/{args.hvg_counts_layer}'])[subset_idx]
            zg.require_group('layers')
            write_elem(zg['layers'], args.hvg_counts_layer, lyr)
            del lyr
        del X_sub, obs_sub, spatial_sub; gc.collect()
        print(f"[Phase 0 complete] {_fmt(time.time()-t0)}  "
              f"{subset_idx.shape[0]:,} cells → {dst_zarr}", flush=True)

    # =========================================================================
    # Phase 1: Load stacked.zarr
    # =========================================================================
    print(f"\n{'='*60}", flush=True)
    print("[Phase 1] Loading stacked.zarr", flush=True)
    print(f"{'='*60}", flush=True)
    t1 = time.time()

    z_load = zarr.open_group(dst_zarr, mode='r', zarr_format=2)
    obs_load     = read_elem(z_load['obs'])
    var_load     = read_elem(z_load['var'])
    has_spatial  = 'obsm' in z_load and 'spatial' in z_load['obsm']
    spatial_load = read_elem(z_load['obsm/spatial']) if has_spatial else None

    # For zarr-streaming solvers X never enters RAM; for others load it now.
    if use_zarr_stream or is_subset_run:
        X_load = sp.csr_matrix((len(obs_load), len(var_load)), dtype=np.float32)
        _why = ('zarr-stream solver' if use_zarr_stream
                else 'subset run uses the full X from src_zarr in Phase 2')
        print(f"  skipping Phase 1 X load ({_why})", flush=True)
    else:
        print(f"  Loading X ...", flush=True)
        X_load = read_elem(z_load['X'])
    del z_load; gc.collect()

    adata = ad.AnnData(X=X_load, obs=obs_load, var=var_load)
    del X_load; gc.collect()
    if spatial_load is not None:
        adata.obsm['spatial'] = spatial_load
        del spatial_load; gc.collect()

    if 'sample' not in adata.obs.columns:
        adata.obs['sample'] = adata.obs_names.str.rsplit('_', n=1).str[-1]

    print(f"  shape={adata.shape}  X.dtype={adata.X.dtype}  "
          f"RSS={_rss_mb()} MB", flush=True)
    print(f"[Phase 1 complete] {_fmt(time.time()-t1)}", flush=True)

    # =========================================================================
    # Phase 2: Build W + PCA
    # =========================================================================
    print(f"\n{'='*60}", flush=True)
    print(f"[Phase 2] Build W + run_banksy_pca({args.solver})  "
          f"n_comps={args.n_comps}  zscore={args.zscore}  lambda={lambda_val}",
          flush=True)
    print(f"{'='*60}", flush=True)
    t2 = time.time()

    z_check   = zarr.open_group(dst_zarr, mode='r', zarr_format=2)
    pca_exists = (args.resume and
                  'obsm' in z_check and 'X_pca' in z_check['obsm'])

    if pca_exists:
        print(f"  [RESUME] Loading X_pca from zarr", flush=True)
        X_pca = np.asarray(read_elem(z_check['obsm/X_pca']))
        obs_meta = read_elem(z_check['obs'])
        var_meta = read_elem(z_check['var'])
    else:
        # Build W. For a SUBSET run this MUST happen on the FULL object and
        # only then be cut to the subset rows/columns.
        #
        # WHY. BANKSY's neighbour block is the average expression of a cell's
        # k spatial neighbours. Those neighbours are whatever is physically
        # adjacent -- for an epithelial cell, that is stroma, immune and
        # vessel cells. Build W on the subset alone and every neighbour
        # vector instead describes the k nearest OTHER SUBSET cells, which
        # inside a tumour nest is a different measurement, not a noisier
        # version of the same one. Phase 0 writes a subset zarr and Phase 1
        # loads it, so `adata` here holds only the subset; W is therefore
        # built from a stub carrying the full object's spatial coords and
        # sample labels, exactly as the predecessor script
        # sc_dask_pipeline_post_pca_linop_zarr_h5ad_v2_subset.py did
        # ("W computed on all cells - neighborhood preserved").
        #
        # build_W_block reads only obsm['spatial'] and obs[batch_key], never
        # X, so the stub needs no expression matrix and costs ~1.6 GB for a
        # 12.6M-cell object at k=15.
        t_w = time.time()
        w_path = f"{output_dir}/W_block.npz"
        if is_subset_run:
            print(f"  Subset run: building W on the FULL object from "
                  f"{src_zarr}", flush=True)
            _zf = zarr.open_group(src_zarr, mode='r', zarr_format=2)
            _obs_full = read_elem(_zf['obs'])
            if 'obsm' not in _zf or 'spatial' not in _zf['obsm']:
                raise RuntimeError(
                    f"--subset_indices needs obsm/spatial in {src_zarr} to "
                    f"build the full-object W")
            _spatial_full = read_elem(_zf['obsm/spatial'])
            del _zf
            if 'sample' not in _obs_full.columns:
                _obs_full['sample'] = (_obs_full.index.str
                                       .rsplit('_', n=1).str[-1])
            adata_w = ad.AnnData(
                X=sp.csr_matrix((len(_obs_full), 1), dtype=np.float32),
                obs=_obs_full)
            adata_w.obsm['spatial'] = _spatial_full
            del _obs_full, _spatial_full; gc.collect()
            if subset_idx.max() >= adata_w.n_obs:
                raise IndexError(
                    f"--subset_indices max {subset_idx.max():,} exceeds the "
                    f"full object's {adata_w.n_obs:,} cells; the indices must "
                    f"be in --input_dir coordinates")
            print(f"  full-object W stub: {adata_w.n_obs:,} cells "
                  f"(subset is {len(subset_idx):,})", flush=True)
        else:
            adata_w = adata

        w1_path = f"{output_dir}/W1_block.npz"
        can_load_w = (args.save_w and os.path.exists(w_path)
                      and (not args.use_agf or os.path.exists(w1_path)))
        if can_load_w:
            print(f"  Loading W from {w_path} ...", flush=True)
            W = sp.load_npz(w_path)
            W_agf = None
            if args.use_agf:
                W_agf = sp.load_npz(w1_path)
                print(f"  W1 (AGF) loaded  shape={W_agf.shape}  nnz={W_agf.nnz}", flush=True)
            print(f"  W loaded  ({_fmt(time.time()-t_w)})  "
                  f"shape={W.shape}  nnz={W.nnz}", flush=True)
        else:
            if args.use_agf:
                W, W_agf = build_W_block(adata_w, batch_key='sample',
                                         num_neighbours=args.num_neighbours,
                                         nbr_weight_decay=args.nbr_weight_decay,
                                         max_m=1,
                                         num_neighbours_agf=args.num_neighbours_agf,
                                         center_agf=not args.no_center_agf)
                print(f"  W0 built  ({_fmt(time.time()-t_w)})  "
                      f"shape={W.shape}  nnz={W.nnz}", flush=True)
                print(f"  W1 (AGF) shape={W_agf.shape}  nnz={W_agf.nnz}", flush=True)
                if args.save_w:
                    sp.save_npz(w_path, W, compressed=False)
                    sp.save_npz(f"{output_dir}/W1_block.npz", W_agf, compressed=False)
                    print(f"  W0 saved → {w_path}", flush=True)
            else:
                W_agf = None
                W = build_W_block(adata_w, batch_key='sample',
                                  num_neighbours=args.num_neighbours,
                                  nbr_weight_decay=args.nbr_weight_decay)
                print(f"  W built  ({_fmt(time.time()-t_w)})  "
                      f"shape={W.shape}  nnz={W.nnz}", flush=True)
                if args.save_w:
                    sp.save_npz(w_path, W, compressed=False)
                    print(f"  W saved → {w_path}", flush=True)

        # W STAYS AT FULL-OBJECT SHAPE. Do not cut it to subset x subset.
        #
        # run_banksy_pca(subset_idx=...) slices W's ROWS only and keeps every
        # column, so H0 = W[keep] @ X_full. Cutting the columns as well would
        # delete the filtered-out cells from each neighbourhood and break W's
        # row normalisation: sum_j W_ij < 1 at the boundary of the kept set
        # and exactly 0 for a kept cell all of whose neighbours were removed.
        # That is the bug this code path previously had.
        if is_subset_run:
            if W.shape[0] != W.shape[1]:
                raise RuntimeError(f"W must be square, got {W.shape}")
            if subset_idx.max() >= W.shape[0]:
                raise IndexError(
                    f"subset_idx max {subset_idx.max():,} exceeds W's "
                    f"{W.shape[0]:,} rows")
            print(f"  W kept at full-object shape {W.shape[0]:,}x"
                  f"{W.shape[1]:,} (nnz={W.nnz:,}); rows will be sliced to "
                  f"{len(subset_idx):,} inside run_banksy_pca", flush=True)

        # Which AnnData the PCA sees. For a subset run it must be the FULL
        # object, because subset_idx is in full-object coordinates and the
        # per-sample slices come from its obs.
        if is_subset_run:
            adata_pca = adata_w
            if not use_zarr_stream:
                print(f"  Loading FULL X from {src_zarr} for an in-memory "
                      f"solver ...", flush=True)
                _zx = zarr.open_group(src_zarr, mode='r', zarr_format=2)
                _Xfull = read_elem(_zx['X'])
                del _zx
                if not sp.isspmatrix_csr(_Xfull):
                    _Xfull = sp.csr_matrix(_Xfull)
                if _Xfull.dtype != np.float32:
                    _Xfull.data = _Xfull.data.astype(np.float32, copy=False)
                if args.fp64 and args.device == 'cpu':
                    _Xfull.data = _Xfull.data.astype(np.float64)
                adata_pca = ad.AnnData(X=_Xfull, obs=adata_w.obs,
                                       var=var_load)
                adata_pca.obsm['spatial'] = adata_w.obsm['spatial']
                del _Xfull; gc.collect()
                print(f"  full X loaded  shape={adata_pca.shape}  "
                      f"dtype={adata_pca.X.dtype}  RSS={_rss_mb()} MB",
                      flush=True)
        else:
            adata_pca = adata
            # Dtype prep for X (not needed for zarr-stream solvers)
            if not use_zarr_stream:
                import ctypes
                ctypes.CDLL('libc.so.6').malloc_trim(0); gc.collect()
                adata.X = adata.X.tocsr()
                if adata.X.dtype != np.float32:
                    adata.X.data = adata.X.data.astype(np.float32, copy=False)
                if args.fp64 and args.device == 'cpu':
                    adata.X.data = adata.X.data.astype(np.float64)
                    print(f"  X cast to float64 (--fp64)", flush=True)
                else:
                    print(f"  X dtype={adata.X.dtype}", flush=True)

        # ------------------------------------------------------------------
        # HVGs for the SELF half only -- the asymmetric BANKSY case
        # (genes_self=HVGs, genes_nbr=None) documented at
        # banksy_pca_asym.py:20. The self half then carries only variable
        # genes while H0 = W @ X_nbr still averages the FULL panel, so
        # neighbourhood context is not thinned by the HVG cut.
        #
        # For a subset run the ranking is computed on the SUBSET (dst_zarr),
        # which is the point of subclustering: the genes that vary within
        # the epithelium are not the genes that separate epithelium from
        # stroma. The neighbour half still spans every gene in the panel.
        # ------------------------------------------------------------------
        genes_self = None
        if args.n_hvg_self and use_zarr_stream:
            raise RuntimeError(
                f"--n_hvg_self {args.n_hvg_self} asks for an ASYMMETRIC BANKSY "
                f"(HVGs in the self half, all genes in the neighbour half), but "
                f"--solver {args.solver} streams X from zarr and applies a gene "
                f"subset to BOTH halves. Pick one:\n"
                f"  (a) drop --n_hvg_self  -> symmetric full panel, "
                f"n_self = n_nbr = all genes (what gram_gpu actually ran "
                f"before this guard existed);\n"
                f"  (b) --solver linop_gpu / linop_cpu -> true asymmetric "
                f"HVG-self, at in-memory X cost;\n"
                f"  (c) add --hvg_symmetric to rank HVGs and apply them to "
                f"both halves (not yet implemented).")
        if args.n_hvg_self:
            print(f"\n  Selecting {args.n_hvg_self} HVGs for the self half "
                  f"(flavor={args.hvg_flavor}) ...", flush=True)
            t_hvg = time.time()
            if args.hvg_flavor == 'seurat_v3':
                # seurat_v3 is defined on RAW counts; X here is
                # log-normalised, so counts come from the zarr layer.
                z_hvg = zarr.open_group(dst_zarr, mode='r', zarr_format=2)
                if ('layers' not in z_hvg
                        or args.hvg_counts_layer not in z_hvg['layers']):
                    raise RuntimeError(
                        f"layers/{args.hvg_counts_layer} not in {dst_zarr}; "
                        f"needed for --hvg_flavor seurat_v3")
                X_hvg = read_elem(z_hvg[f'layers/{args.hvg_counts_layer}'])
                del z_hvg
                print(f"    read layers/{args.hvg_counts_layer}: "
                      f"{X_hvg.shape}  nnz={X_hvg.nnz:,}  "
                      f"dtype={X_hvg.dtype}", flush=True)
            else:
                if args.solver in _ZARR_STREAM_SOLVERS or is_subset_run:
                    raise RuntimeError(
                        f"--hvg_flavor {args.hvg_flavor} needs X in RAM, but "
                        f"this run never loads it. Use seurat_v3 (reads "
                        f"layers/{args.hvg_counts_layer}) instead.")
                X_hvg = adata.X

            ad_hvg = ad.AnnData(X=X_hvg, var=var_load.copy())
            if args.hvg_subsample and args.hvg_subsample < ad_hvg.n_obs:
                _rs = np.random.default_rng(0).choice(
                    ad_hvg.n_obs, size=args.hvg_subsample, replace=False)
                ad_hvg = ad_hvg[np.sort(_rs)].copy()
                print(f"    subsampled to {ad_hvg.n_obs:,} cells for HVG",
                      flush=True)
            sc.pp.highly_variable_genes(ad_hvg, n_top_genes=args.n_hvg_self,
                                        flavor=args.hvg_flavor)
            genes_self = ad_hvg.var_names[ad_hvg.var.highly_variable].tolist()
            del ad_hvg, X_hvg; gc.collect()

            hvg_path = f"{save_dir}/hvg_self_genes.txt"
            with open(hvg_path, 'w') as _f:
                _f.write('\n'.join(genes_self) + '\n')
            _n_nbr_genes = len(var_load)
            print(f"    {len(genes_self)} HVGs selected "
                  f"({_fmt(time.time() - t_hvg)})", flush=True)
            print(f"    first 15: {genes_self[:15]}", flush=True)
            print(f"    -> {hvg_path}", flush=True)
            print(f"    BANKSY matrix: {len(genes_self)} self + "
                  f"{_n_nbr_genes} nbr = {len(genes_self) + _n_nbr_genes} "
                  f"features (symmetric would be {2 * _n_nbr_genes})",
                  flush=True)

        pca_kwargs = dict(
            genes_self=genes_self,
            genes_nbr=None,
            lambda_val=lambda_val,
            n_comps=args.n_comps,
            zscore=args.zscore,
            batch_key='sample',
            solver=args.solver,
            max_tile_nnz=args.max_tile_nnz,
            n_tiles=args.n_tiles,
            W_agf=W_agf,
            subset_idx=subset_idx,
        )
        if use_zarr_stream:
            # A subset run streams the FULL X from src_zarr so that cells
            # filtered out upstream still contribute their real expression
            # to H0 (and |H1| under AGF).
            pca_kwargs['input_zarr'] = src_zarr if is_subset_run else dst_zarr

        t_pca = time.time()
        embeddings, ev, evr = run_banksy_pca(adata_pca, W, **pca_kwargs)
        _n_expect = len(subset_idx) if is_subset_run else len(adata)
        if embeddings.shape[0] != _n_expect:
            raise RuntimeError(
                f"PCA returned {embeddings.shape[0]} rows, expected "
                f"{_n_expect}")
        del W, W_agf, pca_kwargs
        if is_subset_run:
            del adata_w, adata_pca
        gc.collect()
        print(f"  PCA done  ({_fmt(time.time()-t_pca)})  "
              f"shape={embeddings.shape}", flush=True)
        print(f"  EVR[0:10]={np.round(evr[:10], 5)}", flush=True)

        X_pca    = embeddings.astype(np.float32)
        obs_meta = read_elem(zarr.open_group(dst_zarr, mode='r',
                                             zarr_format=2)['obs'])
        var_meta = read_elem(zarr.open_group(dst_zarr, mode='r',
                                             zarr_format=2)['var'])

        _write_zarr(dst_zarr, 'obsm/X_pca', X_pca)
        _write_zarr(dst_zarr, 'uns/pca', {'variance': ev,
                                           'variance_ratio': evr})
        del embeddings; gc.collect()

    print(f"[Phase 2 complete] {_fmt(time.time()-t2)}", flush=True)

    # Re-enable RMM pool on GPU path: run_banksy_pca resets it via
    # banksy_pca_asym.  Harmony and UMAP allocate/free large blocks
    # repeatedly and OOM without the pool on a full-cohort run.
    if args.device == 'gpu':
        cp, rsc, rmm, rmm_cupy_allocator = _gpu_imports()
        rmm.reinitialize(managed_memory=args.rmm_managed, pool_allocator=True)
        cp.cuda.set_allocator(rmm_cupy_allocator)
        print(f"  RMM pool_allocator=True managed_memory={args.rmm_managed} "
              "(re-enabled for Harmony/UMAP)", flush=True)

    # Bridge: build adata_umap for downstream phases
    obs_meta = _fix_obs_dtypes(obs_meta)
    if 'sample' not in obs_meta.columns:
        obs_meta['sample'] = obs_meta.index.str.rsplit('_', n=1).str[-1]
    adata_umap = ad.AnnData(obs=obs_meta, var=var_meta)
    adata_umap.obsm['X_pca'] = X_pca
    # pca uns may be in zarr already; load if resuming
    z_tmp = zarr.open_group(dst_zarr, mode='r', zarr_format=2)
    if 'uns' in z_tmp and 'pca' in z_tmp['uns']:
        adata_umap.uns['pca'] = read_elem(z_tmp['uns/pca'])
    del z_tmp

    # =========================================================================
    # Phase 3: Harmony
    # =========================================================================
    print(f"\n{'='*60}", flush=True)
    print(f"[Phase 3] Harmony  cols={harmony_cols}  "
          f"theta={args.harmony_theta}", flush=True)
    print(f"{'='*60}", flush=True)
    t3 = time.time()

    z3 = zarr.open_group(dst_zarr, mode='r', zarr_format=2)
    harmony_exists = (args.resume and
                      'obsm' in z3 and 'X_pca_harmony' in z3['obsm'])

    if harmony_exists:
        print(f"  [RESUME] Loading X_pca_harmony", flush=True)
        X_pca_harmony = np.asarray(read_elem(z3['obsm/X_pca_harmony']),
                                   dtype=np.float32)
    elif args.no_harmony:
        print(f"  --no_harmony: X_pca used as X_pca_harmony", flush=True)
        X_pca_harmony = X_pca.astype(np.float32)
        _write_zarr(dst_zarr, 'obsm/X_pca_harmony', X_pca_harmony)
    elif args.device == 'gpu':
        X_np = X_pca.astype(np.float32)
        adata_umap.obsm['X_pca'] = cp.asarray(X_np)
        h_kw, h_info = _harmony_gpu_kwargs(rsc, args, harmony_cols)
        print(f"  rsc {h_info['rsc_version']}  flavor={h_info['flavor']}  "
              f"dtype={h_info['dtype']}  n_clusters={h_info['n_clusters']}  "
              f"seed via {h_info['seed_kw']}", flush=True)
        _pj = f"{save_dir}/params_stage3.json"
        with open(_pj) as _f:
            _params = json.load(_f)
        _params['harmony_resolved'] = h_info
        with open(_pj, 'w') as _f:
            json.dump(_params, _f, indent=2)
        rsc.pp.harmony_integrate(adata_umap, **h_kw)
        X_pca_harmony = _to_numpy(adata_umap.obsm['X_pca_harmony'])
        adata_umap.obsm['X_pca'] = X_np
        cp.get_default_memory_pool().free_all_blocks()
        _write_zarr(dst_zarr, 'obsm/X_pca_harmony', X_pca_harmony)
    else:
        import harmonypy as hm
        for col in obs_meta.columns:
            if obs_meta[col].dtype == object:
                obs_meta[col] = pd.Categorical(obs_meta[col])
        ho = hm.run_harmony(X_pca.astype(np.float32), obs_meta,
                            vars_use=harmony_cols, max_iter_harmony=20,
                            verbose=True, random_state=42,
                            theta=args.harmony_theta)
        X_pca_harmony = np.asarray(ho.Z_corr, dtype=np.float32)
        _write_zarr(dst_zarr, 'obsm/X_pca_harmony', X_pca_harmony)

    adata_umap.obsm['X_pca_harmony'] = X_pca_harmony
    print(f"  output: {X_pca_harmony.shape}", flush=True)
    print(f"[Phase 3 complete] {_fmt(time.time()-t3)}", flush=True)

    # =========================================================================
    # Phase 4: Neighbors
    # =========================================================================
    print(f"\n{'='*60}", flush=True)
    print(f"[Phase 4] Neighbors  leiden_graph={args.leiden_graph}", flush=True)
    print(f"{'='*60}", flush=True)
    t4 = time.time()

    need_cluster_graph = args.leiden_graph == 'cluster'
    z4 = zarr.open_group(dst_zarr, mode='r', zarr_format=2)
    umap_nbr_exists = (args.resume and 'obsp' in z4 and
                       'neighbors_umap_connectivities' in z4['obsp'])
    if umap_nbr_exists:
        # A saved graph built with other n_neighbors/metric is stale: rebuild it,
        # and with it everything downstream (UMAP, Leiden).
        try:
            _p = read_elem(z4['uns/neighbors_umap']).get('params', {})
        except Exception:
            _p = {}
        _saved = (int(_p.get('n_neighbors', -1)), str(_p.get('metric', '')))
        if _saved != (args.n_neighbors, args.metric):
            print(f"  [RESUME] saved UMAP graph n_neighbors/metric={_saved} != "
                  f"({args.n_neighbors}, {args.metric}): rebuilding graph, "
                  f"UMAP and Leiden", flush=True)
            umap_nbr_exists = False
    graph_rebuilt = not umap_nbr_exists
    cluster_nbr_exists = (umap_nbr_exists and need_cluster_graph and
                          'neighbors_cluster_connectivities' in z4['obsp'])

    if umap_nbr_exists and (not need_cluster_graph or cluster_nbr_exists):
        print(f"  [RESUME] Loading neighbor matrices", flush=True)
        adata_umap.obsp['neighbors_umap_connectivities'] = read_elem(
            z4['obsp/neighbors_umap_connectivities'])
        adata_umap.obsp['neighbors_umap_distances'] = read_elem(
            z4['obsp/neighbors_umap_distances'])
        adata_umap.uns['neighbors_umap'] = read_elem(z4['uns/neighbors_umap'])
        if need_cluster_graph:
            adata_umap.obsp['neighbors_cluster_connectivities'] = read_elem(
                z4['obsp/neighbors_cluster_connectivities'])
            adata_umap.obsp['neighbors_cluster_distances'] = read_elem(
                z4['obsp/neighbors_cluster_distances'])
            adata_umap.uns['neighbors_cluster'] = read_elem(
                z4['uns/neighbors_cluster'])
    else:
        X_harm_f32 = X_pca_harmony.astype(np.float32)
        if args.device == 'gpu':
            adata_umap.obsm['X_pca_harmony'] = cp.asarray(X_harm_f32)

        print(f"  UMAP graph: n_neighbors={args.n_neighbors}  "
              f"n_pcs=20  metric={args.metric}", flush=True)
        nbr_fn = rsc.pp.neighbors if args.device == 'gpu' else sc.pp.neighbors
        knn_kw = {}
        if args.device == 'gpu':
            import inspect, typing
            _alg = inspect.signature(nbr_fn).parameters.get('algorithm')
            _ok = typing.get_args(_alg.annotation) if _alg is not None and not isinstance(_alg.annotation, str) else ()
            if _alg is None:
                sys.exit('ERROR: installed rsc.pp.neighbors has no algorithm= argument')
            if _ok and args.knn_algorithm not in _ok:
                sys.exit(f'ERROR: --knn_algorithm {args.knn_algorithm} not in {_ok}')
            knn_kw['algorithm'] = args.knn_algorithm
            print(f"  kNN algorithm: {args.knn_algorithm}", flush=True)
        nbr_fn(adata_umap, use_rep='X_pca_harmony',
               n_neighbors=args.n_neighbors, n_pcs=20,
               metric=args.metric, **_seed_kw(nbr_fn, 42), **knn_kw,
               key_added='neighbors_umap')

        if need_cluster_graph:
            print(f"  Cluster graph: n_neighbors={args.cluster_n_neighbors}  "
                  f"n_pcs={args.cluster_n_pcs}  "
                  f"metric={args.cluster_metric}", flush=True)
            nbr_fn(adata_umap, use_rep='X_pca_harmony',
                   n_neighbors=args.cluster_n_neighbors,
                   n_pcs=args.cluster_n_pcs,
                   metric=args.cluster_metric, **_seed_kw(nbr_fn, 42), **knn_kw,
                   key_added='neighbors_cluster')
        else:
            print(f"  --leiden_graph umap: cluster graph skipped", flush=True)

        if args.device == 'gpu':
            adata_umap.obsm['X_pca_harmony'] = X_harm_f32
            _adata_to_cpu(adata_umap)
            cp.get_default_memory_pool().free_all_blocks()

        _write_zarr(dst_zarr, 'obsp/neighbors_umap_connectivities',
                    adata_umap.obsp['neighbors_umap_connectivities'])
        _write_zarr(dst_zarr, 'obsp/neighbors_umap_distances',
                    adata_umap.obsp['neighbors_umap_distances'])
        _write_zarr(dst_zarr, 'uns/neighbors_umap',
                    adata_umap.uns['neighbors_umap'])
        if need_cluster_graph:
            _write_zarr(dst_zarr, 'obsp/neighbors_cluster_connectivities',
                        adata_umap.obsp['neighbors_cluster_connectivities'])
            _write_zarr(dst_zarr, 'obsp/neighbors_cluster_distances',
                        adata_umap.obsp['neighbors_cluster_distances'])
            _write_zarr(dst_zarr, 'uns/neighbors_cluster',
                        adata_umap.uns['neighbors_cluster'])

    print(f"[Phase 4 complete] {_fmt(time.time()-t4)}", flush=True)

    # =========================================================================
    # Phase 5: UMAP
    # =========================================================================
    print(f"\n{'='*60}", flush=True)
    print(f"[Phase 5] UMAP  min_dist={args.min_dist}  spread={args.spread}",
          flush=True)
    print(f"{'='*60}", flush=True)
    t5 = time.time()

    if args.device == 'gpu' and args.rmm_managed:
        # cuML UMAP/cugraph make some allocations outside RMM (thrust cudaMalloc).
        # An RMM pool reserves ~half the GPU up front and starves them, so drop the
        # pool: plain managed memory, paged in only as used, spills to host RAM.
        import gc as _gc; _gc.collect()
        rmm.reinitialize(managed_memory=True, pool_allocator=False)
        cp.cuda.set_allocator(rmm_cupy_allocator)
        _free, _tot = cp.cuda.runtime.memGetInfo()
        print(f"  RMM pool released for Phase 5/6 (managed, no pool); "
              f"GPU free {_free/2**30:.1f}/{_tot/2**30:.1f} GiB", flush=True)

    z5 = zarr.open_group(dst_zarr, mode='r', zarr_format=2)
    umap_exists = (args.resume and not graph_rebuilt and
                   'obsm' in z5 and 'X_umap' in z5['obsm'])

    if umap_exists:
        print(f"  [RESUME] Loading X_umap", flush=True)
        adata_umap.obsm['X_umap'] = read_elem(z5['obsm/X_umap'])
    else:
        if args.device == 'gpu':
            # rsc.tl.umap lays out from the graph only; no X_pca_harmony on GPU.
            rsc.tl.umap(adata_umap, neighbors_key='neighbors_umap',
                        min_dist=args.min_dist, spread=args.spread,
                        **_seed_kw(rsc.tl.umap, 42))
            adata_umap.obsm['X_umap'] = _to_numpy(adata_umap.obsm['X_umap'])
            adata_umap.obsm['X_pca_harmony'] = X_pca_harmony
            cp.get_default_memory_pool().free_all_blocks()
        else:
            sc.tl.umap(adata_umap, neighbors_key='neighbors_umap',
                       random_state=42, min_dist=args.min_dist,
                       spread=args.spread, init_pos='random')
        print(f"  X_umap: {adata_umap.obsm['X_umap'].shape}", flush=True)
        _write_zarr(dst_zarr, 'obsm/X_umap', adata_umap.obsm['X_umap'])

    print(f"[Phase 5 complete] {_fmt(time.time()-t5)}", flush=True)

    # =========================================================================
    # Phase 6: Leiden
    # =========================================================================
    print(f"\n{'='*60}", flush=True)
    print(f"[Phase 6] Leiden  resolution={args.leiden_resolution}  "
          f"graph={args.leiden_graph}", flush=True)
    print(f"{'='*60}", flush=True)
    t6 = time.time()

    z6 = zarr.open_group(dst_zarr, mode='r', zarr_format=2)
    leiden_obs    = read_elem(z6['obs'])
    leiden_exists = (args.resume and not graph_rebuilt and
                     'leiden' in leiden_obs.columns)

    if leiden_exists:
        print(f"  [RESUME] leiden column already in zarr/obs", flush=True)
        adata_umap.obs['leiden'] = leiden_obs['leiden'].values
    else:
        leiden_nbr_key = f'neighbors_{args.leiden_graph}'
        if args.device == 'gpu':
            adata_umap.obsm['X_pca_harmony'] = cp.asarray(
                X_pca_harmony.astype(np.float32))
            # re-upload neighbor graphs to GPU
            rsc.tl.leiden(adata_umap, neighbors_key=leiden_nbr_key,
                          n_iterations=100,
                          resolution=args.leiden_resolution,
                          **_seed_kw(rsc.tl.leiden, 42))
            adata_umap.obsm['X_pca_harmony'] = X_pca_harmony
            rsc.get.anndata_to_CPU(adata_umap)
            cp.get_default_memory_pool().free_all_blocks()
        else:
            sc.tl.leiden(adata_umap, neighbors_key=leiden_nbr_key,
                         flavor='igraph', n_iterations=2,
                         resolution=args.leiden_resolution,
                         random_state=42)

        n_cl = adata_umap.obs['leiden'].nunique()
        print(f"  {n_cl} clusters", flush=True)
        print(adata_umap.obs['leiden'].value_counts().to_string(), flush=True)

        obs_df = _fix_obs_dtypes(leiden_obs.copy())
        obs_df['leiden'] = adata_umap.obs['leiden'].values
        _write_zarr(dst_zarr, 'obs', obs_df)

    print(f"[Phase 6 complete] {_fmt(time.time()-t6)}", flush=True)

    # =========================================================================
    # Phase 6b: optional h5ad
    # =========================================================================
    if args.save_h5ad:
        h5ad_path = f"{save_dir}/{args.h5ad_name}"
        print(f"\n  Writing {h5ad_path} ...", flush=True)
        _adata_to_cpu(adata_umap)
        _fix_obs_dtypes(adata_umap.obs)
        adata_umap.write_h5ad(h5ad_path)
        print(f"  → {os.path.getsize(h5ad_path)/1e9:.2f} GB", flush=True)

    # =========================================================================
    # Phase 7: Plots
    # =========================================================================
    print(f"\n{'='*60}", flush=True)
    print("[Phase 7] Plots", flush=True)
    print(f"{'='*60}", flush=True)
    t7 = time.time()
    plt_dir = f"{save_dir}/plot"
    os.makedirs(plt_dir, exist_ok=True)

    # EVR
    if 'pca' in adata_umap.uns:
        evr_arr = np.asarray(adata_umap.uns['pca']['variance_ratio'])
        n_pcs   = len(evr_arr)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].bar(range(1, n_pcs + 1), evr_arr * 100,
                    color='steelblue', edgecolor='none')
        axes[0].set_xlabel('PC'); axes[0].set_ylabel('EVR (%)')
        axes[0].set_title('Per-PC explained variance')
        axes[1].plot(range(1, n_pcs + 1), np.cumsum(evr_arr) * 100,
                     marker='.', color='steelblue')
        for y, c, lbl in [(90, 'red', '90%'), (95, 'orange', '95%')]:
            axes[1].axhline(y, color=c, ls='--', lw=0.8, label=lbl)
        axes[1].set_xlabel('PCs'); axes[1].set_ylabel('Cumulative EVR (%)')
        axes[1].set_title('Cumulative explained variance')
        axes[1].legend()
        plt.tight_layout()
        for ext in ('png', 'svg'):
            plt.savefig(f"{plt_dir}/pca_variance_explained.{ext}",
                        dpi=300 if ext == 'png' else None,
                        bbox_inches='tight')
        plt.close()
        print(f"  Saved pca_variance_explained.{{png,svg}}", flush=True)

    mode = args.umap_plot
    if mode in ('auto', 'datashader'):
        try:
            import datashader  # noqa: F401
            mode = 'datashader'
        except ImportError:
            if args.umap_plot == 'datashader':
                raise
            mode = 'raster'
    print(f"  UMAP plots: {mode}", flush=True)
    for col in ('sample', 'leiden'):
        if col not in adata_umap.obs.columns:
            continue
        if mode == 'scanpy':
            adata_umap.obs[col] = adata_umap.obs[col].astype('category')
            fig, ax = plt.subplots(figsize=(8, 6))
            sc.pl.umap(adata_umap, ax=ax, show=False, color=col, size=0.2)
            plt.tight_layout()
            # PNG only: an SVG stores every cell as a vector element (11.8 GB and
            # ~30 min each at 84M cells, job 1275315).
            plt.savefig(f"{plt_dir}/umap_{col}.png", dpi=300, bbox_inches='tight')
            plt.close()
        else:
            _umap_raster_plot(_to_numpy(adata_umap.obsm['X_umap']),
                              adata_umap.obs[col], col,
                              f"{plt_dir}/umap_{col}.png", mode,
                              label_centroids=(col == 'leiden'))
    print(f"  Saved umap_sample + umap_leiden (png) → {plt_dir}/", flush=True)

    print(f"[Phase 7 complete] {_fmt(time.time()-t7)}", flush=True)

    # =========================================================================
    # Summary
    # =========================================================================
    total = time.time() - script_start
    print(f"\n{'='*60}", flush=True)
    print(f"PIPELINE COMPLETE  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
          flush=True)
    print(f"  device={args.device}  solver={args.solver}  "
          f"lambda={lambda_val}  leiden_graph={args.leiden_graph}", flush=True)
    timing = {
        'phase1_load':      time.time() - script_start,  # placeholder; reuse t1
        'phase2_pca':       t3 - t2,
        'phase3_harmony':   t4 - t3,
        'phase4_neighbors': t5 - t4,
        'phase5_umap':      t6 - t5,
        'phase6_leiden':    t7 - t6,
        'phase7_plots':     time.time() - t7,
        'total':            total,
    }
    # recompute phase1 properly
    timing['phase1_load'] = t2 - script_start
    for k, v in timing.items():
        print(f"  {k:<22} {_fmt(v)}", flush=True)
    pd.DataFrame([timing]).to_csv(f"{save_dir}/pipeline_timing.csv",
                                  index=False)
    print(f"\nOutputs → {dst_zarr}", flush=True)
    print(f"Plots   → {plt_dir}/", flush=True)
    print(f"{'='*60}", flush=True)
