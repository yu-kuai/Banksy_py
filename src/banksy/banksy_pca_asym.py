# Asymmetric BANKSY PCA: independent gene sets for X_self and H0_nbr,
# with optional per-sample Z-scoring.
#
# BANKSY matrix:
#   M = [ sqrt(1-λ) * Z(X_self).T ]   n_self rows
#       [ sqrt(λ)   * Z(H0_nbr).T ]   n_nbr  rows
#
# Solvers:
#   linop_cpu          : matrix-free LinearOperator + scipy svds PROPACK (CPU)
#   linop_gpu          : matrix-free CuPy LinearOperator + cupyx svds ARPACK (GPU)
#   dask_cpu           : lazy dask BANKSY + scanpy covariance_eigh (CPU)
#   dask_gpu           : lazy dask BANKSY + rapids-singlecell covariance_eigh (GPU)
#   gram_cpu     : 1-pass sparse covariance + eigh (CPU, fp32 C, fp64 C_ss scratch)
#   gram_gpu     : 1-pass sparse covariance + eigh (GPU, fp32 throughout)
#   gram_cpu : alias for gram_cpu (explicit 1-pass name)
#   gram_gpu : alias for gram_gpu (explicit 1-pass name)
#
# gram notes:
#   - only valid with zscore='per_batch'
#   - H pre-centered (1 SpMV per sample) → no cancellation in C_hh; C_hh/C_sh in fp32
#   - C_ss computed in fp64 scratch (X.T@X - n*outer(mu,mu) is cancellation-prone)
#   - per-sample stats cached during cov build; recovery uses cache (no W@X re-pass)
#
# Scaling assumption (multi-sample only):
#   Each sample's X_s must fit in GPU VRAM (gram_gpu) or CPU RAM
#   (gram_cpu) as a whole sparse matrix — the covariance loop loads the
#   full sample before chunking rows.  Typical safe range: ≤ 2M cells/sample
#   on a 40 GB A100.  A single sample containing the full dataset (e.g. 100M
#   cells) is NOT supported and will OOM.
#
# Z-scoring modes:
#   'global'     — mean/std across all cells (default, matches banksy_pca.py)
#   'per_batch' — mean/std within each sample independently
#
# Gene filter modes (all combinations supported):
#   genes_self=None, genes_nbr=None  →  standard symmetric BANKSY
#   genes_self=HVGs, genes_nbr=None  →  HVG self, full neighborhood
#   genes_self=A,    genes_nbr=B     →  fully independent gene sets
#
# Usage:
#   from banksy_pca_asym import run_banksy_pca
#
#   adata_full, W = prepare_multi_adata(merged_adata, normalize=False, n_hvg=None)
#
#   # symmetric, per-sample Z-score
#   embeddings, ev, evr = run_banksy_pca(adata_full, W,
#                                             zscore='per_batch',
#                                             batch_key='sample')
#
#   # asymmetric HVG self + full H0, global Z-score
#   embeddings, ev, evr = run_banksy_pca(adata_full, W,
#                                             genes_self=hvg_list,
#                                             genes_nbr=None)

import time
import threading
import os
import numpy as np
import scipy.sparse as sparse
import anndata
import pandas as pd
import psutil

_proc = psutil.Process(os.getpid())
_t0   = time.time()

SOLVERS = ('linop_cpu', 'linop_gpu', 'dask_cpu', 'dask_gpu',
           'gram_cpu', 'gram_gpu')


class MemMonitor:
    """Background thread polling VRAM (if CuPy available) and CPU RSS."""

    def __init__(self, interval: float = 0.5):
        self.interval  = interval
        self.peak_vram = 0.0
        self.peak_rss  = 0.0
        self._stop     = threading.Event()
        self._thread   = None

    def _poll(self):
        import sys
        # Only use CuPy if it is already imported — never trigger a fresh import
        # from a background thread. A fresh import on a CPU node holds Python's
        # module-level import lock for cupy while CUDA initializes, causing any
        # dask code in the main thread that probes for cupy to deadlock.
        _cp      = sys.modules.get('cupy', None)
        _has_gpu = _cp is not None

        while not self._stop.is_set():
            if _has_gpu:
                try:
                    free, total = _cp.cuda.runtime.memGetInfo()
                    vram_used = (total - free) / (1024 ** 3)
                    if vram_used > self.peak_vram:
                        self.peak_vram = vram_used
                except Exception:
                    pass
            rss_used = _proc.memory_info().rss / (1024 ** 3)
            if rss_used > self.peak_rss:
                self.peak_rss = rss_used
            self._stop.wait(self.interval)

    def start(self):
        self._stop.clear()
        self.peak_vram = 0.0
        self.peak_rss  = 0.0
        self._thread   = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join()
        elapsed = time.time() - _t0
        print(f"[PEAK  {elapsed:7.1f}s] {'peak during monitored region':<55} "
              f"VRAM={self.peak_vram:.2f} GB  RSS={self.peak_rss:.2f} GB",
              flush=True)
        return self.peak_vram, self.peak_rss


# ---------------------------------------------------------------------------
# Stat helpers
# ---------------------------------------------------------------------------

def _sparse_mean_std(X_csr):
    mean    = np.asarray(X_csr.mean(axis=0)).ravel()
    X2      = X_csr.copy()
    X2.data **= 2
    sq_mean = np.asarray(X2.mean(axis=0)).ravel()
    std     = np.sqrt(np.maximum(sq_mean - mean ** 2, 0.0))
    return mean, std


def _nbr_mean_std(W, X_csr, chunk_size, verbose=True):
    n_cells = W.shape[0]
    n_nbr   = X_csr.shape[1]
    nbr_sum    = np.zeros(n_nbr, dtype=np.float64)
    nbr_sq_sum = np.zeros(n_nbr, dtype=np.float64)
    for i in range(0, n_cells, chunk_size):
        j     = min(i + chunk_size, n_cells)
        chunk = W[i:j, :] @ X_csr
        if sparse.issparse(chunk):
            chunk = chunk.toarray()
        chunk = chunk.astype(np.float64)
        nbr_sum    += chunk.sum(axis=0)
        nbr_sq_sum += (chunk ** 2).sum(axis=0)
        if verbose:
            print(f"  nbr mean/std pass: {j}/{n_cells} cells", flush=True)
    mean = nbr_sum / n_cells
    std  = np.sqrt(np.maximum(nbr_sq_sum / n_cells - mean ** 2, 0.0))
    return mean, std


def _sample_X_cpu(input_zarr, X_csr_nbr, start, end, n_genes, gene_indices):
    """One sample's neighbour-side X, from zarr or from an in-memory CSR."""
    if input_zarr is not None:
        return _load_csr_from_zarr(input_zarr, start, end, n_genes,
                                   gene_indices)
    X = _csr_row_view(X_csr_nbr, start, end).astype(np.float32, copy=False)
    if gene_indices is not None:
        X = X[:, gene_indices]
    return X


def _sample_X_self_cpu(X_s_cpu, X_csr_self, X_csr_nbr, input_zarr,
                       start, end, keep_s, self_rel, nbr_rel):
    """One sample's self-side X, or None when it is the neighbour matrix.

    Returns None whenever the self block can reuse the already-uploaded
    neighbour matrix (symmetric gene sets), so the common case costs nothing.
    Two ways the self block can differ:
      * zarr / shared load  -> column positions self_rel inside X_s_cpu
      * in-memory asymmetric -> a genuinely separate matrix X_csr_self
    """
    if input_zarr is None and X_csr_self is not None \
            and X_csr_self is not X_csr_nbr:
        Xp = _csr_row_view(X_csr_self, start, end).astype(np.float32,
                                                          copy=False)
        return Xp if keep_s is None else Xp[keep_s]
    if self_rel is None and nbr_rel is None:
        return None
    rows = X_s_cpu if keep_s is None else X_s_cpu[keep_s]
    return rows if self_rel is None else rows[:, self_rel]


def _chan_global_means(mu_all, n_keep_all):
    """Weighted global mean and per-sample deviations for Chan's merge.

    The 1-pass builders accumulate each sample's CENTERED scatter
    M2_s = sum_i (x_i - mu_s)(x_i - mu_s)^T. Chan's parallel formula turns
    those into the scatter about the GLOBAL mean without a second data pass:

        M2_global = sum_s M2_s + sum_s n_s (mu_s - mu_g)(mu_s - mu_g)^T

    and the same identity holds blockwise for the cross terms, because the
    builders' cross blocks are exact centered scatters too (sum_i (h_i - mu_n_s)
    is identically zero). The second term is positive semi-definite and is
    formed from (n_samp x g) means only, so nothing cancels catastrophically.

    Returns (mu_g, d, w, n_total) with d[s] = mu_all[s] - mu_g; the between-
    sample term for blocks (a, b) is then (w[:, None] * d_a).T @ d_b.
    """
    w       = np.asarray(n_keep_all, dtype=np.float64)
    n_total = float(w.sum())
    if n_total <= 0:
        raise ValueError("no cells kept across any sample")
    mu64 = np.asarray(mu_all, dtype=np.float64)
    mu_g = (w[:, None] * mu64).sum(axis=0) / n_total
    return mu_g, mu64 - mu_g[None, :], w, n_total


def _std_from_scatter(diag, n_total):
    """Global std + the 1e-10 guard, from a merged scatter diagonal."""
    std = np.sqrt(np.maximum(np.asarray(diag, dtype=np.float64) / n_total, 0.0))
    std[std == 0] = 1.0
    return std + 1e-10


def _csr_diag_block(W, start, end):
    """Extract W[start:end, start:end] from a block-diagonal CSR W in O(nnz_s).

    Because W is block-diagonal every nonzero in rows [start,end) has a column
    index in [start,end), so we only need to shift indptr and indices — no
    column-filtering pass required (SciPy's generic W[r,c] indexing is O(nnz_total)).
    """
    rs = int(W.indptr[start])
    re = int(W.indptr[end])
    nnz_s     = re - rs
    ptr_dtype = np.int64 if nnz_s       >= np.iinfo(np.int32).max else np.int32
    idx_dtype = np.int64 if (end-start) >= np.iinfo(np.int32).max else ptr_dtype
    indptr     = (W.indptr[start:end + 1] - rs).astype(ptr_dtype, copy=False)
    indices    = (W.indices[rs:re] - start).astype(idx_dtype, copy=False)
    data_dtype = np.complex64 if np.iscomplexobj(W.data) else np.float32
    data       = W.data[rs:re].astype(data_dtype, copy=False)
    return sparse.csr_matrix((data, indices, indptr),
                              shape=(end - start, end - start), copy=False)


def _get_sample_slices(adata, batch_key):
    """Return list of (start, end) cell index ranges per sample.
    Assumes adata is sorted by batch_key (contiguous per sample).
    Vectorized: 50 ms at 100M cells vs ~40 s for the Python loop.
    """
    col    = adata.obs[batch_key]
    codes  = col.cat.codes.to_numpy() if hasattr(col, 'cat') else np.asarray(col)
    if len(codes) == 0:
        return []
    change = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends   = np.concatenate((change, [len(codes)]))
    if len(starts) != len(np.unique(codes)):
        raise ValueError(f"adata must be sorted contiguously by '{batch_key}'")
    return list(zip(starts.tolist(), ends.tolist()))


def _normalize_subset_idx(subset_idx, n_full):
    """Validate and normalise subset_idx to a strictly increasing int64 array.

    Strictly increasing is required, not merely a set: the per-sample
    partition below uses np.searchsorted, and the output rows must stay
    contiguous per sample and aligned 1-to-1 with the caller's obs order.
    """
    if subset_idx is None:
        return None
    idx = np.asarray(subset_idx)
    if idx.dtype == bool:
        if idx.ndim != 1 or len(idx) != n_full:
            raise ValueError(
                f"Boolean subset_idx must have shape ({n_full},), got {idx.shape}"
            )
        idx = np.flatnonzero(idx).astype(np.int64)
    else:
        idx = np.asarray(idx, dtype=np.int64).ravel()
        if len(idx) == 0:
            raise ValueError("subset_idx is empty")
        if idx[0] < 0 or idx[-1] >= n_full or np.any(idx < 0) or np.any(idx >= n_full):
            raise IndexError(
                f"subset_idx values must lie in [0, {n_full}), "
                f"got min={idx.min()}, max={idx.max()}"
            )
        if len(idx) > 1 and np.any(idx[1:] <= idx[:-1]):
            raise ValueError(
                "subset_idx must be strictly increasing (sorted, unique) so "
                "subset rows remain contiguous per sample and aligned with obs"
            )
    if len(idx) == 0:
        raise ValueError("subset_idx selected 0 cells")
    return idx


def _partition_subset_by_sample(sample_slices, subset_idx):
    """Map full-object subset_idx into per-sample local indices and output slices.

    The neighbourhood contract lives here: keep_locals[s] indexes rows of the
    FULL sample block, so callers slice W_s[keep_s] (rows only) and leave the
    columns alone. Cells filtered out in a previous round therefore still
    contribute their expression to H0 = W_s[keep_s] @ X_s, while every
    statistic is divided by len(keep_s).

    Returns
    -------
    active_slices : list of (start_full, end_full)
        Only samples with at least 1 kept cell.
    keep_locals : list of ndarray[int64] or None
        Local indices in [0, end_full - start_full) for each active sample.
        None entries when subset_idx is None.
    sub_slices : list of (sub_start, sub_end)
        Contiguous output slices in [0, n_cells_out) for each active sample.
    n_cells_out : int
        Total output rows (= len(subset_idx), else n_full).
    """
    if subset_idx is None:
        return (
            sample_slices,
            [None] * len(sample_slices),
            sample_slices,
            sample_slices[-1][1] if sample_slices else 0,
        )

    active_slices = []
    keep_locals   = []
    sub_slices    = []
    for start, end in sample_slices:
        sub_start = int(np.searchsorted(subset_idx, start, side='left'))
        sub_end   = int(np.searchsorted(subset_idx, end,   side='left'))
        if sub_end == sub_start:
            continue  # sample had 0 cells kept -- skipped entirely
        active_slices.append((start, end))
        keep_locals.append((subset_idx[sub_start:sub_end] - start).astype(np.int64))
        sub_slices.append((sub_start, sub_end))

    n_cells_out = len(subset_idx)
    if not active_slices:
        raise ValueError("subset_idx matched 0 cells across all sample_slices")
    return active_slices, keep_locals, sub_slices, n_cells_out


def _per_batch_total_var(std_self, std_nbr, n_keep_per_sample, lambda_val,
                         n_cells_out):
    """trace(C) / n_cells_out, matching the gram solvers bit for bit.

    gram normalises each sample's block by sx = (std if std > 0 else 1) + 1e-10
    while the numerator carries std**2, so a gene contributes
    n_keep * (std / (std + 1e-10))**2 -- which is n_keep for an informative
    gene and exactly 0 for one that is constant within that sample. linop
    previously used the nominal n_self*(1-lambda) + n_nbr*lambda, which
    overstates total_var (and so understates evr) whenever any gene is
    constant in any sample.

    std_self / std_nbr must be the RAW per-sample stds, before the
    `std[std == 0] = 1.0` fix-up.
    """
    nk  = np.asarray(n_keep_per_sample, dtype=np.float64)[:, None]
    rs  = std_self / (std_self + 1e-10)
    rn  = std_nbr  / (std_nbr  + 1e-10)
    tr  = ((1.0 - lambda_val) * float((nk * rs ** 2).sum())
           + lambda_val       * float((nk * rn ** 2).sum()))
    return tr / float(n_cells_out)


def _per_batch_stats(X_csr_self, X_csr_nbr, W, sample_slices, chunk_size,
                     keep_locals=None):
    """Compute per-sample mean/std for X_self and H0_nbr = W_s @ X_nbr_s.

    keep_locals : list of per-sample local index arrays (or None entries), or None
        Subset mode. Statistics are computed over the KEPT cells only, but the
        neighbour block still uses W's kept rows against the FULL X_nbr_s, so
        filtered-out neighbours keep contributing to H0.

    Returns (mu_self, std_self, mu_nbr, std_nbr, n_keep_per_sample).
    """
    n_samples = len(sample_slices)
    n_self    = X_csr_self.shape[1]
    n_nbr     = X_csr_nbr.shape[1]

    mu_self  = np.zeros((n_samples, n_self),  dtype=np.float64)
    std_self = np.ones( (n_samples, n_self),  dtype=np.float64)
    mu_nbr   = np.zeros((n_samples, n_nbr),   dtype=np.float64)
    std_nbr  = np.ones( (n_samples, n_nbr),   dtype=np.float64)

    _nbr_is_self = (X_csr_nbr is X_csr_self)
    n_keep_per_sample = np.empty(n_samples, dtype=np.int64)
    for s, (start, end) in enumerate(sample_slices):
        keep_s = None if keep_locals is None else keep_locals[s]
        n_keep_per_sample[s] = (end - start) if keep_s is None else len(keep_s)
        print(f"  [sample {s+1}/{n_samples}] cells {start}:{end}"
              + ("" if keep_s is None
                 else f"  (keep={n_keep_per_sample[s]}/{end-start})"), flush=True)
        X_s      = _csr_row_view(X_csr_self, start, end)
        X_self_s = X_s if keep_s is None else X_s[keep_s]
        mu_self[s], std_self[s] = _sparse_mean_std(X_self_s)
        W_s      = W[start:end, start:end]
        # ROWS ONLY: W_keep_s is (n_keep, n_s_full) and _nbr_mean_std divides
        # by W.shape[0], so every statistic lands on n_keep.
        W_keep_s = W_s if keep_s is None else W_s[keep_s]
        X_nbr_s  = X_s if _nbr_is_self else _csr_row_view(X_csr_nbr, start, end)
        mu_nbr[s], std_nbr[s] = _nbr_mean_std(W_keep_s, X_nbr_s,
                                               chunk_size=chunk_size,
                                               verbose=False)

    # raw stds captured before the zero fix-up, for exact total_var
    std_self_raw = std_self.copy()
    std_nbr_raw  = std_nbr.copy()
    std_self[std_self == 0] = 1.0
    std_nbr[ std_nbr  == 0] = 1.0
    return (mu_self, std_self, mu_nbr, std_nbr,
            n_keep_per_sample, std_self_raw, std_nbr_raw)


# ---------------------------------------------------------------------------
# Dask helpers (used by dask_cpu and dask_gpu)
# ---------------------------------------------------------------------------

# Process-global cache for X_sample in zarr-stream mode.
# Holds at most one sample at a time — evicted when a new (s_start, s_end) key
# is seen. Safe only with the synchronous dask scheduler (same process, serial
# task execution), which is always set before calling sc.pp.pca here.
_zarr_sample_cache: dict = {}


def _load_csr_from_zarr(zarr_path, row_start, row_end, n_genes, gene_indices=None):
    """Load CSR rows [row_start:row_end] from a zarr X store (data/indices/indptr).
    If gene_indices is provided, subset columns to those indices after loading.
    """
    import zarr as _zarr
    z       = _zarr.open_group(zarr_path, mode='r')
    iptr    = z['X/indptr'][row_start:row_end + 1]
    nnz0    = int(iptr[0])
    nnz1    = int(iptr[-1])
    data    = z['X/data'][nnz0:nnz1].astype(np.float32, copy=False)
    indices = z['X/indices'][nnz0:nnz1]
    nnz_s   = nnz1 - nnz0
    indptr  = (iptr - nnz0).astype(np.int64 if nnz_s >= np.iinfo(np.int32).max else np.int32)
    X = sparse.csr_matrix((data, indices, indptr),
                           shape=(row_end - row_start, n_genes))
    if gene_indices is not None:
        X = X[:, gene_indices]
    return X


def _read_zarr_var_names(input_zarr):
    """var_names from a zarr store (plain array or pandas-3 nullable group)."""
    import zarr as _zarr_mod
    from anndata.io import read_elem
    z = _zarr_mod.open_group(input_zarr, mode='r')
    names = np.asarray(read_elem(z['var/_index'])).astype(str)
    del z
    return names


def _resolve_zarr_gene_sets(adata, input_zarr, n_genes_zarr,
                            genes_self=None, genes_nbr=None, gene_indices=None):
    """Resolve gene_indices / genes_self / genes_nbr for the zarr gram solvers.

    The zarr path loads ONE matrix per sample. Asymmetry is expressed as two
    sets of column positions INTO that loaded matrix rather than two loads:

      load_idx : columns to read from zarr        (None = all -> the fast path
                 whenever genes_nbr is None, i.e. the --n_hvg_self case)
      self_rel : positions inside X_s for the self block      (None = all)
      nbr_rel  : positions inside X_s for the nbr/AGF blocks  (None = all)

    Returns (load_idx, self_rel, nbr_rel, n_self, n_nbr).
    """
    if genes_self is None and genes_nbr is None:
        if gene_indices is None:
            return None, None, None, n_genes_zarr, n_genes_zarr
        gi = np.asarray(gene_indices, dtype=np.int64).ravel()
        return gi, None, None, len(gi), len(gi)

    if gene_indices is not None:
        raise ValueError("Pass either gene_indices OR genes_self/genes_nbr, "
                         "not both")

    if adata is not None and len(adata.var_names) == n_genes_zarr:
        var_names = np.asarray(adata.var_names, dtype=str)
    else:
        var_names = _read_zarr_var_names(input_zarr)
    name_to_pos = {g: i for i, g in enumerate(var_names)}

    def _map(gene_list, label):
        if gene_list is None:
            return None
        gene_list = list(gene_list)
        if len(gene_list) == 0:
            raise ValueError(f"{label} is empty")
        missing = [g for g in gene_list if g not in name_to_pos]
        if missing:
            raise KeyError(f"{label} contains {len(missing)} genes not in "
                           f"var_names (e.g. {missing[:5]})")
        pos = np.array([name_to_pos[g] for g in gene_list], dtype=np.int64)
        if len(np.unique(pos)) != len(pos):
            raise ValueError(f"{label} contains duplicate genes")
        return pos

    idx_self = _map(genes_self, 'genes_self')
    idx_nbr  = _map(genes_nbr,  'genes_nbr')

    # Fast common case: genes_self = HVGs, genes_nbr = None (full panel).
    # Load every column exactly as before; only the self block is narrowed.
    if idx_nbr is None:
        n_self = len(idx_self) if idx_self is not None else n_genes_zarr
        return None, idx_self, None, n_self, n_genes_zarr

    if idx_self is not None and np.array_equal(idx_self, idx_nbr):
        return idx_self, None, None, len(idx_self), len(idx_nbr)

    if idx_self is None:
        return None, None, idx_nbr, n_genes_zarr, len(idx_nbr)

    load_idx = np.union1d(idx_self, idx_nbr)
    self_rel = np.searchsorted(load_idx, idx_self).astype(np.int64)
    nbr_rel  = np.searchsorted(load_idx, idx_nbr).astype(np.int64)
    if (len(self_rel) == len(load_idx)
            and np.array_equal(self_rel, np.arange(len(load_idx)))):
        self_rel = None
    if (len(nbr_rel) == len(load_idx)
            and np.array_equal(nbr_rel, np.arange(len(load_idx)))):
        nbr_rel = None
    return load_idx, self_rel, nbr_rel, len(idx_self), len(idx_nbr)


def _spatial_bisect_indices(coords, n_tiles):
    """Recursive median bisection along widest coordinate axis.
    Returns list of n_tiles disjoint sorted int64 index arrays partitioning 0..len(coords)-1.
    """
    n = len(coords)
    if n_tiles <= 1 or n <= 1:
        return [np.arange(n, dtype=np.int64)]
    tiles = [np.arange(n, dtype=np.int64)]
    while len(tiles) < n_tiles:
        k = int(np.argmax([len(t) for t in tiles]))
        idx = tiles.pop(k)
        if len(idx) < 2:
            tiles.append(idx)
            break
        c = coords[idx]
        axis = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
        mid = len(idx) // 2
        part = np.argpartition(c[:, axis], mid)
        tiles.append(np.sort(idx[part[:mid]]))
        tiles.append(np.sort(idx[part[mid:]]))
    return tiles


def _build_tile_csr(X_s_cpu, W_s_cpu, core, W1_s_cpu=None):
    """Extract minimal (X_tile_cpu, W0_tile_cpu, W1_tile_cpu_or_None) for a tile's core + halo.

    Row layout of X_tile_cpu:
        [0 : n_core]         -> core cells (in `core` order)
        [n_core : len(read)] -> exact halo cells referenced by W0 (and W1 when provided)

    W0_tile_cpu has shape (n_core, len(read)) with column indices remapped to 0..len(read)-1.
    W1_tile_cpu (complex64) has the same shape/remapping when W1_s_cpu is provided.
    """
    n_s    = X_s_cpu.shape[0]
    n_core = len(core)
    W0_core = W_s_cpu[core]

    if W1_s_cpu is not None:
        W1_core   = W1_s_cpu[core]
        uniq_nbrs = np.union1d(W0_core.indices, W1_core.indices)
    else:
        uniq_nbrs = np.unique(W0_core.indices)

    halo = np.setdiff1d(uniq_nbrs, core, assume_unique=True)
    read = np.concatenate([core, halo])

    col_map = np.empty(n_s, dtype=np.int32)
    col_map[read] = np.arange(len(read), dtype=np.int32)

    # Keep int64 indptr if this core block alone overflows int32, so the
    # caller can observe W0_tile.nnz >= int32_max and subdivide instead of
    # silently wrapping the pointer.
    _ptr0_dt = np.int64 if W0_core.nnz >= np.iinfo(np.int32).max else np.int32
    W0_tile_cpu = sparse.csr_matrix(
        (W0_core.data.astype(np.float32, copy=False),
         col_map[W0_core.indices],
         W0_core.indptr.astype(_ptr0_dt, copy=False)),
        shape=(n_core, len(read)),
        copy=False,
    )

    if W1_s_cpu is not None:
        _ptr1_dt = np.int64 if W1_core.nnz >= np.iinfo(np.int32).max else np.int32
        W1_tile_cpu = sparse.csr_matrix(
            (W1_core.data.astype(np.complex64, copy=False),
             col_map[W1_core.indices],
             W1_core.indptr.astype(_ptr1_dt, copy=False)),
            shape=(n_core, len(read)),
            copy=False,
        )
    else:
        W1_tile_cpu = None

    X_tile_cpu = X_s_cpu[read]
    return X_tile_cpu, W0_tile_cpu, W1_tile_cpu


def _iter_safe_spatial_tiles(X_s_cpu, W_s_cpu, coords_s, max_tile_nnz, n_tiles=None,
                              W1_s_cpu=None, core_indices=None):
    """Yield (core, X_tile_cpu, W0_tile_cpu, W1_tile_cpu_or_None) guaranteed nnz < int32_max.

    If a tile's core+halo exceeds max_tile_nnz (e.g. highly skewed cell density),
    subdivide that tile recursively along its widest spatial axis (or cell index if
    coords_s is None).

    core_indices : 1D sorted local indices in [0, n_s), or None
        Subset mode. Only these cells are partitioned into tile cores, while
        _build_tile_csr still pulls each tile's exact halo from the FULL
        X_s_cpu / W_s_cpu / W1_s_cpu. Filtered-out cells therefore keep
        contributing to H0 without ever being treated as cells to embed,
        and unrelated ones never reach the GPU.
    """
    int32_safe = min(int(max_tile_nnz), np.iinfo(np.int32).max - 1)
    base_core  = (np.arange(X_s_cpu.shape[0], dtype=np.int64)
                  if core_indices is None
                  else np.asarray(core_indices, dtype=np.int64))
    n_base     = len(base_core)
    init_tiles = (int(n_tiles) if n_tiles is not None
                  else max(1, int(np.ceil(X_s_cpu.nnz / float(int32_safe)))))
    init_tiles = max(1, min(init_tiles, n_base))

    if coords_s is not None and init_tiles > 1:
        # bisect only over the core cells; halos are added per tile below
        stack = [np.sort(base_core[t])
                 for t in _spatial_bisect_indices(coords_s[base_core], init_tiles)]
    else:
        stack = [arr for arr in np.array_split(base_core, init_tiles) if len(arr) > 0]

    while stack:
        core = stack.pop(0)
        X_tile, W0_tile, W1_tile = _build_tile_csr(X_s_cpu, W_s_cpu, core, W1_s_cpu)
        _w1_too_big = (W1_tile is not None
                       and W1_tile.nnz >= np.iinfo(np.int32).max)
        if (X_tile.nnz >= np.iinfo(np.int32).max
                or W0_tile.nnz >= np.iinfo(np.int32).max
                or _w1_too_big
                or (n_tiles is None and X_tile.nnz > int32_safe and len(core) >= 2)):
            if len(core) < 2:
                raise ValueError(f"Single cell + halo exceeds int32 nnz limit ({X_tile.nnz})")
            del X_tile, W0_tile, W1_tile
            if coords_s is not None:
                c = coords_s[core]
                axis = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
                mid = len(core) // 2
                part = np.argpartition(c[:, axis], mid)
                stack.insert(0, np.sort(core[part[mid:]]))
                stack.insert(0, np.sort(core[part[:mid]]))
            else:
                mid = len(core) // 2
                stack.insert(0, core[mid:])
                stack.insert(0, core[:mid])
            continue
        yield core, X_tile, W0_tile, W1_tile


def _upload_csr_int32_gpu(X_cpu):
    """Upload a SciPy CSR matrix (with nnz < 2^31-1) to CuPy with explicit int32 indptr/indices.

    CRITICAL: When X_cpu was sliced from an int64 CSR matrix, SciPy keeps indptr/indices
    as int64 even when nnz < 2^31-1. rapids_singlecell's gram_csr_upper requires int32.
    """
    import cupy as cp
    import cupyx.scipy.sparse as csp
    assert X_cpu.nnz < np.iinfo(np.int32).max, f"Tile nnz={X_cpu.nnz} exceeds int32 max"
    if not X_cpu.has_sorted_indices:
        X_cpu.sort_indices()
    X_gpu = csp.csr_matrix(
        (cp.asarray(X_cpu.data.astype(np.float32, copy=False)),
         cp.asarray(X_cpu.indices.astype(np.int32, copy=False)),
         cp.asarray(X_cpu.indptr.astype(np.int32, copy=False))),
        shape=X_cpu.shape,
    )
    return X_gpu


def _upload_w1_split_gpu(W1_cpu):
    """Upload complex64 W1 to GPU, sharing idx/ptr between real and imag CSR matrices."""
    import cupy as cp
    import cupyx.scipy.sparse as csp
    assert W1_cpu.nnz < np.iinfo(np.int32).max
    if not W1_cpu.has_sorted_indices:
        W1_cpu.sort_indices()
    idx_g = cp.asarray(W1_cpu.indices.astype(np.int32, copy=False))
    ptr_g = cp.asarray(W1_cpu.indptr.astype(np.int32, copy=False))
    re_g  = cp.asarray(np.ascontiguousarray(W1_cpu.data.real, dtype=np.float32))
    im_g  = cp.asarray(np.ascontiguousarray(W1_cpu.data.imag, dtype=np.float32))
    W1_re = csp.csr_matrix((re_g, idx_g, ptr_g), shape=W1_cpu.shape)
    W1_im = csp.csr_matrix((im_g, idx_g, ptr_g), shape=W1_cpu.shape)
    return W1_re, W1_im


def _split_w1_cpu(W1_cpu):
    """Split complex64 W1 into real/imag scipy CSR matrices sharing indices/indptr."""
    if not W1_cpu.has_sorted_indices:
        W1_cpu.sort_indices()
    W1_re = sparse.csr_matrix(
        (np.ascontiguousarray(W1_cpu.data.real, dtype=np.float32),
         W1_cpu.indices, W1_cpu.indptr),
        shape=W1_cpu.shape, copy=False)
    W1_im = sparse.csr_matrix(
        (np.ascontiguousarray(W1_cpu.data.imag, dtype=np.float32),
         W1_cpu.indices, W1_cpu.indptr),
        shape=W1_cpu.shape, copy=False)
    return W1_re, W1_im


def _banksy_chunk_asym(cell_start, cell_end, W, X_csr_self, X_csr_nbr,
                       X_mean, X_std, nbr_mean, nbr_std,
                       scale_own, scale_nbr):
    X_chunk   = X_csr_self[cell_start:cell_end].toarray().astype(np.float64)
    nbr_chunk = W[cell_start:cell_end, :] @ X_csr_nbr
    if sparse.issparse(nbr_chunk):
        nbr_chunk = nbr_chunk.toarray()
    nbr_chunk = nbr_chunk.astype(np.float64)
    X_z   = (X_chunk   - X_mean)   / (X_std   + 1e-10) * scale_own
    nbr_z = (nbr_chunk - nbr_mean) / (nbr_std + 1e-10) * scale_nbr
    return np.concatenate([X_z, nbr_z], axis=1)


def _build_banksy_dask_asym(X_csr_self, X_csr_nbr, W, lambda_val,
                             X_mean, X_std, nbr_mean, nbr_std, chunk_size):
    import dask
    import dask.array as da
    n_cells   = X_csr_self.shape[0]
    n_self    = X_csr_self.shape[1]
    n_nbr     = X_csr_nbr.shape[1]
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))
    delayed_chunks = []
    for i in range(0, n_cells, chunk_size):
        j = min(i + chunk_size, n_cells)
        chunk_d = dask.delayed(_banksy_chunk_asym)(
            i, j, W, X_csr_self, X_csr_nbr,
            X_mean, X_std, nbr_mean, nbr_std, scale_own, scale_nbr,
        )
        arr = da.from_delayed(chunk_d, shape=(j - i, n_self + n_nbr), dtype=np.float64)
        delayed_chunks.append(arr)
    banksy_dask = da.concatenate(delayed_chunks, axis=0)
    assert banksy_dask.chunksize[1] == banksy_dask.shape[1]
    return banksy_dask


def _build_banksy_dask_asym_persample(X_csr_self, X_csr_nbr, W, lambda_val,
                                       mu_self, std_self, mu_nbr, std_nbr,
                                       sample_slices, chunk_size=50_000):
    """Per-sample dask BANKSY: sub-chunked within each sample so no single
    delayed task materialises more than chunk_size rows at once."""
    import dask
    import dask.array as da
    n_self    = X_csr_self.shape[1]
    n_nbr     = X_csr_nbr.shape[1]
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))
    delayed_chunks = []
    for s, (start, end) in enumerate(sample_slices):
        for i in range(start, end, chunk_size):
            j = min(i + chunk_size, end)
            chunk_d = dask.delayed(_banksy_chunk_asym)(
                i, j, W, X_csr_self, X_csr_nbr,
                mu_self[s], std_self[s], mu_nbr[s], std_nbr[s],
                scale_own, scale_nbr,
            )
            arr = da.from_delayed(chunk_d, shape=(j - i, n_self + n_nbr), dtype=np.float64)
            delayed_chunks.append(arr)
    banksy_dask = da.concatenate(delayed_chunks, axis=0)
    assert banksy_dask.chunksize[1] == banksy_dask.shape[1]
    return banksy_dask


def _banksy_chunk_asym_zarr(cell_start, cell_end, s_start, s_end,
                             input_zarr, n_genes, W,
                             X_mean, X_std, nbr_mean, nbr_std,
                             scale_own, scale_nbr):
    """Like _banksy_chunk_asym but reads X from zarr instead of in-memory CSR.
    Loads only one sample's rows (s_start:s_end) per call — X never fully in RAM.
    W[cell_start:cell_end, s_start:s_end] is used because W is block-diagonal,
    so only the sample block is non-zero.
    """
    X_self   = _load_csr_from_zarr(input_zarr, cell_start, cell_end, n_genes)
    X_sample = _load_csr_from_zarr(input_zarr, s_start,    s_end,    n_genes)
    X_chunk   = X_self.toarray().astype(np.float64)
    W_block   = W[cell_start:cell_end, s_start:s_end]
    nbr_chunk = W_block @ X_sample
    if sparse.issparse(nbr_chunk):
        nbr_chunk = nbr_chunk.toarray()
    nbr_chunk = nbr_chunk.astype(np.float64)
    X_z   = (X_chunk   - X_mean)   / (X_std   + 1e-10) * scale_own
    nbr_z = (nbr_chunk - nbr_mean) / (nbr_std + 1e-10) * scale_nbr
    return np.concatenate([X_z, nbr_z], axis=1)


def _build_banksy_dask_asym_persample_zarr(input_zarr, n_genes, W, lambda_val,
                                            mu_self, std_self, mu_nbr, std_nbr,
                                            sample_slices, chunk_size=50_000):
    """Per-sample zarr-backed dask BANKSY: X is never loaded into RAM.
    Each delayed task reads only its own sub-chunk rows + its sample rows from zarr.
    """
    import dask
    import dask.array as da
    n_cols    = n_genes * 2
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))
    delayed_chunks = []
    for s, (s_start, s_end) in enumerate(sample_slices):
        for i in range(s_start, s_end, chunk_size):
            j = min(i + chunk_size, s_end)
            chunk_d = dask.delayed(_banksy_chunk_asym_zarr)(
                i, j, s_start, s_end,
                input_zarr, n_genes, W,
                mu_self[s], std_self[s], mu_nbr[s], std_nbr[s],
                scale_own, scale_nbr,
            )
            arr = da.from_delayed(chunk_d, shape=(j - i, n_cols), dtype=np.float64)
            delayed_chunks.append(arr)
    banksy_dask = da.concatenate(delayed_chunks, axis=0)
    assert banksy_dask.chunksize[1] == banksy_dask.shape[1]
    return banksy_dask


def _banksy_chunk_asym_zarr_v2(cell_start, cell_end, s_start, s_end,
                                input_zarr, n_genes, W,
                                X_mean, X_std, nbr_mean, nbr_std,
                                scale_own, scale_nbr,
                                gene_indices=None):
    """Like _banksy_chunk_asym_zarr but caches X_sample across sub-chunk calls.

    Within one sample, X_sample (full sample rows) is identical for every
    sub-chunk task.  With the synchronous dask scheduler tasks run serially
    in the same process, so the module-level _zarr_sample_cache is shared.
    The cache holds exactly one entry; when a new (s_start, s_end) key is
    seen the old entry is evicted immediately, so peak memory = one X_sample.
    """
    global _zarr_sample_cache
    cache_key = (input_zarr, s_start, s_end)

    if cache_key not in _zarr_sample_cache:
        _zarr_sample_cache.clear()   # evict previous sample
        _zarr_sample_cache[cache_key] = _load_csr_from_zarr(
            input_zarr, s_start, s_end, n_genes, gene_indices)

    X_self   = _load_csr_from_zarr(input_zarr, cell_start, cell_end, n_genes, gene_indices)
    X_sample = _zarr_sample_cache[cache_key]

    X_chunk   = X_self.toarray().astype(np.float64)
    W_block   = W[cell_start:cell_end, s_start:s_end]
    nbr_chunk = W_block @ X_sample
    if sparse.issparse(nbr_chunk):
        nbr_chunk = nbr_chunk.toarray()
    nbr_chunk = nbr_chunk.astype(np.float64)
    X_z   = (X_chunk   - X_mean)   / (X_std   + 1e-10) * scale_own
    nbr_z = (nbr_chunk - nbr_mean) / (nbr_std + 1e-10) * scale_nbr
    return np.concatenate([X_z, nbr_z], axis=1)


def _build_banksy_dask_asym_persample_zarr_v2(input_zarr, n_genes, W, lambda_val,
                                               mu_self, std_self, mu_nbr, std_nbr,
                                               sample_slices, chunk_size=50_000,
                                               gene_indices=None):
    """Like _build_banksy_dask_asym_persample_zarr but uses _banksy_chunk_asym_zarr_v2
    so X_sample is loaded from zarr once per sample instead of once per sub-chunk.
    Requires synchronous dask scheduler.
    """
    import dask
    import dask.array as da
    n_selected = len(gene_indices) if gene_indices is not None else n_genes
    n_cols    = n_selected * 2
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))
    delayed_chunks = []
    for s, (s_start, s_end) in enumerate(sample_slices):
        for i in range(s_start, s_end, chunk_size):
            j = min(i + chunk_size, s_end)
            chunk_d = dask.delayed(_banksy_chunk_asym_zarr_v2)(
                i, j, s_start, s_end,
                input_zarr, n_genes, W,
                mu_self[s], std_self[s], mu_nbr[s], std_nbr[s],
                scale_own, scale_nbr,
                gene_indices,
            )
            arr = da.from_delayed(chunk_d, shape=(j - i, n_cols), dtype=np.float64)
            delayed_chunks.append(arr)
    banksy_dask = da.concatenate(delayed_chunks, axis=0)
    assert banksy_dask.chunksize[1] == banksy_dask.shape[1]
    return banksy_dask


def _per_batch_stats_from_zarr(input_zarr, n_genes, W, sample_slices, chunk_size,
                                 gene_indices=None, keep_locals=None):
    """Compute per-sample mean/std by loading one sample at a time from zarr.
    Peak memory = one sample's X (~3 GB for the largest sample) rather than all of X.
    """
    n_samples  = len(sample_slices)
    n_selected = len(gene_indices) if gene_indices is not None else n_genes
    mu_self  = np.zeros((n_samples, n_selected), dtype=np.float64)
    std_self = np.ones( (n_samples, n_selected), dtype=np.float64)
    mu_nbr   = np.zeros((n_samples, n_selected), dtype=np.float64)
    std_nbr  = np.ones( (n_samples, n_selected), dtype=np.float64)
    n_keep_per_sample = np.empty(n_samples, dtype=np.int64)
    for s, (start, end) in enumerate(sample_slices):
        keep_s = None if keep_locals is None else keep_locals[s]
        n_keep_per_sample[s] = (end - start) if keep_s is None else len(keep_s)
        print(f"  [sample {s+1}/{n_samples}] cells {start}:{end}"
              + ("" if keep_s is None
                 else f"  (keep={n_keep_per_sample[s]}/{end-start})"), flush=True)
        X_s      = _load_csr_from_zarr(input_zarr, start, end, n_genes, gene_indices)
        X_self_s = X_s if keep_s is None else X_s[keep_s]
        mu_self[s], std_self[s] = _sparse_mean_std(X_self_s)
        W_s      = W[start:end, start:end]
        W_keep_s = W_s if keep_s is None else W_s[keep_s]   # ROWS ONLY
        mu_nbr[s], std_nbr[s]  = _nbr_mean_std(W_keep_s, X_s,
                                                chunk_size=chunk_size,
                                                verbose=False)
        del X_s, X_self_s
    std_self_raw = std_self.copy()
    std_nbr_raw  = std_nbr.copy()
    std_self[std_self == 0] = 1.0
    std_nbr[ std_nbr  == 0] = 1.0
    return (mu_self, std_self, mu_nbr, std_nbr,
            n_keep_per_sample, std_self_raw, std_nbr_raw)


def _global_stats_from_zarr(input_zarr, n_genes, W, sample_slices, chunk_size,
                             gene_indices=None):
    """Compute global (across all cells) mean/std for X_self and W@X_nbr from zarr.
    W is block-diagonal so we process one sample at a time for memory efficiency.
    """
    n_total     = sum(end - start for start, end in sample_slices)
    n_selected  = len(gene_indices) if gene_indices is not None else n_genes
    sum_self    = np.zeros(n_selected, dtype=np.float64)
    sum_sq_self = np.zeros(n_selected, dtype=np.float64)
    sum_nbr     = np.zeros(n_selected, dtype=np.float64)
    sum_sq_nbr  = np.zeros(n_selected, dtype=np.float64)
    n_samples   = len(sample_slices)
    for s, (start, end) in enumerate(sample_slices):
        print(f"  [global stats {s+1}/{n_samples}] cells {start}:{end}", flush=True)
        X_s = _load_csr_from_zarr(input_zarr, start, end, n_genes, gene_indices)
        X2 = X_s.copy(); X2.data **= 2
        sum_self    += np.asarray(X_s.sum(axis=0)).ravel()
        sum_sq_self += np.asarray(X2.sum(axis=0)).ravel()
        del X2
        W_s = W[start:end, start:end]
        for i in range(0, end - start, chunk_size):
            j     = min(i + chunk_size, end - start)
            chunk = W_s[i:j, :] @ X_s
            if sparse.issparse(chunk):
                chunk = chunk.toarray()
            chunk = np.asarray(chunk, dtype=np.float64)
            sum_nbr    += chunk.sum(axis=0)
            sum_sq_nbr += (chunk ** 2).sum(axis=0)
        del X_s
    mean_self = sum_self    / n_total
    mean_nbr  = sum_nbr     / n_total
    std_self  = np.sqrt(np.maximum(sum_sq_self / n_total - mean_self ** 2, 0.0))
    std_nbr   = np.sqrt(np.maximum(sum_sq_nbr  / n_total - mean_nbr  ** 2, 0.0))
    # raw copies, before the zero fix-up, for an exact total_var
    std_self_raw = std_self.copy()
    std_nbr_raw  = std_nbr.copy()
    std_self[std_self == 0] = 1.0
    std_nbr[ std_nbr  == 0] = 1.0
    return mean_self, std_self, mean_nbr, std_nbr, std_self_raw, std_nbr_raw


def _banksy_chunk_asym_global_zarr(cell_start, cell_end, s_start, s_end,
                                    input_zarr, n_genes, W,
                                    global_mean_self, global_std_self,
                                    global_mean_nbr, global_std_nbr,
                                    scale_own, scale_nbr,
                                    gene_indices=None):
    """Chunk builder for global-zscore zarr-stream: same cache logic as v2
    but applies a single global mean/std instead of per-sample stats.
    """
    global _zarr_sample_cache
    cache_key = (input_zarr, s_start, s_end)
    if cache_key not in _zarr_sample_cache:
        _zarr_sample_cache.clear()
        _zarr_sample_cache[cache_key] = _load_csr_from_zarr(
            input_zarr, s_start, s_end, n_genes, gene_indices)
    X_self   = _load_csr_from_zarr(input_zarr, cell_start, cell_end, n_genes, gene_indices)
    X_sample = _zarr_sample_cache[cache_key]
    X_chunk   = X_self.toarray().astype(np.float64)
    W_block   = W[cell_start:cell_end, s_start:s_end]
    nbr_chunk = W_block @ X_sample
    if sparse.issparse(nbr_chunk):
        nbr_chunk = nbr_chunk.toarray()
    nbr_chunk = np.asarray(nbr_chunk, dtype=np.float64)
    X_z   = (X_chunk   - global_mean_self) / (global_std_self + 1e-10) * scale_own
    nbr_z = (nbr_chunk - global_mean_nbr)  / (global_std_nbr  + 1e-10) * scale_nbr
    return np.concatenate([X_z, nbr_z], axis=1)


def _build_banksy_dask_asym_global_zarr(input_zarr, n_genes, W, lambda_val,
                                         global_mean_self, global_std_self,
                                         global_mean_nbr, global_std_nbr,
                                         sample_slices, chunk_size=50_000,
                                         gene_indices=None):
    """Lazy dask BANKSY array for global-zscore zarr-stream.
    Mirrors _build_banksy_dask_asym_persample_zarr_v2 but uses global stats.
    Requires synchronous dask scheduler.
    """
    import dask
    import dask.array as da
    n_selected = len(gene_indices) if gene_indices is not None else n_genes
    n_cols    = n_selected * 2
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))
    delayed_chunks = []
    for s_start, s_end in sample_slices:
        for i in range(s_start, s_end, chunk_size):
            j       = min(i + chunk_size, s_end)
            chunk_d = dask.delayed(_banksy_chunk_asym_global_zarr)(
                i, j, s_start, s_end,
                input_zarr, n_genes, W,
                global_mean_self, global_std_self,
                global_mean_nbr, global_std_nbr,
                scale_own, scale_nbr,
                gene_indices,
            )
            arr = da.from_delayed(chunk_d, shape=(j - i, n_cols), dtype=np.float64)
            delayed_chunks.append(arr)
    banksy_dask = da.concatenate(delayed_chunks, axis=0)
    assert banksy_dask.chunksize[1] == banksy_dask.shape[1]
    return banksy_dask


def _make_banksy_adata_asym(adata, genes_self, genes_nbr, banksy_dask):
    var_own = (adata[:, genes_self].var if genes_self is not None else adata.var).copy()
    var_nbr = (adata[:, genes_nbr].var if genes_nbr is not None else adata.var).copy()
    var_own['is_nbr'] = False
    var_nbr = var_nbr.copy()
    var_nbr.index = var_nbr.index.astype(str) + '_nbr'
    var_nbr['is_nbr'] = True
    return anndata.AnnData(
        X=banksy_dask,
        obs=adata.obs.copy(),
        var=pd.concat([var_own, var_nbr]),
    )


def _csr_row_view(X, start, end):
    """Return a CSR matrix for rows [start:end] of X sharing X's data/indices arrays.

    scipy's csr_matrix[start:end] always copies data+indices (even in 1.17+).
    This function constructs the slice using numpy views so no bulk copy occurs —
    only a tiny adjusted indptr array (~4 B × (end-start+1)) is allocated.
    The caller must not modify the returned matrix's data in place.
    """
    rs = int(X.indptr[start])
    re = int(X.indptr[end])
    return sparse.csr_matrix(
        (X.data[rs:re], X.indices[rs:re], X.indptr[start:end + 1] - rs),
        shape=(end - start, X.shape[1]),
        copy=False,
    )


# ---------------------------------------------------------------------------
# Solver: linop_cpu
# ---------------------------------------------------------------------------

def _pca_linop_cpu_asym(X_csr_self, X_csr_nbr, W, lambda_val,
                         X_mean, X_std, nbr_mean, nbr_std, n_comps,
                         zscore, sample_slices,
                         mu_self, std_self, mu_nbr, std_nbr,
                         fp_dtype=np.float64,
                         linop_svd_solver='propack',
                         subset_idx=None, total_var=None):
    """subset_idx: FULL-object row indices to embed. W and X stay full; only
    W's ROWS are sliced, so H0 = W[keep] @ X_full keeps filtered-out
    neighbours in every neighbourhood. total_var, when given, replaces the
    nominal n_self*(1-lambda)+n_nbr*lambda so evr matches the gram solvers.
    """
    from scipy.sparse.linalg import LinearOperator, svds, eigsh
    n_cells   = X_csr_self.shape[0]
    n_self    = X_csr_self.shape[1]
    n_nbr     = X_csr_nbr.shape[1]
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))

    keep_locals = sub_slices = None
    if subset_idx is None:
        n_cells_out = n_cells
    else:
        n_cells_out = int(len(subset_idx))
        if zscore == 'per_batch':
            # sample_slices here is already the ACTIVE list from the caller.
            _, keep_locals, sub_slices, _ = _partition_subset_by_sample(
                sample_slices, subset_idx)

    # Wt is built inside the 'global' branch only. per_batch uses per-sample
    # Wt_blocks and never reads a global transpose; materialising one costs
    # ~12-25 GB at 80-100M cells for nothing.

    if zscore == 'global':
        sx         = (X_std    + 1e-10).astype(fp_dtype)
        sn         = (nbr_std  + 1e-10).astype(fp_dtype)
        mu_over_sx = (X_mean   / sx).astype(fp_dtype)
        mu_over_sn = (nbr_mean / sn).astype(fp_dtype)
        X_mean_f   = X_mean.astype(fp_dtype)
        nbr_mean_f = nbr_mean.astype(fp_dtype)

        if subset_idx is None:
            X_self_op = X_csr_self
            W_op      = W
            Wt_op     = sparse.csr_matrix(W.T).astype(fp_dtype, copy=False)
        else:
            X_self_op = X_csr_self[subset_idx]                 # out x n_self
            W_op      = W[subset_idx].astype(fp_dtype, copy=False)  # out x n_full
            Wt_op     = sparse.csr_matrix(W_op.T)              # n_full x out

        def matvec(v):
            v    = np.asarray(v, dtype=fp_dtype).ravel()
            vsum = v.sum()
            top    = (X_self_op.T @ v     - X_mean_f   * vsum) / sx * scale_own
            Wt_v   = Wt_op @ v
            bottom = (X_csr_nbr.T  @ Wt_v - nbr_mean_f * vsum) / sn * scale_nbr
            return np.concatenate([top, bottom])

        def rmatvec(u):
            u  = np.asarray(u, dtype=fp_dtype).ravel()
            u1 = u[:n_self] * scale_own
            u2 = u[n_self:] * scale_nbr
            top    = X_self_op @ (u1 / sx) - fp_dtype(mu_over_sx @ u1)
            u2s    = u2 / sn
            bottom = W_op @ (X_csr_nbr @ u2s) - fp_dtype(mu_over_sn @ u2)
            return top + bottom

    else:  # per_batch
        # Use view-based row slices so X's bulk data/indices are NOT copied.
        # scipy's csr[i:j] always copies in 1.17+; _csr_row_view shares the arrays.
        # Total: ~3 MB × n_samples instead of n_GB × n_samples.
        # X_nbr_blocks stay FULL (n_s_full rows) in subset mode; only the
        # self block and W's rows are narrowed to the kept cells.
        _full_self    = [_csr_row_view(X_csr_self, s, e)            for s, e in sample_slices]
        X_nbr_blocks  = (_full_self if (X_csr_nbr is X_csr_self)
                         else [_csr_row_view(X_csr_nbr, s, e)       for s, e in sample_slices])
        if keep_locals is None:
            X_self_blocks = _full_self
            W_blocks      = [W[s:e, s:e].astype(fp_dtype, copy=False) for s, e in sample_slices]
        else:
            X_self_blocks = [b if keep_locals[i] is None else b[keep_locals[i]]
                             for i, b in enumerate(_full_self)]
            W_blocks      = [(W[s:e, s:e].astype(fp_dtype, copy=False)
                              if keep_locals[i] is None
                              else W[s:e, s:e].astype(fp_dtype, copy=False)[keep_locals[i]])
                             for i, (s, e) in enumerate(sample_slices)]
        # (n_s_full x n_keep) -- transpose of the row-sliced block
        Wt_blocks     = [sparse.csr_matrix(b.T) for b in W_blocks]
        out_slices    = (sub_slices if sub_slices is not None
                         else list(sample_slices))
        # Pre-cast per-sample stats to fp_dtype so matvec output stays in fp_dtype
        sx_blocks = [(std_self[s] + 1e-10).astype(fp_dtype) for s in range(len(sample_slices))]
        sn_blocks = [(std_nbr[s]  + 1e-10).astype(fp_dtype) for s in range(len(sample_slices))]
        mu_self_f = [mu_self[s].astype(fp_dtype)             for s in range(len(sample_slices))]
        mu_nbr_f  = [mu_nbr[s].astype(fp_dtype)              for s in range(len(sample_slices))]

        def matvec(v):
            v        = np.asarray(v, dtype=fp_dtype).ravel()
            res_self = np.zeros(n_self, dtype=fp_dtype)
            res_nbr  = np.zeros(n_nbr,  dtype=fp_dtype)
            for s, (a, b) in enumerate(out_slices):
                v_s    = v[a:b]
                vsum_s = v_s.sum()
                res_self += (X_self_blocks[s].T @ v_s
                             - mu_self_f[s] * vsum_s) / sx_blocks[s]
                res_nbr  += (X_nbr_blocks[s].T @ (Wt_blocks[s] @ v_s)
                             - mu_nbr_f[s]  * vsum_s) / sn_blocks[s]
            return np.concatenate([res_self * scale_own, res_nbr * scale_nbr])

        def rmatvec(u):
            u   = np.asarray(u, dtype=fp_dtype).ravel()
            u1  = u[:n_self] * scale_own
            u2  = u[n_self:] * scale_nbr
            res = np.zeros(n_cells_out, dtype=fp_dtype)
            for s, (a, b) in enumerate(out_slices):
                u1s  = u1 / sx_blocks[s]
                u2s  = u2 / sn_blocks[s]
                res[a:b] += (X_self_blocks[s] @ u1s
                             - np.dot(mu_self_f[s], u1s))
                res[a:b] += (W_blocks[s] @ (X_nbr_blocks[s] @ u2s)
                             - np.dot(mu_nbr_f[s], u2s))
            return res

    if linop_svd_solver == 'bbt_arpack':
        # Work in n_feat-dimensional space via eigsh on B @ B.T (n_feat × n_feat).
        # Working vectors are n_feat-dimensional → O(ncv × n_feat) memory, constant in n_cells.
        # Each operator application: rmatvec(v) → 1 n_cells-sized intermediate (400 MB at 100M),
        # then matvec(w) → n_feat-sized result. The intermediate is never accumulated.
        n_feat = n_self + n_nbr

        def bbt_matvec(v):
            w = rmatvec(np.asarray(v, dtype=fp_dtype))  # (n_cells,) — one vector only
            return matvec(w)                             # (n_feat,)

        A_op = LinearOperator(shape=(n_feat, n_feat), matvec=bbt_matvec, dtype=fp_dtype)
        print(f"  B@B.T operator shape: {A_op.shape}  k={n_comps}  solver=bbt_arpack",
              flush=True)
        _monitor = MemMonitor(interval=0.5).start()
        eigenvalues, U_feat = eigsh(A_op, k=n_comps, which='LM')
        _monitor.stop()

        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues, U_feat = eigenvalues[idx], U_feat[:, idx]
        S = np.sqrt(np.maximum(eigenvalues, 0.0))

        # Recovery: embeddings = B.T @ U_feat  (= right singular vectors × singular values)
        # One rmatvec call per PC — each is a single (n_cells,) vector.
        print(f"  Recovery: embeddings = B.T @ U ({n_comps} rmatvec calls) ...", flush=True)
        embeddings = np.column_stack([rmatvec(U_feat[:, i]) for i in range(n_comps)])

        ev   = eigenvalues / n_cells_out
        _tv  = (total_var if total_var is not None
                else n_self * (1.0 - lambda_val) + n_nbr * lambda_val)
        evr  = ev / _tv
        return embeddings, ev, evr

    n_feat = n_self + n_nbr

    def matmat_op(X):
        X   = np.asarray(X, dtype=fp_dtype)
        out = np.empty((n_feat, X.shape[1]), dtype=fp_dtype)
        for i in range(X.shape[1]):
            out[:, i] = matvec(X[:, i])
        return out

    def rmatmat_op(X):
        X   = np.asarray(X, dtype=fp_dtype)
        out = np.empty((n_cells_out, X.shape[1]), dtype=fp_dtype)
        for i in range(X.shape[1]):
            out[:, i] = rmatvec(X[:, i])
        return out

    M_op = LinearOperator(shape=(n_feat, n_cells_out),
                          matvec=matvec, rmatvec=rmatvec,
                          matmat=matmat_op, rmatmat=rmatmat_op,
                          dtype=fp_dtype)
    print(f"  LinearOperator shape: {M_op.shape}  k={n_comps}  solver={linop_svd_solver}",
          flush=True)
    _monitor = MemMonitor(interval=0.5).start()
    U, S, Vt = svds(M_op, k=n_comps, solver=linop_svd_solver)
    _monitor.stop()

    idx = np.argsort(S)[::-1]
    S, Vt = S[idx], Vt[idx, :]
    embeddings = Vt.T * S
    ev   = S ** 2 / n_cells_out
    _tv  = (total_var if total_var is not None
            else n_self * (1.0 - lambda_val) + n_nbr * lambda_val)
    evr  = ev / _tv
    return embeddings, ev, evr


# ---------------------------------------------------------------------------
# Solver: gram_cpu
# ---------------------------------------------------------------------------

def _build_banksy_cov_sparse(X_csr_self, X_csr_nbr, W,
                              zscore, sample_slices,
                              X_mean, X_std, nbr_mean, nbr_std,
                              mu_self, std_self, mu_nbr, std_nbr,
                              lambda_val, chunk_size, fp_dtype):
    """Build the (2g × 2g) BANKSY covariance C = BᵀB using the sparse XᵀX identity:

        ZᵀZ = D⁻¹(XᵀX − n·μμᵀ)D⁻¹

    X is never densified. H = W@X is materialised one chunk at a time.
    Works for both zscore='global' and zscore='per_batch'.
    """
    n_cells      = X_csr_self.shape[0]
    n_self       = X_csr_self.shape[1]
    n_nbr        = X_csr_nbr.shape[1]
    scale_own    = float(np.sqrt(1.0 - lambda_val))
    scale_nbr    = float(np.sqrt(lambda_val))
    _nbr_is_self = (X_csr_nbr is X_csr_self)
    # For global zscore, sample_slices is None — treat all cells as one block.
    # W is block-diagonal so W[i:j, :] @ X gives correct per-row neighbour averages.
    if sample_slices is None:
        sample_slices = [(0, n_cells)]
    n_samp = len(sample_slices)

    C_ss = np.zeros((n_self, n_self), dtype=fp_dtype)
    C_sh = np.zeros((n_self, n_nbr),  dtype=fp_dtype)
    C_hh = np.zeros((n_nbr,  n_nbr),  dtype=fp_dtype)

    for s, (start, end) in enumerate(sample_slices):
        n_s  = end - start
        X_s  = _csr_row_view(X_csr_self, start, end).astype(fp_dtype, copy=False)
        Xn_s = (X_s if _nbr_is_self
                else _csr_row_view(X_csr_nbr, start, end).astype(fp_dtype, copy=False))
        W_s  = W[start:end, start:end].astype(fp_dtype, copy=False)
        print(f"  [gram {s+1}/{n_samp}] cells {start}:{end}", flush=True)

        if zscore == 'global':
            mu_x_s = X_mean.astype(fp_dtype)
            mu_n_s = nbr_mean.astype(fp_dtype)
            sx_s   = (X_std   + 1e-10).astype(fp_dtype)
            sn_s   = (nbr_std + 1e-10).astype(fp_dtype)
        else:
            mu_x_s = mu_self[s].astype(fp_dtype)
            mu_n_s = mu_nbr[s].astype(fp_dtype)
            sx_s   = (std_self[s] + 1e-10).astype(fp_dtype)
            sn_s   = (std_nbr[s]  + 1e-10).astype(fp_dtype)

        # Self block: XᵀX - n_s·μμᵀ  (sparse × sparse, no densification of X)
        C_ss_s  = (X_s.T @ X_s).toarray()
        C_ss_s -= n_s * np.outer(mu_x_s, mu_x_s)
        C_ss   += (C_ss_s / sx_s[:, None]) / sx_s[None, :]
        del C_ss_s

        # H = W_s @ Xn_s: accumulated in chunks — avoids materialising full H_s.
        # h_chunk is ~51% nonzero (k=15 neighbours × 4.6% gene density), so
        # scipy sparse × sparse is slow; convert to dense and use BLAS instead.
        C_hh_s = np.zeros((n_nbr, n_nbr), dtype=fp_dtype)
        C_sh_s = np.zeros((n_self, n_nbr), dtype=fp_dtype)
        for i in range(0, n_s, chunk_size):
            j       = min(i + chunk_size, n_s)
            h_chunk = (W_s[i:j, :] @ Xn_s).toarray().astype(fp_dtype)  # dense (chunk × n_nbr)
            x_chunk = X_s[i:j].toarray().astype(fp_dtype)               # dense (chunk × n_self)
            C_hh_s += h_chunk.T @ h_chunk   # BLAS dgemm
            C_sh_s += x_chunk.T @ h_chunk   # BLAS dgemm

        C_hh_s -= n_s * np.outer(mu_n_s, mu_n_s)
        C_sh_s -= n_s * np.outer(mu_x_s, mu_n_s)
        C_hh   += (C_hh_s / sn_s[:, None]) / sn_s[None, :]
        C_sh   += (C_sh_s / sx_s[:, None]) / sn_s[None, :]
        del C_hh_s, C_sh_s

    # Lambda scaling
    C_ss *= scale_own ** 2
    C_hh *= scale_nbr ** 2
    C_sh *= scale_own * scale_nbr

    n_feat = n_self + n_nbr
    C = np.empty((n_feat, n_feat), dtype=fp_dtype)
    C[:n_self, :n_self] = C_ss
    C[:n_self, n_self:] = C_sh
    C[n_self:, :n_self] = C_sh.T
    C[n_self:, n_self:] = C_hh
    return C


def _build_banksy_cov_sparse_zarr(input_zarr, n_genes, W,
                                   zscore, sample_slices,
                                   X_mean, X_std, nbr_mean, nbr_std,
                                   mu_self, std_self, mu_nbr, std_nbr,
                                   lambda_val, chunk_size, fp_dtype,
                                   gene_indices=None):
    """Like _build_banksy_cov_sparse but reads X one sample at a time from zarr.
    X is never fully in RAM — peak RSS bounded by largest single sample.
    """
    n_samp    = len(sample_slices)
    n_self    = len(gene_indices) if gene_indices is not None else n_genes
    n_nbr     = n_self
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))

    C_ss = np.zeros((n_self, n_self), dtype=fp_dtype)
    C_sh = np.zeros((n_self, n_nbr),  dtype=fp_dtype)
    C_hh = np.zeros((n_nbr,  n_nbr),  dtype=fp_dtype)

    for s, (start, end) in enumerate(sample_slices):
        n_s = end - start
        X_s = _load_csr_from_zarr(input_zarr, start, end, n_genes,
                                   gene_indices).astype(fp_dtype, copy=False)
        W_s = W[start:end, start:end].astype(fp_dtype, copy=False)
        print(f"  [gram_zarr {s+1}/{n_samp}] cells {start}:{end}", flush=True)

        if zscore == 'global':
            mu_x_s = X_mean.astype(fp_dtype)
            mu_n_s = nbr_mean.astype(fp_dtype)
            sx_s   = (X_std   + 1e-10).astype(fp_dtype)
            sn_s   = (nbr_std + 1e-10).astype(fp_dtype)
        else:
            mu_x_s = mu_self[s].astype(fp_dtype)
            mu_n_s = mu_nbr[s].astype(fp_dtype)
            sx_s   = (std_self[s] + 1e-10).astype(fp_dtype)
            sn_s   = (std_nbr[s]  + 1e-10).astype(fp_dtype)

        # Self block: XᵀX - n_s·μμᵀ (sparse, no densification)
        C_ss_s  = (X_s.T @ X_s).toarray()
        C_ss_s -= n_s * np.outer(mu_x_s, mu_x_s)
        C_ss   += (C_ss_s / sx_s[:, None]) / sx_s[None, :]
        del C_ss_s

        # H = W_s @ X_s: accumulated in row-chunks to bound peak RSS
        C_hh_s = np.zeros((n_nbr, n_nbr), dtype=fp_dtype)
        C_sh_s = np.zeros((n_self, n_nbr), dtype=fp_dtype)
        for i in range(0, n_s, chunk_size):
            j       = min(i + chunk_size, n_s)
            h_chunk = (W_s[i:j, :] @ X_s).toarray().astype(fp_dtype)
            x_chunk = X_s[i:j].toarray().astype(fp_dtype)
            C_hh_s += h_chunk.T @ h_chunk
            C_sh_s += x_chunk.T @ h_chunk

        C_hh_s -= n_s * np.outer(mu_n_s, mu_n_s)
        C_sh_s -= n_s * np.outer(mu_x_s, mu_n_s)
        C_hh   += (C_hh_s / sn_s[:, None]) / sn_s[None, :]
        C_sh   += (C_sh_s / sx_s[:, None]) / sn_s[None, :]
        del C_hh_s, C_sh_s, X_s, W_s

    C_ss *= scale_own ** 2
    C_hh *= scale_nbr ** 2
    C_sh *= scale_own * scale_nbr

    n_feat = n_self + n_nbr
    C = np.empty((n_feat, n_feat), dtype=fp_dtype)
    C[:n_self, :n_self] = C_ss
    C[:n_self, n_self:] = C_sh
    C[n_self:, :n_self] = C_sh.T
    C[n_self:, n_self:] = C_hh
    return C


def _build_banksy_cov(X_csr_self, X_csr_nbr, W, sample_slices,
                            lambda_val, chunk_size, fp_dtype,
                            keep_locals=None, zscore='per_batch'):
    """In-memory CPU single-pass covariance; only valid for zscore='per_batch'.

    H pre-centered before GEMM (1 SpMV for mu_n) → no n*outer(mu,mu) subtraction
    and no sum_h/sum_sq_h accumulation. std_n read from diagonal of centered C_hh.
    C in float32 (Fortran-order for eigh); C_ss computed in fp64 scratch to avoid
    cancellation in X.T@X - n*outer(mu,mu); C_hh/C_sh safe in fp32 (pre-centered).
    Returns (C, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all) for recovery reuse.

    keep_locals : list of ndarray[int64] or None
        Parallel to sample_slices. Element s holds the LOCAL row indices of
        the cells to keep in sample s. W's rows are sliced to those cells
        while ALL of its columns are kept, so H0 = W_s[keep_s] @ Xn_s still
        includes the expression of filtered-out physical neighbours and
        every row of W still sums to 1. Cutting the columns instead would
        drop those neighbours and leave boundary cells with row sums < 1.
        Every statistic divides by len(keep_s), not by the full sample size.
    """
    n_self       = X_csr_self.shape[1]
    n_nbr        = X_csr_nbr.shape[1]
    n_samp       = len(sample_slices)
    n_feat       = n_self + n_nbr
    scale_own    = float(np.sqrt(1.0 - lambda_val))
    scale_nbr    = float(np.sqrt(lambda_val))
    _nbr_is_self = (X_csr_nbr is X_csr_self)

    # Final C in float32, Fortran-order (zero copy for eigh + symm; fp32 safe after pre-centering)
    C    = np.zeros((n_feat, n_feat), dtype=np.float32, order='F')
    C_ss = C[:n_self, :n_self]
    C_sh = C[:n_self, n_self:]
    C_hh = C[n_self:, n_self:]

    # Cache per-sample stats for recovery (4 × n_samp × g × 8 B ≈ trivial)
    n_keep_all  = np.empty(n_samp, dtype=np.int64)
    _is_global  = (zscore == 'global')
    if _is_global:
        # Unscaled centered scatters in float64; merged after the loop (Chan).
        G_ss = np.zeros((n_self, n_self), dtype=np.float64)
        G_sh = np.zeros((n_self, n_nbr),  dtype=np.float64)
        G_hh = np.zeros((n_nbr,  n_nbr),  dtype=np.float64)
    mu_self_all = np.empty((n_samp, n_self), dtype=np.float64)
    sx_self_all = np.empty((n_samp, n_self), dtype=np.float64)
    mu_nbr_all  = np.empty((n_samp, n_nbr),  dtype=np.float64)
    sn_nbr_all  = np.empty((n_samp, n_nbr),  dtype=np.float64)

    for s, (start, end) in enumerate(sample_slices):
        n_s      = end - start
        keep_s   = None if keep_locals is None else keep_locals[s]
        n_keep   = n_s if keep_s is None else len(keep_s)
        n_keep_all[s] = n_keep
        X_s      = _csr_row_view(X_csr_self, start, end).astype(fp_dtype, copy=False)
        Xn_s     = (X_s if _nbr_is_self
                    else _csr_row_view(X_csr_nbr, start, end).astype(fp_dtype, copy=False))
        W_s      = W[start:end, start:end].astype(fp_dtype, copy=False)
        # ROWS ONLY: Xn_s stays at the full sample so filtered-out
        # neighbours keep contributing to H0. W_keep is (n_keep, n_s).
        X_self_s = X_s if keep_s is None else X_s[keep_s]
        W_keep   = W_s if keep_s is None else W_s[keep_s]
        print(f"  [gram {s+1}/{n_samp}] cells {start}:{end}"
              + ("" if keep_s is None else f"  (keep={n_keep}/{n_s})"),
              flush=True)

        # Self block: mu in fp64, gram cast to fp64 before subtraction (precision)
        mu_x_s  = np.asarray(X_self_s.sum(axis=0)).ravel().astype(np.float64) / n_keep
        C_ss_s  = (X_self_s.T @ X_self_s).toarray().astype(np.float64)
        C_ss_s -= n_keep * np.outer(mu_x_s, mu_x_s)
        if _is_global:
            G_ss   += C_ss_s
            sx_s    = np.ones(n_self, dtype=np.float64)   # overwritten below
            del C_ss_s
        else:
            std_x_s = np.sqrt(np.maximum(np.diag(C_ss_s) / n_keep, 0.0))
            std_x_s[std_x_s == 0] = 1.0
            sx_s    = std_x_s + 1e-10
            C_ss_s_f64 = (C_ss_s / sx_s[:, None]) / sx_s[None, :]
            C_ss   += C_ss_s_f64.astype(np.float32)
            del C_ss_s, C_ss_s_f64

        # Neighbour mean via 1 SpMV — no chunk loop required for mu_n
        # w_col_sum has length n_s because W_keep keeps every column; the
        # identity mu_n = (W_keep^T 1)^T Xn_s / n_keep stays exact.
        w_col_sum = np.asarray(W_keep.sum(axis=0)).ravel().astype(np.float64)
        mu_n_s    = np.asarray(Xn_s.T.dot(w_col_sum)).ravel() / n_keep
        mu_n_fp   = mu_n_s.astype(fp_dtype)

        # Chunk loop: pre-center H → no sum_h / sum_sq_h accumulation
        C_hh_s = np.zeros((n_nbr, n_nbr), dtype=fp_dtype)
        C_sh_s = np.zeros((n_self, n_nbr), dtype=fp_dtype)
        for i in range(0, n_keep, chunk_size):
            j       = min(i + chunk_size, n_keep)
            h_chunk = (W_keep[i:j, :] @ Xn_s).toarray().astype(fp_dtype)
            h_chunk -= mu_n_fp               # pre-center; outer product has no cancellation
            x_chunk  = X_self_s[i:j].toarray().astype(fp_dtype)
            C_hh_s  += h_chunk.T @ h_chunk
            C_sh_s  += x_chunk.T @ h_chunk

        if _is_global:
            G_hh += C_hh_s.astype(np.float64)
            G_sh += C_sh_s.astype(np.float64)
            sn_s  = np.ones(n_nbr, dtype=np.float64)       # overwritten below
        else:
            std_n_s = np.sqrt(np.maximum(np.diag(C_hh_s).astype(np.float64) / n_keep, 0.0))
            std_n_s[std_n_s == 0] = 1.0
            sn_s    = std_n_s + 1e-10

            sn_fp = sn_s.astype(np.float32)
            sx_fp = sx_s.astype(np.float32)
            C_hh += (C_hh_s / sn_fp[:, None]) / sn_fp[None, :]
            C_sh += (C_sh_s / sx_fp[:, None]) / sn_fp[None, :]
        del C_hh_s, C_sh_s

        mu_self_all[s] = mu_x_s
        sx_self_all[s] = sx_s
        mu_nbr_all[s]  = mu_n_s
        sn_nbr_all[s]  = sn_s

    if _is_global:
        mu_x_g, dx, w_s, n_total = _chan_global_means(mu_self_all, n_keep_all)
        mu_n_g, dn, _,   _       = _chan_global_means(mu_nbr_all,  n_keep_all)
        G_ss += (w_s[:, None] * dx).T @ dx
        G_sh += (w_s[:, None] * dx).T @ dn
        G_hh += (w_s[:, None] * dn).T @ dn
        sx_g = _std_from_scatter(np.diag(G_ss), n_total)
        sn_g = _std_from_scatter(np.diag(G_hh), n_total)
        C_ss += ((G_ss / sx_g[:, None]) / sx_g[None, :]).astype(np.float32)
        C_sh += ((G_sh / sx_g[:, None]) / sn_g[None, :]).astype(np.float32)
        C_hh += ((G_hh / sn_g[:, None]) / sn_g[None, :]).astype(np.float32)
        del G_ss, G_sh, G_hh
        mu_self_all[:] = mu_x_g; sx_self_all[:] = sx_g
        mu_nbr_all[:]  = mu_n_g; sn_nbr_all[:]  = sn_g

    C_ss *= scale_own ** 2
    C_hh *= scale_nbr ** 2
    C_sh *= scale_own * scale_nbr
    C[n_self:, :n_self] = C[:n_self, n_self:].T   # fill symmetric lower-left

    return C, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all


def _build_banksy_cov_zarr(input_zarr, n_genes, W, sample_slices,
                                   lambda_val, chunk_size, fp_dtype,
                                   gene_indices=None, keep_locals=None,
                                   self_rel=None, nbr_rel=None,
                                   zscore='per_batch'):
    """Zarr CPU single-pass covariance; only valid for zscore='per_batch'.

    H pre-centered before GEMM (1 SpMV for mu_n) → no n*outer(mu,mu) subtraction
    and no sum_h/sum_sq_h accumulation. std_n read from diagonal of centered C_hh.
    C in float32 (Fortran-order for eigh); C_ss computed in fp64 scratch to avoid
    cancellation in X.T@X - n*outer(mu,mu); C_hh/C_sh safe in fp32 (pre-centered).
    Returns (C, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all) for recovery reuse.

    keep_locals : list of ndarray[int64] or None
        Parallel to sample_slices. Element s holds the LOCAL row indices of
        the cells to keep in sample s. W's rows are sliced to those cells
        while ALL of its columns are kept, so H0 = W_s[keep_s] @ X_s still
        includes the expression of filtered-out physical neighbours and
        every row of W still sums to 1. Statistics divide by len(keep_s).
    """
    n_samp    = len(sample_slices)
    # self_rel / nbr_rel are column positions INSIDE the loaded X_s, so one
    # load per sample still serves both blocks at different widths.
    n_load    = len(gene_indices) if gene_indices is not None else n_genes
    n_self    = len(self_rel) if self_rel is not None else n_load
    n_nbr     = len(nbr_rel)  if nbr_rel  is not None else n_load
    n_feat    = n_self + n_nbr
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))

    # Final C in float32, Fortran-order (zero copy for eigh + symm; fp32 safe after pre-centering)
    C    = np.zeros((n_feat, n_feat), dtype=np.float32, order='F')
    C_ss = C[:n_self, :n_self]
    C_sh = C[:n_self, n_self:]
    C_hh = C[n_self:, n_self:]

    # Cache per-sample stats for recovery
    mu_self_all = np.empty((n_samp, n_self), dtype=np.float64)
    sx_self_all = np.empty((n_samp, n_self), dtype=np.float64)
    mu_nbr_all  = np.empty((n_samp, n_nbr),  dtype=np.float64)
    sn_nbr_all  = np.empty((n_samp, n_nbr),  dtype=np.float64)
    n_keep_all  = np.empty(n_samp, dtype=np.int64)
    _is_global  = (zscore == 'global')
    # Global mode accumulates UNSCALED centered scatters in float64 and
    # merges them after the loop (Chan). float64 because the entries are
    # ~n*cov rather than ~n, so float32 would lose low bits across samples.
    if _is_global:
        G_ss = np.zeros((n_self, n_self), dtype=np.float64)
        G_sh = np.zeros((n_self, n_nbr),  dtype=np.float64)
        G_hh = np.zeros((n_nbr,  n_nbr),  dtype=np.float64)

    for s, (start, end) in enumerate(sample_slices):
        n_s    = end - start
        keep_s = None if keep_locals is None else keep_locals[s]
        n_keep = n_s if keep_s is None else len(keep_s)
        n_keep_all[s] = n_keep
        X_s = _load_csr_from_zarr(input_zarr, start, end, n_genes,
                                   gene_indices).astype(fp_dtype, copy=False)
        W_s = W[start:end, start:end].astype(fp_dtype, copy=False)
        # ROWS ONLY: X_s stays full so filtered-out neighbours still feed H0.
        X_self_s = X_s if keep_s is None else X_s[keep_s]
        if self_rel is not None:
            X_self_s = X_self_s[:, self_rel]
        # Xn_s drives the neighbour block; unchanged when nbr_rel is None,
        # which is the --n_hvg_self case (genes_nbr=None -> full panel).
        Xn_s     = X_s if nbr_rel is None else X_s[:, nbr_rel]
        W_keep   = W_s if keep_s is None else W_s[keep_s]
        print(f"  [gram_zarr {s+1}/{n_samp}] cells {start}:{end}"
              + ("" if keep_s is None else f"  (keep={n_keep}/{n_s})"),
              flush=True)

        # Self block: mu in fp64, gram cast to fp64 before subtraction (precision)
        mu_x_s  = np.asarray(X_self_s.sum(axis=0)).ravel().astype(np.float64) / n_keep
        C_ss_s  = (X_self_s.T @ X_self_s).toarray().astype(np.float64)
        C_ss_s -= n_keep * np.outer(mu_x_s, mu_x_s)
        if _is_global:
            G_ss   += C_ss_s
            sx_s    = np.ones(n_self, dtype=np.float64)   # overwritten below
            del C_ss_s
        else:
            std_x_s = np.sqrt(np.maximum(np.diag(C_ss_s) / n_keep, 0.0))
            std_x_s[std_x_s == 0] = 1.0
            sx_s    = std_x_s + 1e-10
            # C_ss: fp64 scratch for precision (X.T@X - n*outer(mu,mu) is
            # cancellation-prone)
            C_ss_s_f64 = (C_ss_s / sx_s[:, None]) / sx_s[None, :]
            C_ss   += C_ss_s_f64.astype(np.float32)
            del C_ss_s, C_ss_s_f64

        # Neighbour mean via 1 SpMV — no chunk loop required for mu_n
        w_col_sum = np.asarray(W_keep.sum(axis=0)).ravel().astype(np.float64)
        mu_n_s    = np.asarray(Xn_s.T.dot(w_col_sum)).ravel() / n_keep
        mu_n_fp   = mu_n_s.astype(fp_dtype)

        # Chunk loop: pre-center H → no sum_h / sum_sq_h accumulation
        C_hh_s = np.zeros((n_nbr, n_nbr), dtype=fp_dtype)
        C_sh_s = np.zeros((n_self, n_nbr), dtype=fp_dtype)
        for i in range(0, n_keep, chunk_size):
            j       = min(i + chunk_size, n_keep)
            h_chunk = (W_keep[i:j, :] @ Xn_s).toarray().astype(fp_dtype)
            h_chunk -= mu_n_fp               # pre-center; outer product has no cancellation
            x_chunk  = X_self_s[i:j].toarray().astype(fp_dtype)
            C_hh_s  += h_chunk.T @ h_chunk
            C_sh_s  += x_chunk.T @ h_chunk

        if _is_global:
            G_hh += C_hh_s.astype(np.float64)
            G_sh += C_sh_s.astype(np.float64)
            sn_s  = np.ones(n_nbr, dtype=np.float64)       # overwritten below
        else:
            # std_n from diagonal of centered C_hh (exact, no cancellation)
            std_n_s = np.sqrt(np.maximum(np.diag(C_hh_s).astype(np.float64) / n_keep, 0.0))
            std_n_s[std_n_s == 0] = 1.0
            sn_s    = std_n_s + 1e-10

            # C_hh/C_sh: safe in fp32 (pre-centered); cast to fp32 to avoid upcast
            sn_fp = sn_s.astype(np.float32)
            sx_fp = sx_s.astype(np.float32)
            C_hh += (C_hh_s / sn_fp[:, None]) / sn_fp[None, :]
            C_sh += (C_sh_s / sx_fp[:, None]) / sn_fp[None, :]
        del C_hh_s, C_sh_s, X_s, W_s, X_self_s, Xn_s, W_keep

        mu_self_all[s] = mu_x_s
        sx_self_all[s] = sx_s
        mu_nbr_all[s]  = mu_n_s
        sn_nbr_all[s]  = sn_s

    if _is_global:
        # Chan merge: add the between-sample term, then z-score ONCE with the
        # global stds and broadcast those stats so every recovery loop works
        # unchanged.
        mu_x_g, dx, w_s, n_total = _chan_global_means(mu_self_all, n_keep_all)
        mu_n_g, dn, _,   _       = _chan_global_means(mu_nbr_all,  n_keep_all)
        G_ss += (w_s[:, None] * dx).T @ dx
        G_sh += (w_s[:, None] * dx).T @ dn
        G_hh += (w_s[:, None] * dn).T @ dn
        sx_g = _std_from_scatter(np.diag(G_ss), n_total)
        sn_g = _std_from_scatter(np.diag(G_hh), n_total)
        C_ss += ((G_ss / sx_g[:, None]) / sx_g[None, :]).astype(np.float32)
        C_sh += ((G_sh / sx_g[:, None]) / sn_g[None, :]).astype(np.float32)
        C_hh += ((G_hh / sn_g[:, None]) / sn_g[None, :]).astype(np.float32)
        del G_ss, G_sh, G_hh
        mu_self_all[:] = mu_x_g; sx_self_all[:] = sx_g
        mu_nbr_all[:]  = mu_n_g; sn_nbr_all[:]  = sn_g

    C_ss *= scale_own ** 2
    C_hh *= scale_nbr ** 2
    C_sh *= scale_own * scale_nbr
    C[n_self:, :n_self] = C[:n_self, n_self:].T   # fill symmetric lower-left

    return C, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all


def _pca_gram_cpu_legacy_asym(X_csr_self, X_csr_nbr, W, lambda_val,
                              X_mean, X_std, nbr_mean, nbr_std, n_comps,
                              zscore, sample_slices,
                              mu_self, std_self, mu_nbr, std_nbr,
                              chunk_size=50_000, fp_dtype=np.float64,
                              input_zarr=None, n_genes=None, gene_indices=None):
    """BANKSY PCA via explicit sparse covariance + eigh.

    Builds B.T @ B ∈ R^{2g × 2g} using the sparse identity ZᵀZ = D⁻¹(XᵀX−nμμᵀ)D⁻¹.
    X is never densified; H = W@X is streamed in cell-chunks.
    When input_zarr is set, X is never loaded into RAM — read per sample from zarr.
    Embeddings recovered via rmatvec (in-memory) or vectorised per-sample zarr reads.
    """
    from scipy.linalg import eigh
    _zarr_mode = input_zarr is not None
    if _zarr_mode:
        n_self = len(gene_indices) if gene_indices is not None else n_genes
        n_nbr  = n_self
        n_cells = sample_slices[-1][1]
    else:
        n_cells   = X_csr_self.shape[0]
        n_self    = X_csr_self.shape[1]
        n_nbr     = X_csr_nbr.shape[1]
    n_feat    = n_self + n_nbr
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))

    print(f"\n  Building BANKSY covariance ({n_feat}×{n_feat}) via sparse XᵀX ...",
          flush=True)
    _mon_cov = MemMonitor(interval=0.5).start()
    if _zarr_mode:
        C = _build_banksy_cov_sparse_zarr(
            input_zarr, n_genes, W, zscore, sample_slices,
            X_mean, X_std, nbr_mean, nbr_std,
            mu_self, std_self, mu_nbr, std_nbr,
            lambda_val, chunk_size, fp_dtype, gene_indices=gene_indices,
        )
    else:
        C = _build_banksy_cov_sparse(
            X_csr_self, X_csr_nbr, W, zscore, sample_slices,
            X_mean, X_std, nbr_mean, nbr_std,
            mu_self, std_self, mu_nbr, std_nbr,
            lambda_val, chunk_size, fp_dtype,
        )
    _mon_cov.stop()
    print(f"  Cov built.  peak_rss={_mon_cov.peak_rss:.2f} GB", flush=True)

    print(f"  eigh (LAPACK) k={n_comps} on ({n_feat}×{n_feat}) ...", flush=True)
    _mon_eig = MemMonitor(interval=0.5).start()
    eigenvalues, U_feat = eigh(C, subset_by_index=[n_feat - n_comps, n_feat - 1],
                               driver='evr', overwrite_a=True)
    _mon_eig.stop()
    del C
    print(f"  eigh done.  peak_rss={_mon_eig.peak_rss:.2f} GB", flush=True)

    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues, U_feat = eigenvalues[idx], U_feat[:, idx]

    # Recovery: embeddings = B @ U_feat  (B is n_cells × n_feat)
    if _zarr_mode:
        # Vectorised per-sample zarr read: load X_s once, compute all n_comps together.
        # n_samples zarr reads total (vs n_comps × n_samples for separate rmatvec calls).
        U1 = (U_feat[:n_self, :] * scale_own).astype(fp_dtype)  # n_self × n_comps
        U2 = (U_feat[n_self:, :] * scale_nbr).astype(fp_dtype)  # n_nbr  × n_comps
        if zscore == 'global':
            sx_g      = (X_std   + 1e-10).astype(fp_dtype)
            sn_g      = (nbr_std + 1e-10).astype(fp_dtype)
            U1s_g     = U1 / sx_g[:, None]
            U2s_g     = U2 / sn_g[:, None]
            mu_x_U1s  = X_mean.astype(fp_dtype) @ U1s_g    # (n_comps,)
            mu_n_U2s  = nbr_mean.astype(fp_dtype) @ U2s_g  # (n_comps,)
        print(f"  Recovery (zarr, vectorised): {len(sample_slices)} samples ...", flush=True)
        embeddings = np.zeros((n_cells, n_comps), dtype=fp_dtype)
        for s, (start, end) in enumerate(sample_slices):
            X_s = _load_csr_from_zarr(input_zarr, start, end, n_genes,
                                      gene_indices).astype(fp_dtype, copy=False)
            W_s = W[start:end, start:end].astype(fp_dtype, copy=False)
            if zscore == 'per_batch':
                sx      = (std_self[s] + 1e-10).astype(fp_dtype)
                sn      = (std_nbr[s]  + 1e-10).astype(fp_dtype)
                U1s     = U1 / sx[:, None]
                U2s     = U2 / sn[:, None]
                mu_x_U1s = mu_self[s].astype(fp_dtype) @ U1s
                mu_n_U2s = mu_nbr[s].astype(fp_dtype)  @ U2s
            else:
                U1s = U1s_g
                U2s = U2s_g
            embeddings[start:end, :] = (
                X_s @ U1s - mu_x_U1s
                + W_s @ (X_s @ U2s) - mu_n_U2s
            )
            del X_s, W_s
    else:
        # In-memory path: one rmatvec call per PC (same as bbt_arpack).
        _nbr_is_self = (X_csr_nbr is X_csr_self)
        if zscore == 'global':
            sx         = (X_std    + 1e-10).astype(fp_dtype)
            sn         = (nbr_std  + 1e-10).astype(fp_dtype)
            mu_over_sx = (X_mean   / sx).astype(fp_dtype)
            mu_over_sn = (nbr_mean / sn).astype(fp_dtype)
            X_fp       = X_csr_self.astype(fp_dtype, copy=False)
            Xn_fp      = X_csr_nbr.astype(fp_dtype, copy=False)
            W_fp       = W.astype(fp_dtype, copy=False)

            def rmatvec(u):
                u  = np.asarray(u, dtype=fp_dtype).ravel()
                u1 = u[:n_self] * scale_own
                u2 = u[n_self:] * scale_nbr
                return (X_fp @ (u1 / sx) - float(mu_over_sx @ u1)
                        + W_fp @ (Xn_fp @ (u2 / sn)) - float(mu_over_sn @ u2))
        else:
            X_self_blocks = [_csr_row_view(X_csr_self, s, e).astype(fp_dtype, copy=False)
                             for s, e in sample_slices]
            X_nbr_blocks  = (X_self_blocks if _nbr_is_self
                             else [_csr_row_view(X_csr_nbr, s, e).astype(fp_dtype, copy=False)
                                   for s, e in sample_slices])
            W_blocks  = [W[s:e, s:e].astype(fp_dtype, copy=False) for s, e in sample_slices]
            sx_blocks = [(std_self[s] + 1e-10).astype(fp_dtype) for s in range(len(sample_slices))]
            sn_blocks = [(std_nbr[s]  + 1e-10).astype(fp_dtype) for s in range(len(sample_slices))]
            mu_sf     = [mu_self[s].astype(fp_dtype) for s in range(len(sample_slices))]
            mu_nf     = [mu_nbr[s].astype(fp_dtype)  for s in range(len(sample_slices))]

            def rmatvec(u):
                u   = np.asarray(u, dtype=fp_dtype).ravel()
                u1  = u[:n_self] * scale_own
                u2  = u[n_self:] * scale_nbr
                res = np.zeros(n_cells, dtype=fp_dtype)
                for s, (start, end) in enumerate(sample_slices):
                    u1s = u1 / sx_blocks[s]
                    u2s = u2 / sn_blocks[s]
                    res[start:end] += X_self_blocks[s] @ u1s - np.dot(mu_sf[s], u1s)
                    res[start:end] += (W_blocks[s] @ (X_nbr_blocks[s] @ u2s)
                                       - np.dot(mu_nf[s], u2s))
                return res

        print(f"  Recovery: {n_comps} rmatvec calls ...", flush=True)
        embeddings = np.column_stack([rmatvec(U_feat[:, i]) for i in range(n_comps)])

    ev        = eigenvalues / n_cells
    total_var = n_self * (1.0 - lambda_val) + n_nbr * lambda_val
    evr       = ev / total_var
    return embeddings, ev, evr


# ---------------------------------------------------------------------------
# Solver: gram_cpu
# ---------------------------------------------------------------------------

def _build_banksy_cov_cpu_agf(X_or_zarr, n_genes, W, W_agf, sample_slices,
                                     lambda_val, chunk_size, fp_dtype,
                                     gene_indices=None, zarr_mode=False,
                                     keep_locals=None, X_nbr_inmem=None,
                                     self_rel=None, nbr_rel=None,
                                     zscore='per_batch'):
    """CPU 1-pass covariance for M=1 AGF (3-block: X, H0, |H1|).

    Uses first-chunk shift trick for |H1| so the full pass is strictly 1-pass.
    Returns 7-tuple: (C, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all,
                      mu_agf_all, sa_agf_all).

    keep_locals : list of ndarray[int64] or None
        Parallel to sample_slices. W0 and W1 have their ROWS sliced to the
        kept cells while ALL columns are kept, so H0 and |H1| still include
        filtered-out physical neighbours. Statistics divide by len(keep_s).
    """
    n_samp = len(sample_slices)
    if zarr_mode:
        n_load  = len(gene_indices) if gene_indices is not None else n_genes
        n_cells = sample_slices[-1][1]
    else:
        n_load  = X_or_zarr.shape[1]
        n_cells = X_or_zarr.shape[0]
    # Asymmetric widths. In-memory mode takes the neighbour matrix directly
    # via X_nbr_inmem; zarr mode slices the single loaded X_s by nbr_rel.
    n_self = len(self_rel) if self_rel is not None else n_load
    if X_nbr_inmem is not None:
        n_nbr = X_nbr_inmem.shape[1]
    else:
        n_nbr = len(nbr_rel) if nbr_rel is not None else n_load
    n_agf  = n_nbr          # AGF is a neighbour feature, so it spans genes_nbr
    n_feat = n_self + n_nbr + n_agf

    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_h0  = float(np.sqrt((2.0 / 3.0) * lambda_val))
    scale_a   = float(np.sqrt((1.0 / 3.0) * lambda_val))

    C = np.zeros((n_feat, n_feat), dtype=np.float32, order='F')

    mu_self_all = np.empty((n_samp, n_self), dtype=np.float64)
    n_keep_all  = np.empty(n_samp, dtype=np.int64)
    _is_global  = (zscore == 'global')
    if _is_global:
        # Unscaled centered scatters, merged after the loop (Chan).
        G = {'ss': np.zeros((n_self, n_self), dtype=np.float64),
             'sh': np.zeros((n_self, n_nbr),  dtype=np.float64),
             'hh': np.zeros((n_nbr,  n_nbr),  dtype=np.float64),
             'sa': np.zeros((n_self, n_agf),  dtype=np.float64),
             'ha': np.zeros((n_nbr,  n_agf),  dtype=np.float64),
             'aa': np.zeros((n_agf,  n_agf),  dtype=np.float64)}
    sx_self_all = np.empty((n_samp, n_self), dtype=np.float64)
    mu_nbr_all  = np.empty((n_samp, n_nbr),  dtype=np.float64)
    sn_nbr_all  = np.empty((n_samp, n_nbr),  dtype=np.float64)
    mu_agf_all  = np.empty((n_samp, n_agf),  dtype=np.float64)
    sa_agf_all  = np.empty((n_samp, n_agf),  dtype=np.float64)

    for s, (start, end) in enumerate(sample_slices):
        n_s    = end - start
        keep_s = None if keep_locals is None else keep_locals[s]
        n_keep = n_s if keep_s is None else len(keep_s)
        n_keep_all[s] = n_keep
        if zarr_mode:
            X_s = _load_csr_from_zarr(X_or_zarr, start, end, n_genes,
                                      gene_indices).astype(fp_dtype, copy=False)
        else:
            X_s = _csr_row_view(X_or_zarr, start, end).astype(fp_dtype, copy=False)

        W0_s     = W[start:end, start:end].astype(fp_dtype, copy=False)
        W1_s_cpu = _csr_diag_block(W_agf, start, end)
        # ROWS ONLY on both graphs; Xn_s stays full on the right of the SpMM
        X_self_s = X_s if keep_s is None else X_s[keep_s]
        if self_rel is not None:
            X_self_s = X_self_s[:, self_rel]
        if X_nbr_inmem is not None:
            Xn_s = _csr_row_view(X_nbr_inmem, start, end).astype(fp_dtype,
                                                                copy=False)
        elif nbr_rel is not None:
            Xn_s = X_s[:, nbr_rel]
        else:
            Xn_s = X_s
        W0_keep  = W0_s if keep_s is None else W0_s[keep_s]
        if keep_s is not None:
            W1_s_cpu = W1_s_cpu[keep_s]
        W1_re, W1_im = _split_w1_cpu(W1_s_cpu)
        print(f"  [gram_cpu AGF {s+1}/{n_samp}] cells {start}:{end}"
              + ("" if keep_s is None else f"  (keep={n_keep}/{n_s})"), flush=True)

        # Self block: mu/std in fp64
        mu_x_s  = np.asarray(X_self_s.sum(axis=0)).ravel().astype(np.float64) / n_keep
        C_ss_s  = (X_self_s.T @ X_self_s).toarray().astype(np.float64)
        C_ss_s -= n_keep * np.outer(mu_x_s, mu_x_s)
        if _is_global:
            G['ss'] += C_ss_s
            sx_s     = np.ones(n_self, dtype=np.float64)   # overwritten below
        else:
            std_x_s = np.sqrt(np.maximum(np.diag(C_ss_s) / n_keep, 0.0))
            std_x_s[std_x_s == 0] = 1.0
            sx_s    = std_x_s + 1e-10
            C[:n_self, :n_self] += ((C_ss_s / sx_s[:, None]) / sx_s[None, :]).astype(np.float32)
        del C_ss_s

        # H0 mean via 1 SpMV
        w_col_sum = np.asarray(W0_keep.sum(axis=0)).ravel().astype(np.float64)
        mu_n_s    = np.asarray(Xn_s.T.dot(w_col_sum)).ravel() / n_keep
        mu_n_fp   = mu_n_s.astype(fp_dtype)

        # Accumulators in float64 for numerical accuracy (n_genes×n_genes, tiny);
        # per-chunk dense matrices stay fp_dtype (float32) — no memory impact.
        C_hh_s = np.zeros((n_nbr, n_nbr), dtype=np.float64)
        C_sh_s = np.zeros((n_self, n_nbr), dtype=np.float64)
        C_aa_s = np.zeros((n_agf, n_agf),  dtype=np.float64)
        C_sa_s = np.zeros((n_self, n_agf), dtype=np.float64)
        C_ha_s = np.zeros((n_nbr, n_agf),  dtype=np.float64)
        a0     = None
        sum_da = np.zeros(n_agf, dtype=np.float64)

        for i in range(0, n_keep, chunk_size):
            j        = min(i + chunk_size, n_keep)
            h0_chunk = (W0_keep[i:j, :] @ Xn_s).toarray().astype(fp_dtype)
            h0_chunk -= mu_n_fp
            x_chunk  = X_self_s[i:j].toarray().astype(fp_dtype)
            h1_re    = (W1_re[i:j, :] @ Xn_s).toarray().astype(fp_dtype)
            h1_im    = (W1_im[i:j, :] @ Xn_s).toarray().astype(fp_dtype)
            a_chunk  = np.hypot(h1_re, h1_im, out=h1_re); del h1_im
            if a0 is None:
                a0 = a_chunk.mean(axis=0).astype(np.float64)
            a_chunk -= a0.astype(fp_dtype)
            sum_da  += a_chunk.sum(axis=0).astype(np.float64)
            C_hh_s  += h0_chunk.T @ h0_chunk   # float32 product upcasts into float64
            C_sh_s  += x_chunk.T  @ h0_chunk
            C_aa_s  += a_chunk.T  @ a_chunk
            C_sa_s  += x_chunk.T  @ a_chunk
            C_ha_s  += h0_chunk.T @ a_chunk
            del h0_chunk, x_chunk, a_chunk

        if a0 is None:
            a0 = np.zeros(n_agf, dtype=np.float64)
        delta_a = sum_da / n_keep       # float64
        mu_a_s  = a0 + delta_a
        C_aa_s -= n_keep * np.outer(delta_a, delta_a)
        C_sa_s -= n_keep * np.outer(mu_x_s, delta_a)   # mu_x_s already float64

        if _is_global:
            G['hh'] += C_hh_s; G['sh'] += C_sh_s
            G['aa'] += C_aa_s; G['sa'] += C_sa_s; G['ha'] += C_ha_s
            sn_s = np.ones(n_nbr, dtype=np.float64)        # overwritten below
            sa_s = np.ones(n_agf, dtype=np.float64)
        else:
            std_n_s = np.sqrt(np.maximum(np.diag(C_hh_s) / n_keep, 0.0))
            std_n_s[std_n_s == 0] = 1.0
            sn_s    = std_n_s + 1e-10

            std_a_s = np.sqrt(np.maximum(np.diag(C_aa_s) / n_keep, 0.0))
            std_a_s[std_a_s == 0] = 1.0
            sa_s    = std_a_s + 1e-10

            C[n_self:n_self+n_nbr, n_self:n_self+n_nbr] += ((C_hh_s / sn_s[:, None]) / sn_s[None, :]).astype(np.float32)
            C[:n_self, n_self:n_self+n_nbr]              += ((C_sh_s / sx_s[:, None]) / sn_s[None, :]).astype(np.float32)
            C[n_self+n_nbr:, n_self+n_nbr:]              += ((C_aa_s / sa_s[:, None]) / sa_s[None, :]).astype(np.float32)
            C[:n_self, n_self+n_nbr:]                    += ((C_sa_s / sx_s[:, None]) / sa_s[None, :]).astype(np.float32)
            C[n_self:n_self+n_nbr, n_self+n_nbr:]        += ((C_ha_s / sn_s[:, None]) / sa_s[None, :]).astype(np.float32)
        del C_hh_s, C_sh_s, C_aa_s, C_sa_s, C_ha_s, X_s, W0_s, W1_s_cpu
        del W1_re, W1_im, X_self_s, W0_keep

        mu_self_all[s] = mu_x_s
        sx_self_all[s] = sx_s
        mu_nbr_all[s]  = mu_n_s
        sn_nbr_all[s]  = sn_s
        mu_agf_all[s]  = mu_a_s
        sa_agf_all[s]  = sa_s

    if _is_global:
        mu_x_g, dx, w_s, n_total = _chan_global_means(mu_self_all, n_keep_all)
        mu_n_g, dn, _, _         = _chan_global_means(mu_nbr_all,  n_keep_all)
        mu_a_g, da, _, _         = _chan_global_means(mu_agf_all,  n_keep_all)
        wx, wn, wa = (w_s[:, None] * dx), (w_s[:, None] * dn), (w_s[:, None] * da)
        G['ss'] += wx.T @ dx; G['sh'] += wx.T @ dn; G['sa'] += wx.T @ da
        G['hh'] += wn.T @ dn; G['ha'] += wn.T @ da; G['aa'] += wa.T @ da
        sx_g = _std_from_scatter(np.diag(G['ss']), n_total)
        sn_g = _std_from_scatter(np.diag(G['hh']), n_total)
        sa_g = _std_from_scatter(np.diag(G['aa']), n_total)
        def _sc(M, r, c):
            return ((M / r[:, None]) / c[None, :]).astype(np.float32)
        C[:n_self, :n_self]                        += _sc(G['ss'], sx_g, sx_g)
        C[n_self:n_self+n_nbr, n_self:n_self+n_nbr] += _sc(G['hh'], sn_g, sn_g)
        C[n_self+n_nbr:, n_self+n_nbr:]             += _sc(G['aa'], sa_g, sa_g)
        C[:n_self, n_self:n_self+n_nbr]             += _sc(G['sh'], sx_g, sn_g)
        C[:n_self, n_self+n_nbr:]                   += _sc(G['sa'], sx_g, sa_g)
        C[n_self:n_self+n_nbr, n_self+n_nbr:]       += _sc(G['ha'], sn_g, sa_g)
        del G
        mu_self_all[:] = mu_x_g; sx_self_all[:] = sx_g
        mu_nbr_all[:]  = mu_n_g; sn_nbr_all[:]  = sn_g
        mu_agf_all[:]  = mu_a_g; sa_agf_all[:]  = sa_g

    C[:n_self, :n_self]                           *= scale_own ** 2
    C[n_self:n_self+n_nbr, n_self:n_self+n_nbr]  *= scale_h0  ** 2
    C[n_self+n_nbr:, n_self+n_nbr:]               *= scale_a   ** 2
    C[:n_self, n_self:n_self+n_nbr]               *= scale_own * scale_h0
    C[:n_self, n_self+n_nbr:]                     *= scale_own * scale_a
    C[n_self:n_self+n_nbr, n_self+n_nbr:]         *= scale_h0  * scale_a
    # mirror upper-right to lower-left
    C[n_self:n_self+n_nbr, :n_self]               = C[:n_self, n_self:n_self+n_nbr].T
    C[n_self+n_nbr:, :n_self]                     = C[:n_self, n_self+n_nbr:].T
    C[n_self+n_nbr:, n_self:n_self+n_nbr]         = C[n_self:n_self+n_nbr, n_self+n_nbr:].T

    return C, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all, mu_agf_all, sa_agf_all


def _pca_gram_cpu_asym(X_csr_self, X_csr_nbr, W, lambda_val,
                                    n_comps, sample_slices,
                                    chunk_size=50_000, fp_dtype=np.float64,
                                    input_zarr=None, n_genes=None, gene_indices=None,
                                    W_agf=None, subset_idx=None,
                                    self_rel=None, nbr_rel=None,
                                    zscore='per_batch'):
    """BANKSY PCA via single-pass sparse covariance + eigh (CPU).

    Fuses per-sample stats computation and covariance accumulation into one loop
    per sample, eliminating the separate zarr/memory stats pass.
    Only supports zscore='per_batch'. Recovery step identical to gram_cpu.
    When W_agf is not None, adds the M=1 AGF block (3g features total).

    subset_idx : ndarray[int64] or None
        Strictly increasing FULL-object row indices to keep. W stays
        full-shape; per sample its ROWS are sliced and all COLUMNS kept, so
        filtered-out neighbours still contribute to H0. Covariance,
        eigenvalues, total_var and EVR use len(subset_idx); embeddings come
        back as (len(subset_idx), n_comps) aligned to subset_idx.
    """
    from scipy.linalg import eigh
    # Samples with no kept cells drop out here, so every loop below runs
    # over active_slices and writes into its own sub_slices window.
    active_slices, keep_locals, sub_slices, n_cells_out = \
        _partition_subset_by_sample(sample_slices, subset_idx)
    sample_slices = active_slices
    _zarr_mode = input_zarr is not None
    if _zarr_mode:
        n_load  = len(gene_indices) if gene_indices is not None else n_genes
        n_self  = len(self_rel) if self_rel is not None else n_load
        n_nbr   = len(nbr_rel)  if nbr_rel  is not None else n_load
        n_cells = sample_slices[-1][1]
    else:
        n_cells = X_csr_self.shape[0]
        n_self  = X_csr_self.shape[1]
        n_nbr   = X_csr_nbr.shape[1]
    n_agf  = n_nbr if W_agf is not None else 0   # AGF spans genes_nbr
    n_feat = n_self + n_nbr + n_agf
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))
    if W_agf is not None:
        scale_h0 = float(np.sqrt((2.0 / 3.0) * lambda_val))
        scale_a  = float(np.sqrt((1.0 / 3.0) * lambda_val))

    print(f"\n  Building BANKSY covariance ({n_feat}×{n_feat}) 1-pass ...", flush=True)
    _mon_cov = MemMonitor(interval=0.5).start()

    if W_agf is not None:
        # AGF path: build 3g x 3g covariance
        C, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all, mu_agf_all, sa_agf_all = \
            _build_banksy_cov_cpu_agf(
                input_zarr if _zarr_mode else X_csr_self,
                n_genes, W, W_agf, sample_slices,
                lambda_val, chunk_size, fp_dtype,
                gene_indices=gene_indices, zarr_mode=_zarr_mode,
                keep_locals=keep_locals,
                X_nbr_inmem=(None if _zarr_mode or X_csr_nbr is X_csr_self
                             else X_csr_nbr),
                self_rel=self_rel, nbr_rel=nbr_rel, zscore=zscore,
            )
    elif _zarr_mode:
        C, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all = _build_banksy_cov_zarr(
            input_zarr, n_genes, W, sample_slices,
            lambda_val, chunk_size, fp_dtype, gene_indices=gene_indices,
            keep_locals=keep_locals, self_rel=self_rel, nbr_rel=nbr_rel,
            zscore=zscore,
        )
    else:
        C, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all = _build_banksy_cov(
            X_csr_self, X_csr_nbr, W, sample_slices,
            lambda_val, chunk_size, fp_dtype, keep_locals=keep_locals,
            zscore=zscore,
        )
    _mon_cov.stop()
    print(f"  Cov built.  peak_rss={_mon_cov.peak_rss:.2f} GB", flush=True)

    # total_var from trace before eigh overwrites C (overwrite_a=True)
    total_var = float(np.trace(C)) / n_cells_out

    print(f"  eigh (LAPACK) k={n_comps} on ({n_feat}×{n_feat}) ...", flush=True)
    _mon_eig = MemMonitor(interval=0.5).start()
    eigenvalues, U_feat = eigh(C, subset_by_index=[n_feat - n_comps, n_feat - 1],
                               driver='evr', check_finite=False, overwrite_a=True)
    _mon_eig.stop()
    del C

    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[idx], 0.0)
    U_feat      = U_feat[:, idx]

    # Recovery uses cached per-sample stats from cov build — no re-computation.
    if _zarr_mode:
        if W_agf is None:
            U1 = (U_feat[:n_self, :] * scale_own).astype(fp_dtype)
            U2 = (U_feat[n_self:, :] * scale_nbr).astype(fp_dtype)
        else:
            U1 = (U_feat[:n_self, :]              * scale_own).astype(fp_dtype)
            U2 = (U_feat[n_self:n_self+n_nbr, :]  * scale_h0).astype(fp_dtype)
            U3 = (U_feat[n_self+n_nbr:, :]         * scale_a).astype(fp_dtype)

        embeddings = np.zeros((n_cells_out, n_comps), dtype=fp_dtype)
        print(f"  Recovery (zarr 1-pass, vectorised): {len(sample_slices)} samples ...",
              flush=True)
        for s, (start, end) in enumerate(sample_slices):
            n_s    = end - start
            keep_s = keep_locals[s]
            n_keep = n_s if keep_s is None else len(keep_s)
            sub_start, sub_end = sub_slices[s]
            X_s = _load_csr_from_zarr(input_zarr, start, end, n_genes,
                                      gene_indices).astype(fp_dtype, copy=False)
            W0_s     = W[start:end, start:end].astype(fp_dtype, copy=False)
            # rows only; X_s stays full on the right of the SpMM
            X_self_s = X_s if keep_s is None else X_s[keep_s]
            if self_rel is not None:
                X_self_s = X_self_s[:, self_rel]
            Xn_s     = X_s if nbr_rel is None else X_s[:, nbr_rel]
            W0_keep  = W0_s if keep_s is None else W0_s[keep_s]
            sx       = sx_self_all[s].astype(fp_dtype)
            sn       = sn_nbr_all[s].astype(fp_dtype)
            mu_x_s   = mu_self_all[s].astype(fp_dtype)
            mu_n_s   = mu_nbr_all[s].astype(fp_dtype)
            U1s      = U1 / sx[:, None]
            U2s      = U2 / sn[:, None]
            emb_s    = (X_self_s @ U1s - (mu_x_s @ U1s)
                        + W0_keep @ (Xn_s @ U2s) - (mu_n_s @ U2s))

            if W_agf is not None:
                W1_s_cpu = _csr_diag_block(W_agf, start, end)
                if keep_s is not None:
                    W1_s_cpu = W1_s_cpu[keep_s]        # rows only
                W1_re, W1_im = _split_w1_cpu(W1_s_cpu)
                mu_a_s = mu_agf_all[s].astype(fp_dtype)
                sa_s   = sa_agf_all[s].astype(fp_dtype)
                U3s    = U3 / sa_s[:, None]
                emb_s -= mu_a_s @ U3s
                for i in range(0, n_keep, chunk_size):
                    j     = min(i + chunk_size, n_keep)
                    h1_re = (W1_re[i:j, :] @ Xn_s).toarray().astype(fp_dtype)
                    h1_im = (W1_im[i:j, :] @ Xn_s).toarray().astype(fp_dtype)
                    a_c   = np.hypot(h1_re, h1_im); del h1_re, h1_im
                    emb_s[i:j, :] += a_c @ U3s; del a_c
                del W1_s_cpu, W1_re, W1_im

            embeddings[sub_start:sub_end, :] = emb_s
            del X_s, W0_s, X_self_s, Xn_s, W0_keep, emb_s
    else:
        _nbr_is_self = (X_csr_nbr is X_csr_self)
        # X_nbr_blocks stay at FULL sample height (filtered-out neighbours
        # are on the right of W_keep @ Xn); X_self_blocks and W_blocks are
        # row-sliced to the kept cells.
        _full_self = [_csr_row_view(X_csr_self, a, b).astype(fp_dtype, copy=False)
                      for a, b in sample_slices]
        X_nbr_blocks = (_full_self if _nbr_is_self
                        else [_csr_row_view(X_csr_nbr, a, b).astype(fp_dtype, copy=False)
                              for a, b in sample_slices])
        X_self_blocks = [(x if keep_locals[i] is None else x[keep_locals[i]])
                         for i, x in enumerate(_full_self)]
        W_blocks = [(W[a:b, a:b].astype(fp_dtype, copy=False) if keep_locals[i] is None
                     else W[a:b, a:b].astype(fp_dtype, copy=False)[keep_locals[i]])
                    for i, (a, b) in enumerate(sample_slices)]
        sx_blocks = [sx_self_all[s].astype(fp_dtype) for s in range(len(sample_slices))]
        sn_blocks = [sn_nbr_all[s].astype(fp_dtype)  for s in range(len(sample_slices))]
        mu_sf     = [mu_self_all[s].astype(fp_dtype)  for s in range(len(sample_slices))]
        mu_nf     = [mu_nbr_all[s].astype(fp_dtype)   for s in range(len(sample_slices))]

        if W_agf is None:
            def rmatvec(u):
                u   = np.asarray(u, dtype=fp_dtype).ravel()
                u1  = u[:n_self] * scale_own
                u2  = u[n_self:] * scale_nbr
                res = np.zeros(n_cells_out, dtype=fp_dtype)
                for s, (start, end) in enumerate(sample_slices):
                    a, b = sub_slices[s]
                    u1s = u1 / sx_blocks[s]
                    u2s = u2 / sn_blocks[s]
                    res[a:b] += X_self_blocks[s] @ u1s - np.dot(mu_sf[s], u1s)
                    res[a:b] += (W_blocks[s] @ (X_nbr_blocks[s] @ u2s)
                                 - np.dot(mu_nf[s], u2s))
                return res

            print(f"  Recovery: {n_comps} rmatvec calls ...", flush=True)
            embeddings = np.column_stack([rmatvec(U_feat[:, i]) for i in range(n_comps)])
        else:
            # AGF in-memory recovery: vectorised SpMM + chunked hypot
            U1 = (U_feat[:n_self, :]              * scale_own).astype(fp_dtype)
            U2 = (U_feat[n_self:n_self+n_nbr, :]  * scale_h0).astype(fp_dtype)
            U3 = (U_feat[n_self+n_nbr:, :]         * scale_a).astype(fp_dtype)
            sa_blocks  = [sa_agf_all[s].astype(fp_dtype)  for s in range(len(sample_slices))]
            mu_af      = [mu_agf_all[s].astype(fp_dtype)  for s in range(len(sample_slices))]
            embeddings = np.zeros((n_cells_out, n_comps), dtype=fp_dtype)
            print(f"  Recovery AGF (in-memory): {len(sample_slices)} samples ...", flush=True)
            for s, (start, end) in enumerate(sample_slices):
                keep_s = keep_locals[s]
                n_s    = (end - start) if keep_s is None else len(keep_s)
                sub_start, sub_end = sub_slices[s]
                X_s    = X_self_blocks[s]          # kept rows
                X_n    = X_nbr_blocks[s]           # FULL sample
                W0_s   = W_blocks[s]               # rows only
                W1_s   = _csr_diag_block(W_agf, start, end)
                if keep_s is not None:
                    W1_s = W1_s[keep_s]            # rows only
                W1_re, W1_im = _split_w1_cpu(W1_s)
                U1s    = U1 / sx_blocks[s][:, None]
                U2s    = U2 / sn_blocks[s][:, None]
                U3s    = U3 / sa_blocks[s][:, None]
                emb_s  = (X_s @ U1s - (mu_sf[s] @ U1s)
                          + W0_s @ (X_n @ U2s) - (mu_nf[s] @ U2s))
                emb_s -= mu_af[s] @ U3s
                for i in range(0, n_s, chunk_size):
                    j     = min(i + chunk_size, n_s)
                    h1_re = (W1_re[i:j, :] @ X_n).toarray().astype(fp_dtype)
                    h1_im = (W1_im[i:j, :] @ X_n).toarray().astype(fp_dtype)
                    a_c   = np.hypot(h1_re, h1_im); del h1_re, h1_im
                    emb_s[i:j, :] += a_c @ U3s; del a_c
                embeddings[sub_start:sub_end, :] = emb_s
                del W1_s, W1_re, W1_im, emb_s

    ev  = eigenvalues / n_cells_out
    evr = ev / total_var
    return embeddings, ev, evr


# ---------------------------------------------------------------------------
# Solver: gram_gpu
# ---------------------------------------------------------------------------

def _build_banksy_cov_sparse_gpu(X_csr_self, X_csr_nbr, W_gpu,
                                   zscore, sample_slices,
                                   X_mean, X_std, nbr_mean, nbr_std,
                                   mu_self, std_self, mu_nbr, std_nbr,
                                   lambda_val, chunk_size):
    """GPU version of _build_banksy_cov_sparse.
    W_gpu already on GPU; X_s transferred per sample. VRAM flat.
    Uses gram_csr_upper CUDA kernel for XᵀX; cuBLAS DGEMM for h_chunk products.
    """
    import cupy as cp
    import cupyx.scipy.sparse as csp
    from rapids_singlecell._cuda import _spca_cuda as _spca

    n_cells      = X_csr_self.shape[0]
    n_self       = X_csr_self.shape[1]
    n_nbr        = X_csr_nbr.shape[1]
    scale_own    = float(np.sqrt(1.0 - lambda_val))
    scale_nbr    = float(np.sqrt(lambda_val))
    _nbr_is_self = (X_csr_nbr is X_csr_self)
    if sample_slices is None:
        sample_slices = [(0, n_cells)]
    n_samp = len(sample_slices)

    C_ss = cp.zeros((n_self, n_self), dtype=cp.float32)
    C_sh = cp.zeros((n_self, n_nbr),  dtype=cp.float32)
    C_hh = cp.zeros((n_nbr,  n_nbr),  dtype=cp.float32)

    for s, (start, end) in enumerate(sample_slices):
        n_s     = end - start
        X_s_cpu = _csr_row_view(X_csr_self, start, end).astype(np.float32)
        X_s_gpu = csp.csr_matrix(X_s_cpu); del X_s_cpu
        X_s_gpu.sort_indices()
        Xn_s_gpu = (X_s_gpu if _nbr_is_self
                    else csp.csr_matrix(
                        _csr_row_view(X_csr_nbr, start, end).astype(np.float32)))
        if not _nbr_is_self:
            Xn_s_gpu.sort_indices()
        W_s_gpu = W_gpu[start:end, start:end]
        print(f"  [gram_gpu {s+1}/{n_samp}] cells {start}:{end}", flush=True)

        if zscore == 'global':
            mu_x_s = cp.asarray(X_mean.astype(np.float32))
            mu_n_s = cp.asarray(nbr_mean.astype(np.float32))
            sx_s   = cp.asarray((X_std   + 1e-10).astype(np.float32))
            sn_s   = cp.asarray((nbr_std + 1e-10).astype(np.float32))
        else:
            mu_x_s = cp.asarray(mu_self[s].astype(np.float32))
            mu_n_s = cp.asarray(mu_nbr[s].astype(np.float32))
            sx_s   = cp.asarray((std_self[s] + 1e-10).astype(np.float32))
            sn_s   = cp.asarray((std_nbr[s]  + 1e-10).astype(np.float32))

        # XᵀX upper triangle via custom CUDA kernel → mirror → subtract nμμᵀ
        C_ss_s = cp.zeros((n_self, n_self), dtype=cp.float32)
        _spca.gram_csr_upper(
            X_s_gpu.indptr, X_s_gpu.indices, X_s_gpu.data,
            nrows=n_s, ncols=n_self, out=C_ss_s,
            stream=cp.cuda.get_current_stream().ptr,
        )
        _spca.copy_upper_to_lower(out=C_ss_s, ncols=n_self,
                                   stream=cp.cuda.get_current_stream().ptr)
        C_ss_s -= n_s * cp.outer(mu_x_s, mu_x_s)
        C_ss   += (C_ss_s / sx_s[:, None]) / sx_s[None, :]
        del C_ss_s

        C_hh_s = cp.zeros((n_nbr, n_nbr), dtype=cp.float32)
        C_sh_s = cp.zeros((n_self, n_nbr), dtype=cp.float32)
        for i in range(0, n_s, chunk_size):
            j       = min(i + chunk_size, n_s)
            h_chunk = (W_s_gpu[i:j, :] @ Xn_s_gpu).toarray()  # dense (chunk × n_nbr) GPU
            x_chunk = X_s_gpu[i:j].toarray()                   # dense (chunk × n_self) GPU
            C_hh_s += h_chunk.T @ h_chunk   # cuBLAS DGEMM
            C_sh_s += x_chunk.T @ h_chunk   # cuBLAS DGEMM

        C_hh_s -= n_s * cp.outer(mu_n_s, mu_n_s)
        C_sh_s -= n_s * cp.outer(mu_x_s, mu_n_s)
        C_hh   += (C_hh_s / sn_s[:, None]) / sn_s[None, :]
        C_sh   += (C_sh_s / sx_s[:, None]) / sn_s[None, :]
        del C_hh_s, C_sh_s, X_s_gpu, Xn_s_gpu, W_s_gpu
        cp.cuda.Stream.null.synchronize()

    C_ss *= scale_own ** 2
    C_hh *= scale_nbr ** 2
    C_sh *= scale_own * scale_nbr

    n_feat = n_self + n_nbr
    C = cp.empty((n_feat, n_feat), dtype=cp.float32)
    C[:n_self, :n_self] = C_ss
    C[:n_self, n_self:] = C_sh
    C[n_self:, :n_self] = C_sh.T
    C[n_self:, n_self:] = C_hh
    return C


def _build_banksy_cov_sparse_zarr_gpu(input_zarr, n_genes, W_gpu,
                                       zscore, sample_slices,
                                       X_mean, X_std, nbr_mean, nbr_std,
                                       mu_self, std_self, mu_nbr, std_nbr,
                                       lambda_val, chunk_size,
                                       gene_indices=None):
    """GPU zarr-stream version: X read from zarr per sample, transferred to GPU.
    W_gpu already on GPU. VRAM flat (bounded by largest sample).
    """
    import cupy as cp
    import cupyx.scipy.sparse as csp
    from rapids_singlecell._cuda import _spca_cuda as _spca

    n_samp    = len(sample_slices)
    n_self    = len(gene_indices) if gene_indices is not None else n_genes
    n_nbr     = n_self
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))

    C_ss = cp.zeros((n_self, n_self), dtype=cp.float32)
    C_sh = cp.zeros((n_self, n_nbr),  dtype=cp.float32)
    C_hh = cp.zeros((n_nbr,  n_nbr),  dtype=cp.float32)

    for s, (start, end) in enumerate(sample_slices):
        n_s     = end - start
        X_s_cpu = _load_csr_from_zarr(input_zarr, start, end, n_genes,
                                       gene_indices).astype(np.float32)
        X_s_gpu = csp.csr_matrix(X_s_cpu); del X_s_cpu
        X_s_gpu.sort_indices()
        W_s_gpu = W_gpu[start:end, start:end]
        print(f"  [gram_gpu_zarr {s+1}/{n_samp}] cells {start}:{end}", flush=True)

        if zscore == 'global':
            mu_x_s = cp.asarray(X_mean.astype(np.float32))
            mu_n_s = cp.asarray(nbr_mean.astype(np.float32))
            sx_s   = cp.asarray((X_std   + 1e-10).astype(np.float32))
            sn_s   = cp.asarray((nbr_std + 1e-10).astype(np.float32))
        else:
            mu_x_s = cp.asarray(mu_self[s].astype(np.float32))
            mu_n_s = cp.asarray(mu_nbr[s].astype(np.float32))
            sx_s   = cp.asarray((std_self[s] + 1e-10).astype(np.float32))
            sn_s   = cp.asarray((std_nbr[s]  + 1e-10).astype(np.float32))

        C_ss_s = cp.zeros((n_self, n_self), dtype=cp.float32)
        _spca.gram_csr_upper(
            X_s_gpu.indptr, X_s_gpu.indices, X_s_gpu.data,
            nrows=n_s, ncols=n_self, out=C_ss_s,
            stream=cp.cuda.get_current_stream().ptr,
        )
        _spca.copy_upper_to_lower(out=C_ss_s, ncols=n_self,
                                   stream=cp.cuda.get_current_stream().ptr)
        C_ss_s -= n_s * cp.outer(mu_x_s, mu_x_s)
        C_ss   += (C_ss_s / sx_s[:, None]) / sx_s[None, :]
        del C_ss_s

        C_hh_s = cp.zeros((n_nbr, n_nbr), dtype=cp.float32)
        C_sh_s = cp.zeros((n_self, n_nbr), dtype=cp.float32)
        for i in range(0, n_s, chunk_size):
            j       = min(i + chunk_size, n_s)
            h_chunk = (W_s_gpu[i:j, :] @ X_s_gpu).toarray()
            x_chunk = X_s_gpu[i:j].toarray()
            C_hh_s += h_chunk.T @ h_chunk
            C_sh_s += x_chunk.T @ h_chunk

        C_hh_s -= n_s * cp.outer(mu_n_s, mu_n_s)
        C_sh_s -= n_s * cp.outer(mu_x_s, mu_n_s)
        C_hh   += (C_hh_s / sn_s[:, None]) / sn_s[None, :]
        C_sh   += (C_sh_s / sx_s[:, None]) / sn_s[None, :]
        del C_hh_s, C_sh_s, X_s_gpu, W_s_gpu
        cp.cuda.Stream.null.synchronize()

    C_ss *= scale_own ** 2
    C_hh *= scale_nbr ** 2
    C_sh *= scale_own * scale_nbr

    n_feat = n_self + n_nbr
    C = cp.empty((n_feat, n_feat), dtype=cp.float32)
    C[:n_self, :n_self] = C_ss
    C[:n_self, n_self:] = C_sh
    C[n_self:, :n_self] = C_sh.T
    C[n_self:, n_self:] = C_hh
    return C


def _pca_gram_gpu_legacy_asym(X_csr_self, X_csr_nbr, W, lambda_val,
                               X_mean, X_std, nbr_mean, nbr_std, n_comps,
                               zscore, sample_slices,
                               mu_self, std_self, mu_nbr, std_nbr,
                               chunk_size=20_000,
                               input_zarr=None, n_genes=None, gene_indices=None):
    """BANKSY PCA via explicit sparse covariance + GPU eigh.
    Same algorithm as gram_cpu with GPU acceleration:
    - gram_csr_upper CUDA kernel for XᵀX (no dense X, upper-triangle atomicAdd)
    - cuBLAS DGEMM for h_chunk products
    - cp.linalg.eigh (cuSOLVER) for eigendecomposition
    - Vectorised per-sample projection on GPU for recovery
    VRAM flat: W_gpu constant; X_s and h_chunk freed per sample.
    """
    import cupy as cp
    import cupyx.scipy.sparse as csp
    import rmm
    from rmm.allocators.cupy import rmm_cupy_allocator

    rmm.reinitialize(managed_memory=False, pool_allocator=False, devices=0)
    cp.cuda.set_allocator(rmm_cupy_allocator)

    _zarr_mode = input_zarr is not None
    if _zarr_mode:
        n_self  = len(gene_indices) if gene_indices is not None else n_genes
        n_nbr   = n_self
        n_cells = sample_slices[-1][1]
    else:
        n_cells = X_csr_self.shape[0]
        n_self  = X_csr_self.shape[1]
        n_nbr   = X_csr_nbr.shape[1]
    if sample_slices is None:
        sample_slices = [(0, n_cells)]
    n_feat    = n_self + n_nbr
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))

    print(f"  Transferring W ({W.shape}) to GPU ...", flush=True)
    W_gpu = csp.csr_matrix(W.astype(np.float32))

    print(f"\n  Building BANKSY covariance ({n_feat}×{n_feat}) on GPU ...", flush=True)
    _mon_cov = MemMonitor(interval=0.5).start()
    if _zarr_mode:
        C_gpu = _build_banksy_cov_sparse_zarr_gpu(
            input_zarr, n_genes, W_gpu, zscore, sample_slices,
            X_mean, X_std, nbr_mean, nbr_std,
            mu_self, std_self, mu_nbr, std_nbr,
            lambda_val, chunk_size, gene_indices=gene_indices,
        )
    else:
        C_gpu = _build_banksy_cov_sparse_gpu(
            X_csr_self, X_csr_nbr, W_gpu, zscore, sample_slices,
            X_mean, X_std, nbr_mean, nbr_std,
            mu_self, std_self, mu_nbr, std_nbr,
            lambda_val, chunk_size,
        )
    _mon_cov.stop()
    print(f"  Cov built.  peak_rss={_mon_cov.peak_rss:.2f} GB", flush=True)

    print(f"  eigh (cuSOLVER) on ({n_feat}×{n_feat}) ...", flush=True)
    _mon_eig = MemMonitor(interval=0.5).start()
    eigenvalues_gpu, U_feat_gpu = cp.linalg.eigh(C_gpu)
    _mon_eig.stop()
    del C_gpu
    print(f"  eigh done.  peak_rss={_mon_eig.peak_rss:.2f} GB", flush=True)

    # eigh returns ascending order → reverse to descending
    eigenvalues = cp.asnumpy(eigenvalues_gpu[::-1][:n_comps])
    U_feat_gpu  = cp.flip(U_feat_gpu, axis=1)[:, :n_comps].astype(cp.float32)  # n_feat × n_comps

    # Recovery: vectorised per-sample on GPU
    U1_gpu = U_feat_gpu[:n_self, :] * scale_own  # n_self × n_comps
    U2_gpu = U_feat_gpu[n_self:, :] * scale_nbr  # n_nbr  × n_comps

    if zscore == 'global':
        sx_g     = cp.asarray((X_std   + 1e-10).astype(np.float32))
        sn_g     = cp.asarray((nbr_std + 1e-10).astype(np.float32))
        U1s_g    = U1_gpu / sx_g[:, None]
        U2s_g    = U2_gpu / sn_g[:, None]
        mu_x_U1s = cp.asarray(X_mean.astype(np.float32))    @ U1s_g  # (n_comps,)
        mu_n_U2s = cp.asarray(nbr_mean.astype(np.float32))  @ U2s_g

    print(f"  Recovery (GPU, vectorised): {len(sample_slices)} samples ...", flush=True)
    embeddings_gpu = cp.zeros((n_cells, n_comps), dtype=cp.float32)

    for s, (start, end) in enumerate(sample_slices):
        if _zarr_mode:
            X_s_cpu = _load_csr_from_zarr(input_zarr, start, end, n_genes,
                                           gene_indices).astype(np.float32)
        else:
            X_s_cpu = _csr_row_view(X_csr_self, start, end).astype(np.float32)
        X_s_gpu = csp.csr_matrix(X_s_cpu); del X_s_cpu
        W_s_gpu = W_gpu[start:end, start:end]

        if zscore == 'per_batch':
            sx       = cp.asarray((std_self[s] + 1e-10).astype(np.float32))
            sn       = cp.asarray((std_nbr[s]  + 1e-10).astype(np.float32))
            U1s      = U1_gpu / sx[:, None]
            U2s      = U2_gpu / sn[:, None]
            mu_x_U1s = cp.asarray(mu_self[s].astype(np.float32)) @ U1s
            mu_n_U2s = cp.asarray(mu_nbr[s].astype(np.float32))  @ U2s
        else:
            U1s = U1s_g
            U2s = U2s_g

        embeddings_gpu[start:end, :] = (
            X_s_gpu @ U1s - mu_x_U1s
            + W_s_gpu @ (X_s_gpu @ U2s) - mu_n_U2s
        )
        del X_s_gpu, W_s_gpu

    del W_gpu
    embeddings = cp.asnumpy(embeddings_gpu)
    del embeddings_gpu

    ev        = eigenvalues / n_cells
    total_var = n_self * (1.0 - lambda_val) + n_nbr * lambda_val
    evr       = ev / total_var
    return embeddings, ev, evr


# ---------------------------------------------------------------------------
# Solver: gram_gpu
# ---------------------------------------------------------------------------

def _build_banksy_cov_zarr_gpu_agf(input_zarr, n_genes, W, W_agf, sample_slices,
                                          lambda_val, chunk_size, gene_indices=None,
                                          max_tile_nnz=800_000_000, n_tiles=None,
                                          spatial_coords=None, keep_locals=None,
                                          self_rel=None, nbr_rel=None,
                                          zscore='per_batch',
                                          X_csr_self=None, X_csr_nbr=None):
    """GPU single-pass covariance for M=1 AGF (3-block: X, H0, |H1|).

    Uses first-chunk shift trick for |H1| so the full pass is strictly 1-pass.
    Returns 7-tuple: (C_gpu, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all,
                      mu_agf_all, sa_agf_all).
    """
    import cupy as cp
    import cupyx.scipy.sparse as csp
    from rapids_singlecell._cuda import _spca_cuda as _spca

    n_samp = len(sample_slices)
    if input_zarr is None:
        # In-memory: asymmetry is already two separate matrices, so self_rel /
        # nbr_rel are None and the widths come straight off them.
        n_load = X_csr_nbr.shape[1]
        n_self = X_csr_self.shape[1]
        n_nbr  = n_load
    else:
        n_load = len(gene_indices) if gene_indices is not None else n_genes
        n_self = len(self_rel) if self_rel is not None else n_load
        n_nbr  = len(nbr_rel)  if nbr_rel  is not None else n_load
    n_agf  = n_nbr          # AGF is a neighbour feature -> spans genes_nbr
    n_feat = n_self + n_nbr + n_agf

    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_h0  = float(np.sqrt((2.0 / 3.0) * lambda_val))
    scale_a   = float(np.sqrt((1.0 / 3.0) * lambda_val))

    n_keep_all = np.empty(n_samp, dtype=np.int64)
    _is_global = (zscore == 'global')
    # In global mode C_gpu is untouched until the post-loop merge, so it is
    # allocated there instead of sitting beside the fp64 G blocks all loop.
    C_gpu = (None if _is_global
             else cp.zeros((n_feat, n_feat), dtype=cp.float32))
    if _is_global:
        # Unscaled centered scatters per block, merged after the loop (Chan).
        G = {'ss': cp.zeros((n_self, n_self), dtype=cp.float64),
             'sh': cp.zeros((n_self, n_nbr),  dtype=cp.float64),
             'hh': cp.zeros((n_nbr,  n_nbr),  dtype=cp.float64),
             'sa': cp.zeros((n_self, n_agf),  dtype=cp.float64),
             'ha': cp.zeros((n_nbr,  n_agf),  dtype=cp.float64),
             'aa': cp.zeros((n_agf,  n_agf),  dtype=cp.float64)}

    mu_self_all = np.empty((n_samp, n_self), dtype=np.float32)
    sx_self_all = np.empty((n_samp, n_self), dtype=np.float32)
    mu_nbr_all  = np.empty((n_samp, n_nbr),  dtype=np.float32)
    sn_nbr_all  = np.empty((n_samp, n_nbr),  dtype=np.float32)
    mu_agf_all  = np.empty((n_samp, n_agf),  dtype=np.float32)
    sa_agf_all  = np.empty((n_samp, n_agf),  dtype=np.float32)

    for s, (start, end) in enumerate(sample_slices):
        n_s_full = end - start
        keep_s   = None if keep_locals is None else keep_locals[s]
        n_keep   = n_s_full if keep_s is None else len(keep_s)
        n_s      = n_keep          # alias: every statistic divides by this
        n_keep_all[s] = n_keep
        X_s_cpu  = _sample_X_cpu(input_zarr, X_csr_nbr, start, end,
                                 n_genes, gene_indices)
        X_self_cpu = _sample_X_self_cpu(X_s_cpu, X_csr_self, X_csr_nbr,
                                        input_zarr, start, end, keep_s,
                                        self_rel, nbr_rel)
        if nbr_rel is not None:
            X_s_cpu = X_s_cpu[:, nbr_rel]
        W0_s_cpu = _csr_diag_block(W,     start, end)
        W1_s_cpu = _csr_diag_block(W_agf, start, end)
        coords_s = spatial_coords[start:end] if spatial_coords is not None else None
        print(f"  [gram_gpu AGF {s+1}/{n_samp}] cells {start}:{end}"
              + ("" if keep_s is None else f"  (keep={n_keep}/{n_s_full})")
              + f"  nnz={X_s_cpu.nnz}", flush=True)

        # Subset mode: pack core + exact halo for BOTH graphs first, then
        # decide on tiling from the nnz actually uploaded.
        X_pack = W0_pack = W1_pack = None
        if keep_s is not None and (n_tiles is None or n_tiles <= 1):
            X_pack, W0_pack, W1_pack = _build_tile_csr(
                X_s_cpu, W0_s_cpu, keep_s, W1_s_cpu)
            needs_tiling = (
                (X_pack.nnz > max_tile_nnz)
                or (X_pack.nnz >= np.iinfo(np.int32).max)
                or (W0_pack.nnz >= np.iinfo(np.int32).max)
                or (W1_pack is not None and W1_pack.nnz >= np.iinfo(np.int32).max)
            )
            if needs_tiling:
                del X_pack, W0_pack, W1_pack
                X_pack = W0_pack = W1_pack = None
        else:
            needs_tiling = (
                (n_tiles is not None and n_tiles > 1)
                or (X_s_cpu.nnz > max_tile_nnz)
                or (X_s_cpu.nnz >= np.iinfo(np.int32).max)
            )

        if not needs_tiling:
            if keep_s is None:
                X_s_gpu = _upload_csr_int32_gpu(X_s_cpu); del X_s_cpu
                W0_gpu  = _upload_csr_int32_gpu(W0_s_cpu); del W0_s_cpu
                W1_re_gpu, W1_im_gpu = _upload_w1_split_gpu(W1_s_cpu); del W1_s_cpu
                X_core_gpu = X_s_gpu
            else:
                del X_s_cpu, W0_s_cpu, W1_s_cpu
                X_s_gpu = _upload_csr_int32_gpu(X_pack);  del X_pack
                W0_gpu  = _upload_csr_int32_gpu(W0_pack); del W0_pack
                W1_re_gpu, W1_im_gpu = _upload_w1_split_gpu(W1_pack); del W1_pack
                # Only needed as the self matrix, i.e. when the self block
                # reuses the neighbour genes. With asymmetric gene sets
                # X_self_cpu supplies it instead, so skip the allocation --
                # and with it any chance of mislabelling this width.
                if X_self_cpu is None:
                    core_nnz = int(X_s_gpu.indptr[n_keep].get())
                    X_core_gpu = csp.csr_matrix(
                        (X_s_gpu.data[:core_nnz],
                         X_s_gpu.indices[:core_nnz],
                         X_s_gpu.indptr[:n_keep + 1]),
                        shape=(n_keep, n_nbr),   # == n_self in this branch
                    )
                else:
                    X_core_gpu = None

            if X_self_cpu is not None:
                X_self_gpu = _upload_csr_int32_gpu(X_self_cpu); del X_self_cpu
            else:
                X_self_gpu = X_core_gpu

            mu_x_s = cp.asarray(X_self_gpu.mean(axis=0)).ravel()

            C_ss_s = cp.zeros((n_self, n_self), dtype=cp.float32)
            _spca.gram_csr_upper(
                X_self_gpu.indptr, X_self_gpu.indices, X_self_gpu.data,
                nrows=n_keep, ncols=n_self, out=C_ss_s,
                stream=cp.cuda.get_current_stream().ptr,
            )
            _spca.copy_upper_to_lower(out=C_ss_s, ncols=n_self,
                                       stream=cp.cuda.get_current_stream().ptr)
            C_ss_s -= cp.float32(n_s) * cp.outer(mu_x_s, mu_x_s)
            if _is_global:
                sx_s = cp.ones(n_self, dtype=cp.float32)     # set after loop
            else:
                std_x_s = cp.sqrt(cp.maximum(cp.diag(C_ss_s) / cp.float32(n_s), cp.float32(0.0)))
                sx_s    = cp.where(std_x_s == 0, cp.float32(1.0), std_x_s) + cp.float32(1e-10)
            inv_sx  = cp.float32(1.0) / sx_s

            w_col_sum_gpu = cp.asarray(W0_gpu.sum(axis=0)).ravel()
            mu_n_s        = X_s_gpu.T.dot(w_col_sum_gpu) / n_s
            del w_col_sum_gpu

            C_hh_s = cp.zeros((n_nbr, n_nbr), dtype=cp.float32)
            C_sh_s = cp.zeros((n_self, n_nbr), dtype=cp.float32)
            C_aa_s = cp.zeros((n_agf, n_agf),  dtype=cp.float32)
            C_sa_s = cp.zeros((n_self, n_agf), dtype=cp.float32)
            C_ha_s = cp.zeros((n_nbr, n_agf),  dtype=cp.float32)
            a0     = None
            sum_da = cp.zeros(n_agf, dtype=cp.float64)

            for i in range(0, n_keep, chunk_size):
                j        = min(i + chunk_size, n_keep)
                h0_chunk = (W0_gpu[i:j, :] @ X_s_gpu).toarray()
                h0_chunk -= mu_n_s
                x_chunk  = X_self_gpu[i:j].toarray()
                h1_re    = (W1_re_gpu[i:j, :] @ X_s_gpu).toarray()
                h1_im    = (W1_im_gpu[i:j, :] @ X_s_gpu).toarray()
                a_chunk  = cp.hypot(h1_re, h1_im, out=h1_re); del h1_im
                if a0 is None:
                    a0 = a_chunk.mean(axis=0)
                a_chunk -= a0
                sum_da  += a_chunk.sum(axis=0).astype(cp.float64)
                C_hh_s  += h0_chunk.T @ h0_chunk
                C_sh_s  += x_chunk.T  @ h0_chunk
                C_aa_s  += a_chunk.T  @ a_chunk
                C_sa_s  += x_chunk.T  @ a_chunk
                C_ha_s  += h0_chunk.T @ a_chunk
                del h0_chunk, x_chunk, a_chunk

            if X_self_gpu is not X_core_gpu:
                del X_self_gpu
            del X_core_gpu, X_s_gpu, W0_gpu, W1_re_gpu, W1_im_gpu

        else:
            # Tiled path: means over the KEPT cells; w_col_sum uses W's kept
            # ROWS with all columns so the halo still feeds mu_n.
            if X_self_cpu is not None:
                mu_x_f64 = np.asarray(X_self_cpu.sum(axis=0)).ravel().astype(np.float64) / n_keep
            elif keep_s is None:
                mu_x_f64 = np.asarray(X_s_cpu.sum(axis=0)).ravel().astype(np.float64) / n_keep
            else:
                mu_x_f64 = np.asarray(X_s_cpu[keep_s].sum(axis=0)).ravel().astype(np.float64) / n_keep
            w_col_sum = np.asarray((W0_s_cpu if keep_s is None
                                    else W0_s_cpu[keep_s]).sum(axis=0)
                                   ).ravel().astype(np.float64)
            mu_n_f64  = np.asarray(w_col_sum @ X_s_cpu).ravel().astype(np.float64) / n_keep
            del w_col_sum
            mu_x_s = cp.asarray(mu_x_f64, dtype=cp.float32)
            mu_n_s = cp.asarray(mu_n_f64, dtype=cp.float32)

            C_ss_s    = cp.zeros((n_self, n_self), dtype=cp.float32)
            C_ss_tile = cp.zeros((n_self, n_self), dtype=cp.float32)
            C_hh_s    = cp.zeros((n_nbr,  n_nbr),  dtype=cp.float32)
            C_sh_s    = cp.zeros((n_self, n_nbr),  dtype=cp.float32)
            C_aa_s    = cp.zeros((n_agf,  n_agf),  dtype=cp.float32)
            C_sa_s    = cp.zeros((n_self, n_agf),  dtype=cp.float32)
            C_ha_s    = cp.zeros((n_nbr,  n_agf),  dtype=cp.float32)
            a0        = None
            sum_da    = cp.zeros(n_agf, dtype=cp.float64)

            _row_of = None
            if X_self_cpu is not None and keep_s is not None:
                _row_of = np.full(n_s_full, -1, dtype=np.int64)
                _row_of[keep_s] = np.arange(n_keep, dtype=np.int64)
            for core, X_tile_cpu, W0_tile_cpu, W1_tile_cpu in _iter_safe_spatial_tiles(
                    X_s_cpu, W0_s_cpu, coords_s, max_tile_nnz, n_tiles,
                    W1_s_cpu=W1_s_cpu, core_indices=keep_s):
                n_core      = len(core)
                X_tile_gpu  = _upload_csr_int32_gpu(X_tile_cpu);  del X_tile_cpu
                W0_tile_gpu = _upload_csr_int32_gpu(W0_tile_cpu); del W0_tile_cpu
                W1_re_gpu, W1_im_gpu = _upload_w1_split_gpu(W1_tile_cpu); del W1_tile_cpu

                if X_self_cpu is None:
                    core_nnz = int(X_tile_gpu.indptr[n_core].get())
                    X_self_tile_gpu = csp.csr_matrix(
                        (X_tile_gpu.data[:core_nnz],
                         X_tile_gpu.indices[:core_nnz],
                         X_tile_gpu.indptr[:n_core + 1]),
                        shape=(n_core, n_nbr),   # X_s_gpu width, not n_self
                    )
                else:
                    _r = core if _row_of is None else _row_of[core]
                    X_self_tile_gpu = _upload_csr_int32_gpu(X_self_cpu[_r])
                C_ss_tile.fill(0)
                _spca.gram_csr_upper(
                    X_self_tile_gpu.indptr,
                    X_self_tile_gpu.indices,
                    X_self_tile_gpu.data,
                    nrows=n_core, ncols=n_self, out=C_ss_tile,
                    stream=cp.cuda.get_current_stream().ptr,
                )
                C_ss_s += C_ss_tile

                for i in range(0, n_core, chunk_size):
                    j        = min(i + chunk_size, n_core)
                    h0_chunk = (W0_tile_gpu[i:j, :] @ X_tile_gpu).toarray()
                    h0_chunk -= mu_n_s
                    x_chunk  = X_self_tile_gpu[i:j].toarray()
                    h1_re    = (W1_re_gpu[i:j, :] @ X_tile_gpu).toarray()
                    h1_im    = (W1_im_gpu[i:j, :] @ X_tile_gpu).toarray()
                    a_chunk  = cp.hypot(h1_re, h1_im, out=h1_re); del h1_im
                    if a0 is None:
                        a0 = a_chunk.mean(axis=0)
                    a_chunk -= a0
                    sum_da  += a_chunk.sum(axis=0).astype(cp.float64)
                    C_hh_s  += h0_chunk.T @ h0_chunk
                    C_sh_s  += x_chunk.T  @ h0_chunk
                    C_aa_s  += a_chunk.T  @ a_chunk
                    C_sa_s  += x_chunk.T  @ a_chunk
                    C_ha_s  += h0_chunk.T @ a_chunk
                    del h0_chunk, x_chunk, a_chunk

                del X_self_tile_gpu, X_tile_gpu, W0_tile_gpu
                del W1_re_gpu, W1_im_gpu
                cp.cuda.Stream.null.synchronize()

            del C_ss_tile, X_s_cpu, W0_s_cpu, W1_s_cpu
            if X_self_cpu is not None:
                del X_self_cpu
            _spca.copy_upper_to_lower(out=C_ss_s, ncols=n_self,
                                      stream=cp.cuda.get_current_stream().ptr)
            C_ss_s -= cp.float32(n_s) * cp.outer(mu_x_s, mu_x_s)
            if _is_global:
                sx_s = cp.ones(n_self, dtype=cp.float32)     # set after loop
            else:
                std_x_s = cp.sqrt(cp.maximum(cp.diag(C_ss_s) / cp.float32(n_s), cp.float32(0.0)))
                sx_s    = cp.where(std_x_s == 0, cp.float32(1.0), std_x_s) + cp.float32(1e-10)
            inv_sx  = cp.float32(1.0) / sx_s

        # Post-loop finalization (shared between tiled and non-tiled)
        if a0 is None:
            a0 = cp.zeros(n_agf, dtype=cp.float32)
        delta_a = (sum_da / n_s).astype(cp.float32)
        mu_a_s  = a0 + delta_a
        C_aa_s -= cp.float32(n_s) * cp.outer(delta_a, delta_a)
        C_sa_s -= cp.float32(n_s) * cp.outer(mu_x_s, delta_a)

        if _is_global:
            G['ss'] += C_ss_s.astype(cp.float64)
            G['sh'] += C_sh_s.astype(cp.float64)
            G['hh'] += C_hh_s.astype(cp.float64)
            G['sa'] += C_sa_s.astype(cp.float64)
            G['ha'] += C_ha_s.astype(cp.float64)
            G['aa'] += C_aa_s.astype(cp.float64)
            sn_s = cp.ones(n_nbr, dtype=cp.float32)          # set after loop
            sa_s = cp.ones(n_agf, dtype=cp.float32)
        else:
            std_n_s = cp.sqrt(cp.maximum(cp.diag(C_hh_s) / cp.float32(n_s), cp.float32(0.0)))
            sn_s    = cp.where(std_n_s == 0, cp.float32(1.0), std_n_s) + cp.float32(1e-10)
            inv_sn  = cp.float32(1.0) / sn_s

            std_a_s = cp.sqrt(cp.maximum(cp.diag(C_aa_s) / cp.float32(n_s), cp.float32(0.0)))
            sa_s    = cp.where(std_a_s == 0, cp.float32(1.0), std_a_s) + cp.float32(1e-10)
            inv_sa  = cp.float32(1.0) / sa_s

            C_gpu[:n_self, :n_self]                           += (C_ss_s * inv_sx[:, None]) * inv_sx[None, :]
            C_gpu[:n_self, n_self:n_self+n_nbr]               += (C_sh_s * inv_sx[:, None]) * inv_sn[None, :]
            C_gpu[:n_self, n_self+n_nbr:]                     += (C_sa_s * inv_sx[:, None]) * inv_sa[None, :]
            C_gpu[n_self:n_self+n_nbr, n_self:n_self+n_nbr]  += (C_hh_s * inv_sn[:, None]) * inv_sn[None, :]
            C_gpu[n_self:n_self+n_nbr, n_self+n_nbr:]         += (C_ha_s * inv_sn[:, None]) * inv_sa[None, :]
            C_gpu[n_self+n_nbr:, n_self+n_nbr:]               += (C_aa_s * inv_sa[:, None]) * inv_sa[None, :]
        del C_ss_s, C_hh_s, C_sh_s, C_aa_s, C_sa_s, C_ha_s
        cp.cuda.Stream.null.synchronize()

        mu_self_all[s] = cp.asnumpy(mu_x_s)
        sx_self_all[s] = cp.asnumpy(sx_s)
        mu_nbr_all[s]  = cp.asnumpy(mu_n_s)
        sn_nbr_all[s]  = cp.asnumpy(sn_s)
        mu_agf_all[s]  = cp.asnumpy(mu_a_s)
        sa_agf_all[s]  = cp.asnumpy(sa_s)

    if _is_global:
        mu_x_g, dx, w_s, n_total = _chan_global_means(mu_self_all, n_keep_all)
        mu_n_g, dn, _, _         = _chan_global_means(mu_nbr_all,  n_keep_all)
        mu_a_g, da, _, _         = _chan_global_means(mu_agf_all,  n_keep_all)
        wx, wn, wa = (w_s[:, None] * dx), (w_s[:, None] * dn), (w_s[:, None] * da)
        G['ss'] += cp.asarray(wx.T @ dx); G['sh'] += cp.asarray(wx.T @ dn)
        G['sa'] += cp.asarray(wx.T @ da); G['hh'] += cp.asarray(wn.T @ dn)
        G['ha'] += cp.asarray(wn.T @ da); G['aa'] += cp.asarray(wa.T @ da)
        sx_g = _std_from_scatter(cp.asnumpy(cp.diag(G['ss'])), n_total)
        sn_g = _std_from_scatter(cp.asnumpy(cp.diag(G['hh'])), n_total)
        sa_g = _std_from_scatter(cp.asnumpy(cp.diag(G['aa'])), n_total)
        gx, gn, ga = cp.asarray(sx_g), cp.asarray(sn_g), cp.asarray(sa_g)
        C_gpu = cp.zeros((n_feat, n_feat), dtype=cp.float32)

        def _fill(dst, key, r, c):
            dst[...] = ((G[key] / r[:, None]) / c[None, :]).astype(cp.float32)
            del G[key]                       # free each fp64 block immediately

        _fill(C_gpu[:n_self, :n_self],                         'ss', gx, gx)
        _fill(C_gpu[:n_self, n_self:n_self+n_nbr],             'sh', gx, gn)
        _fill(C_gpu[:n_self, n_self+n_nbr:],                   'sa', gx, ga)
        _fill(C_gpu[n_self:n_self+n_nbr, n_self:n_self+n_nbr], 'hh', gn, gn)
        _fill(C_gpu[n_self:n_self+n_nbr, n_self+n_nbr:],       'ha', gn, ga)
        _fill(C_gpu[n_self+n_nbr:, n_self+n_nbr:],             'aa', ga, ga)
        del G
        cp.get_default_memory_pool().free_all_blocks()
        mu_self_all[:] = mu_x_g.astype(np.float32)
        sx_self_all[:] = sx_g.astype(np.float32)
        mu_nbr_all[:]  = mu_n_g.astype(np.float32)
        sn_nbr_all[:]  = sn_g.astype(np.float32)
        mu_agf_all[:]  = mu_a_g.astype(np.float32)
        sa_agf_all[:]  = sa_g.astype(np.float32)

    C_gpu[:n_self, :n_self]                           *= scale_own ** 2
    C_gpu[n_self:n_self+n_nbr, n_self:n_self+n_nbr]  *= scale_h0  ** 2
    C_gpu[n_self+n_nbr:, n_self+n_nbr:]               *= scale_a   ** 2
    C_gpu[:n_self, n_self:n_self+n_nbr]               *= scale_own * scale_h0
    C_gpu[:n_self, n_self+n_nbr:]                     *= scale_own * scale_a
    C_gpu[n_self:n_self+n_nbr, n_self+n_nbr:]         *= scale_h0  * scale_a
    # mirror upper-right to lower-left
    C_gpu[n_self:n_self+n_nbr, :n_self]               = C_gpu[:n_self, n_self:n_self+n_nbr].T
    C_gpu[n_self+n_nbr:, :n_self]                     = C_gpu[:n_self, n_self+n_nbr:].T
    C_gpu[n_self+n_nbr:, n_self:n_self+n_nbr]         = C_gpu[n_self:n_self+n_nbr, n_self+n_nbr:].T

    return C_gpu, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all, mu_agf_all, sa_agf_all


def _build_banksy_cov_zarr_gpu(input_zarr, n_genes, W, sample_slices,
                                      lambda_val, chunk_size, gene_indices=None,
                                      max_tile_nnz=800_000_000, n_tiles=None,
                                      spatial_coords=None, W_agf=None,
                                      keep_locals=None,
                                      self_rel=None, nbr_rel=None,
                                      zscore='per_batch',
                                      X_csr_self=None, X_csr_nbr=None):
    """GPU single-pass covariance; only valid for zscore='per_batch'.

    H pre-centered before GEMM (1 sparse matvec for mu_n) → no n*outer(mu,mu)
    subtraction and no sum_h/sum_sq_h accumulation. std_n from diagonal of centered
    C_hh. All ops stay float32 on GPU (no cancellation after pre-centering).
    W stays on CPU; each sample's block is extracted via _csr_diag_block (O(nnz_s))
    and uploaded per-iteration — VRAM is flat in n_cells (no full-W allocation).
    Oversized samples (nnz > max_tile_nnz) are automatically spatially tiled on GPU.
    Returns (C_gpu, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all) for M=0,
    or (C_gpu, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all, mu_agf_all, sa_agf_all)
    for M=1 (W_agf is not None).
    """
    import cupy as cp
    import cupyx.scipy.sparse as csp
    from rapids_singlecell._cuda import _spca_cuda as _spca

    n_samp = len(sample_slices)
    if input_zarr is None:
        # In-memory: asymmetry is already two separate matrices, so self_rel /
        # nbr_rel are None and the widths come straight off them.
        n_load = X_csr_nbr.shape[1]
        n_self = X_csr_self.shape[1]
        n_nbr  = n_load
    else:
        n_load = len(gene_indices) if gene_indices is not None else n_genes
        n_self = len(self_rel) if self_rel is not None else n_load
        n_nbr  = len(nbr_rel)  if nbr_rel  is not None else n_load

    if W_agf is not None:
        return _build_banksy_cov_zarr_gpu_agf(
            input_zarr, n_genes, W, W_agf, sample_slices,
            lambda_val, chunk_size, gene_indices=gene_indices,
            max_tile_nnz=max_tile_nnz, n_tiles=n_tiles,
            spatial_coords=spatial_coords, keep_locals=keep_locals,
            self_rel=self_rel, nbr_rel=nbr_rel, zscore=zscore,
            X_csr_self=X_csr_self, X_csr_nbr=X_csr_nbr,
        )

    n_feat    = n_self + n_nbr
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))

    n_keep_all = np.empty(n_samp, dtype=np.int64)
    _is_global = (zscore == 'global')
    if not _is_global:
        C_ss = cp.zeros((n_self, n_self), dtype=cp.float32)
        C_sh = cp.zeros((n_self, n_nbr),  dtype=cp.float32)
        C_hh = cp.zeros((n_nbr,  n_nbr),  dtype=cp.float32)
    else:
        # C_* are untouched until the post-loop merge, so allocating them now
        # would just hold fp32 VRAM beside the fp64 G accumulators for the
        # whole loop, next to the per-tile buffers. Built from G instead.
        C_ss = C_sh = C_hh = None
        # Unscaled centered scatters, float64: entries are ~n*cov, so fp32
        # would drop low bits before the Chan merge. n_feat^2 only.
        G_ss = cp.zeros((n_self, n_self), dtype=cp.float64)
        G_sh = cp.zeros((n_self, n_nbr),  dtype=cp.float64)
        G_hh = cp.zeros((n_nbr,  n_nbr),  dtype=cp.float64)

    # Cache per-sample stats for recovery (CPU arrays, tiny)
    mu_self_all = np.empty((n_samp, n_self), dtype=np.float32)
    sx_self_all = np.empty((n_samp, n_self), dtype=np.float32)
    mu_nbr_all  = np.empty((n_samp, n_nbr),  dtype=np.float32)
    sn_nbr_all  = np.empty((n_samp, n_nbr),  dtype=np.float32)

    for s, (start, end) in enumerate(sample_slices):
        n_s_full = end - start
        keep_s   = None if keep_locals is None else keep_locals[s]
        n_keep   = n_s_full if keep_s is None else len(keep_s)
        n_s      = n_keep          # every statistic below divides by this
        n_keep_all[s] = n_keep
        X_s_cpu = _sample_X_cpu(input_zarr, X_csr_nbr, start, end,
                                n_genes, gene_indices)
        # Self matrix: kept rows x genes_self, built on CPU before X_s_cpu is
        # narrowed to genes_nbr or freed. None => reuse the neighbour matrix.
        X_self_cpu = _sample_X_self_cpu(X_s_cpu, X_csr_self, X_csr_nbr,
                                        input_zarr, start, end, keep_s,
                                        self_rel, nbr_rel)
        if nbr_rel is not None:
            X_s_cpu = X_s_cpu[:, nbr_rel]
        W_s_cpu = _csr_diag_block(W, start, end)
        coords_s = spatial_coords[start:end] if spatial_coords is not None else None
        print(f"  [gram_gpu {s+1}/{n_samp}] cells {start}:{end}"
              + ("" if keep_s is None else f"  (keep={n_keep}/{n_s_full})")
              + f"  nnz={X_s_cpu.nnz}", flush=True)

        # Subset mode: pack core + exact halo FIRST, so the tiling decision is
        # made on the nnz actually uploaded. Dropping most of a sample often
        # takes it below max_tile_nnz, and unrelated filtered-out cells never
        # reach the GPU at all.
        X_pack = W_pack = None
        if keep_s is not None and (n_tiles is None or n_tiles <= 1):
            X_pack, W_pack, _ = _build_tile_csr(X_s_cpu, W_s_cpu, keep_s)
            needs_tiling = (
                (X_pack.nnz > max_tile_nnz)
                or (X_pack.nnz >= np.iinfo(np.int32).max)
                or (W_pack.nnz >= np.iinfo(np.int32).max)
            )
            if needs_tiling:
                del X_pack, W_pack
                X_pack = W_pack = None
        else:
            needs_tiling = (
                (n_tiles is not None and n_tiles > 1)
                or (X_s_cpu.nnz > max_tile_nnz)
                or (X_s_cpu.nnz >= np.iinfo(np.int32).max)
                or (W_s_cpu.nnz >= np.iinfo(np.int32).max)
            )

        if not needs_tiling:
            # Fast single-upload path
            if keep_s is None:
                X_s_gpu = _upload_csr_int32_gpu(X_s_cpu)
                W_s_gpu = _upload_csr_int32_gpu(W_s_cpu)
                del X_s_cpu, W_s_cpu
                X_core_gpu = X_s_gpu
            else:
                del X_s_cpu, W_s_cpu
                # X_pack rows: [0:n_keep] kept cells, then the exact halo.
                # W_pack is (n_keep, len(read)) so H0 still sees the halo.
                X_s_gpu = _upload_csr_int32_gpu(X_pack); del X_pack
                W_s_gpu = _upload_csr_int32_gpu(W_pack); del W_pack
                # Only needed as the self matrix, i.e. when the self block
                # reuses the neighbour genes. With asymmetric gene sets
                # X_self_cpu supplies it instead, so skip the allocation --
                # and with it any chance of mislabelling this width.
                if X_self_cpu is None:
                    core_nnz = int(X_s_gpu.indptr[n_keep].get())
                    X_core_gpu = csp.csr_matrix(
                        (X_s_gpu.data[:core_nnz],
                         X_s_gpu.indices[:core_nnz],
                         X_s_gpu.indptr[:n_keep + 1]),
                        shape=(n_keep, n_nbr),   # == n_self in this branch
                    )
                else:
                    X_core_gpu = None

            if X_self_cpu is not None:
                X_self_gpu = _upload_csr_int32_gpu(X_self_cpu); del X_self_cpu
            else:
                X_self_gpu = X_core_gpu

            # Per-sample μ_x on GPU — O(nnz) sparse op, no densification
            mu_x_s = cp.asarray(X_self_gpu.mean(axis=0)).ravel()

            # XᵀX (sparse CUDA kernel) − n*μμᵀ → std_x from diagonal
            C_ss_s = cp.zeros((n_self, n_self), dtype=cp.float32)
            _spca.gram_csr_upper(
                X_self_gpu.indptr, X_self_gpu.indices, X_self_gpu.data,
                nrows=n_keep, ncols=n_self, out=C_ss_s,
                stream=cp.cuda.get_current_stream().ptr,
            )
            _spca.copy_upper_to_lower(out=C_ss_s, ncols=n_self,
                                       stream=cp.cuda.get_current_stream().ptr)
            C_ss_s -= n_s * cp.outer(mu_x_s, mu_x_s)
            if _is_global:
                G_ss  += C_ss_s.astype(cp.float64)
                sx_s   = cp.ones(n_self, dtype=cp.float32)   # set after loop
            else:
                std_x_s = cp.sqrt(cp.maximum(cp.diag(C_ss_s) / cp.float32(n_s), cp.float32(0.0)))
                sx_s    = cp.where(std_x_s == 0, cp.float32(1.0), std_x_s) + cp.float32(1e-10)
                C_ss   += (C_ss_s / sx_s[:, None]) / sx_s[None, :]
            del C_ss_s

            # Neighbour mean via 1 sparse matvec on GPU — no chunk loop for mu_n
            w_col_sum_gpu = cp.asarray(W_s_gpu.sum(axis=0)).ravel()
            mu_n_s        = X_s_gpu.T.dot(w_col_sum_gpu) / n_s
            del w_col_sum_gpu

            # Chunk loop: pre-center H → no sum_h / sum_sq_h accumulation
            C_hh_s = cp.zeros((n_nbr, n_nbr), dtype=cp.float32)
            C_sh_s = cp.zeros((n_self, n_nbr), dtype=cp.float32)
            for i in range(0, n_keep, chunk_size):
                j       = min(i + chunk_size, n_keep)
                h_chunk = (W_s_gpu[i:j, :] @ X_s_gpu).toarray()
                h_chunk -= mu_n_s
                x_chunk  = X_self_gpu[i:j].toarray()
                C_hh_s  += h_chunk.T @ h_chunk
                C_sh_s  += x_chunk.T @ h_chunk

            if _is_global:
                G_hh += C_hh_s.astype(cp.float64)
                G_sh += C_sh_s.astype(cp.float64)
                sn_s  = cp.ones(n_nbr, dtype=cp.float32)      # set after loop
            else:
                std_n_s = cp.sqrt(cp.maximum(cp.diag(C_hh_s) / cp.float32(n_s), cp.float32(0.0)))
                sn_s    = cp.where(std_n_s == 0, cp.float32(1.0), std_n_s) + cp.float32(1e-10)
                del std_n_s
                C_hh += (C_hh_s / sn_s[:, None]) / sn_s[None, :]
                C_sh += (C_sh_s / sx_s[:, None]) / sn_s[None, :]
            if X_self_gpu is not X_core_gpu:
                del X_self_gpu
            del C_hh_s, C_sh_s, X_core_gpu, X_s_gpu, W_s_gpu
            cp.cuda.Stream.null.synchronize()

        else:
            # Tiled path: exact means over the KEPT cells, CPU float64.
            # w_col_sum comes from W's kept ROWS but all columns, so the
            # halo still contributes to mu_n.
            # mu_x spans genes_self, mu_n spans genes_nbr. X_self_cpu already
            # carries the kept rows AND the self columns when it exists.
            if X_self_cpu is not None:
                mu_x_f64 = np.asarray(X_self_cpu.sum(axis=0)).ravel().astype(np.float64) / n_keep
            elif keep_s is None:
                mu_x_f64 = np.asarray(X_s_cpu.sum(axis=0)).ravel().astype(np.float64) / n_keep
            else:
                mu_x_f64 = np.asarray(X_s_cpu[keep_s].sum(axis=0)).ravel().astype(np.float64) / n_keep
            w_col_sum = np.asarray((W_s_cpu if keep_s is None
                                    else W_s_cpu[keep_s]).sum(axis=0)
                                   ).ravel().astype(np.float64)
            mu_n_f64  = np.asarray(w_col_sum @ X_s_cpu).ravel().astype(np.float64) / n_keep
            del w_col_sum
            mu_x_s = cp.asarray(mu_x_f64, dtype=cp.float32)
            mu_n_s = cp.asarray(mu_n_f64, dtype=cp.float32)

            C_ss_s    = cp.zeros((n_self, n_self), dtype=cp.float32)
            C_ss_tile = cp.zeros((n_self, n_self), dtype=cp.float32)
            C_hh_s    = cp.zeros((n_nbr,  n_nbr),  dtype=cp.float32)
            C_sh_s    = cp.zeros((n_self, n_nbr),  dtype=cp.float32)

            # X_s_cpu is already narrowed to genes_nbr, so tiles carry the
            # neighbour gene set; the self block is sliced per tile below.
            _self_src = X_self_cpu if X_self_cpu is not None else None
            _row_of = None
            if _self_src is not None and keep_s is not None:
                _row_of = np.full(n_s_full, -1, dtype=np.int64)
                _row_of[keep_s] = np.arange(n_keep, dtype=np.int64)
            for core, X_tile_cpu, W_tile_cpu, _w1_unused in _iter_safe_spatial_tiles(
                    X_s_cpu, W_s_cpu, coords_s, max_tile_nnz, n_tiles,
                    core_indices=keep_s):
                n_core     = len(core)
                X_tile_gpu = _upload_csr_int32_gpu(X_tile_cpu); del X_tile_cpu
                W_tile_gpu = _upload_csr_int32_gpu(W_tile_cpu); del W_tile_cpu

                # Self Gram — core cells only (never halo)
                if _self_src is None:
                    core_nnz = int(X_tile_gpu.indptr[n_core].get())
                    X_self_tile_gpu = csp.csr_matrix(
                        (X_tile_gpu.data[:core_nnz],
                         X_tile_gpu.indices[:core_nnz],
                         X_tile_gpu.indptr[:n_core + 1]),
                        shape=(n_core, n_nbr),   # X_s_gpu width, not n_self
                    )
                else:
                    _r = core if _row_of is None else _row_of[core]
                    X_self_tile_gpu = _upload_csr_int32_gpu(_self_src[_r])
                C_ss_tile.fill(0)
                _spca.gram_csr_upper(
                    X_self_tile_gpu.indptr,
                    X_self_tile_gpu.indices,
                    X_self_tile_gpu.data,
                    nrows=n_core, ncols=n_self, out=C_ss_tile,
                    stream=cp.cuda.get_current_stream().ptr,
                )
                C_ss_s += C_ss_tile

                # Neighbor & Cross blocks — chunked over core cells only
                for i in range(0, n_core, chunk_size):
                    j       = min(i + chunk_size, n_core)
                    h_chunk = (W_tile_gpu[i:j, :] @ X_tile_gpu).toarray()
                    h_chunk -= mu_n_s
                    x_chunk  = X_self_tile_gpu[i:j].toarray()
                    C_hh_s  += h_chunk.T @ h_chunk
                    C_sh_s  += x_chunk.T @ h_chunk
                    del h_chunk, x_chunk

                del X_self_tile_gpu, X_tile_gpu, W_tile_gpu
                cp.cuda.Stream.null.synchronize()

            # Finalize sample s after all tiles complete
            del C_ss_tile, X_s_cpu, W_s_cpu, _self_src
            if X_self_cpu is not None:
                del X_self_cpu
            _spca.copy_upper_to_lower(out=C_ss_s, ncols=n_self,
                                      stream=cp.cuda.get_current_stream().ptr)
            C_ss_s -= cp.float32(n_keep) * cp.outer(mu_x_s, mu_x_s)
            if _is_global:
                G_ss += C_ss_s.astype(cp.float64)
                G_hh += C_hh_s.astype(cp.float64)
                G_sh += C_sh_s.astype(cp.float64)
                sx_s  = cp.ones(n_self, dtype=cp.float32)     # set after loop
                sn_s  = cp.ones(n_nbr,  dtype=cp.float32)
            else:
                std_x_s = cp.sqrt(cp.maximum(cp.diag(C_ss_s) / cp.float32(n_keep), cp.float32(0.0)))
                sx_s    = cp.where(std_x_s == 0, cp.float32(1.0), std_x_s) + cp.float32(1e-10)
                std_n_s = cp.sqrt(cp.maximum(cp.diag(C_hh_s) / cp.float32(n_keep), cp.float32(0.0)))
                sn_s    = cp.where(std_n_s == 0, cp.float32(1.0), std_n_s) + cp.float32(1e-10)

                inv_sx = cp.float32(1.0) / sx_s
                inv_sn = cp.float32(1.0) / sn_s
                C_ss_s *= inv_sx[:, None]; C_ss_s *= inv_sx[None, :]; C_ss += C_ss_s
                C_hh_s *= inv_sn[:, None]; C_hh_s *= inv_sn[None, :]; C_hh += C_hh_s
                C_sh_s *= inv_sx[:, None]; C_sh_s *= inv_sn[None, :]; C_sh += C_sh_s
            del C_ss_s, C_hh_s, C_sh_s

        mu_self_all[s] = cp.asnumpy(mu_x_s)
        sx_self_all[s] = cp.asnumpy(sx_s)
        mu_nbr_all[s]  = cp.asnumpy(mu_n_s)
        sn_nbr_all[s]  = cp.asnumpy(sn_s)

    if _is_global:
        # mu_*_all are small host arrays, so the merge runs on the CPU in
        # float64 and only the (g x g) between-sample term is uploaded.
        mu_x_g, dx, w_s, n_total = _chan_global_means(mu_self_all, n_keep_all)
        mu_n_g, dn, _, _         = _chan_global_means(mu_nbr_all,  n_keep_all)
        G_ss += cp.asarray((w_s[:, None] * dx).T @ dx)
        G_sh += cp.asarray((w_s[:, None] * dx).T @ dn)
        G_hh += cp.asarray((w_s[:, None] * dn).T @ dn)
        sx_g = _std_from_scatter(cp.asnumpy(cp.diag(G_ss)), n_total)
        sn_g = _std_from_scatter(cp.asnumpy(cp.diag(G_hh)), n_total)
        sx_g_gpu = cp.asarray(sx_g); sn_g_gpu = cp.asarray(sn_g)
        # One at a time, freeing each fp64 block as its fp32 image is made.
        C_ss = ((G_ss / sx_g_gpu[:, None]) / sx_g_gpu[None, :]).astype(cp.float32)
        del G_ss
        C_sh = ((G_sh / sx_g_gpu[:, None]) / sn_g_gpu[None, :]).astype(cp.float32)
        del G_sh
        C_hh = ((G_hh / sn_g_gpu[:, None]) / sn_g_gpu[None, :]).astype(cp.float32)
        del G_hh
        cp.get_default_memory_pool().free_all_blocks()
        mu_self_all[:] = mu_x_g.astype(np.float32)
        sx_self_all[:] = sx_g.astype(np.float32)
        mu_nbr_all[:]  = mu_n_g.astype(np.float32)
        sn_nbr_all[:]  = sn_g.astype(np.float32)

    C_ss *= scale_own ** 2
    C_hh *= scale_nbr ** 2
    C_sh *= scale_own * scale_nbr

    C = cp.empty((n_feat, n_feat), dtype=cp.float32)
    C[:n_self, :n_self] = C_ss
    C[:n_self, n_self:] = C_sh
    C[n_self:, :n_self] = C_sh.T
    C[n_self:, n_self:] = C_hh

    return C, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all


def _pca_gram_gpu_asym(X_csr_self, X_csr_nbr, W, lambda_val,
                                    n_comps, sample_slices,
                                    chunk_size=20_000,
                                    input_zarr=None, n_genes=None, gene_indices=None,
                                    max_tile_nnz=800_000_000, n_tiles=None,
                                    spatial_coords=None, W_agf=None,
                                    subset_idx=None,
                                    self_rel=None, nbr_rel=None,
                                    zscore='per_batch'):
    """BANKSY PCA via single-pass GPU covariance + cuSOLVER eigh.
    Requires input_zarr (zarr-streaming mode only). Fuses stats + covariance into
    one zarr read per sample. Recovery step identical to gram_gpu.
    Oversized samples (nnz > max_tile_nnz) are automatically spatially tiled on GPU.
    When W_agf is not None, adds the M=1 AGF block (3g features total).
    """
    import cupy as cp
    import cupyx.scipy.sparse as csp
    import rmm
    from rmm.allocators.cupy import rmm_cupy_allocator

    if input_zarr is None:
        pass   # in-memory X is supported; see _zarr_mode below

    import os as _os
    _use_pool   = _os.environ.get('BANKSY_RMM_POOL', 'false').lower() == 'true'
    _pool_bytes = int(_os.environ.get('BANKSY_RMM_POOL_GB', '0')) * 1024**3 or None
    rmm.reinitialize(managed_memory=False, pool_allocator=_use_pool,
                     initial_pool_size=_pool_bytes if _use_pool else None, devices=0)
    cp.cuda.set_allocator(rmm_cupy_allocator)

    _zarr_mode = input_zarr is not None
    if _zarr_mode:
        n_load  = len(gene_indices) if gene_indices is not None else n_genes
        n_self  = len(self_rel) if self_rel is not None else n_load
        n_nbr   = len(nbr_rel)  if nbr_rel  is not None else n_load
    else:
        # In-memory: run_banksy_pca already split adata into two matrices, so
        # asymmetry arrives as X_csr_self vs X_csr_nbr rather than as column
        # positions, and self_rel / nbr_rel are both None.
        n_load  = X_csr_nbr.shape[1]
        n_self  = X_csr_self.shape[1]
        n_nbr   = X_csr_nbr.shape[1]
    n_cells = sample_slices[-1][1]

    # Subset mode (spec 1.3): W and the zarr stay FULL-object. We only narrow
    # which cells are treated as cells to embed; every tile still pulls its
    # exact halo from the full data, so H0 = W[keep] @ X_full and cells
    # filtered out upstream keep contributing to their neighbours.
    keep_locals = sub_slices = None
    if subset_idx is not None:
        active_slices, keep_locals, sub_slices, _ = _partition_subset_by_sample(
            sample_slices, subset_idx)
        n_skipped = len(sample_slices) - len(active_slices)
        sample_slices = active_slices
        n_cells_out = int(len(subset_idx))
        print(f"  subset: {n_cells_out} of {n_cells} cells kept across "
              f"{len(sample_slices)} samples"
              + (f" ({n_skipped} sample(s) have no kept cells, skipped)"
                 if n_skipped else ""), flush=True)
    else:
        n_cells_out = n_cells
    n_agf   = n_nbr if W_agf is not None else 0   # AGF spans genes_nbr
    n_feat  = n_self + n_nbr + n_agf
    scale_own = float(np.sqrt(1.0 - lambda_val))
    scale_nbr = float(np.sqrt(lambda_val))
    if W_agf is not None:
        scale_h0 = float(np.sqrt((2.0 / 3.0) * lambda_val))
        scale_a  = float(np.sqrt((1.0 / 3.0) * lambda_val))

    print(f"\n  Building BANKSY covariance ({n_feat}×{n_feat}) GPU 1-pass ...", flush=True)
    _mon_cov = MemMonitor(interval=0.5).start()
    cov_result = _build_banksy_cov_zarr_gpu(
        input_zarr, n_genes, W, sample_slices,
        lambda_val, chunk_size, gene_indices=gene_indices,
        max_tile_nnz=max_tile_nnz, n_tiles=n_tiles, spatial_coords=spatial_coords,
        W_agf=W_agf, keep_locals=keep_locals,
        self_rel=self_rel, nbr_rel=nbr_rel, zscore=zscore,
        X_csr_self=X_csr_self, X_csr_nbr=X_csr_nbr,
    )
    _mon_cov.stop()
    print(f"  Cov built.  peak_rss={_mon_cov.peak_rss:.2f} GB", flush=True)

    if W_agf is not None:
        C_gpu, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all, mu_agf_all, sa_agf_all = cov_result
    else:
        C_gpu, mu_self_all, sx_self_all, mu_nbr_all, sn_nbr_all = cov_result

    print(f"  eigh (cuSOLVER) on ({n_feat}×{n_feat}) ...", flush=True)
    _mon_eig = MemMonitor(interval=0.5).start()
    eigenvalues_gpu, U_feat_gpu = cp.linalg.eigh(C_gpu)
    _mon_eig.stop()
    total_var = float(cp.trace(C_gpu)) / n_cells_out
    del C_gpu

    eigenvalues = np.maximum(cp.asnumpy(eigenvalues_gpu[::-1][:n_comps]), 0.0)
    U_feat_gpu  = cp.flip(U_feat_gpu, axis=1)[:, :n_comps].astype(cp.float32)

    if W_agf is None:
        U1_gpu = U_feat_gpu[:n_self, :] * scale_own
        U2_gpu = U_feat_gpu[n_self:, :] * scale_nbr
    else:
        U1_gpu = U_feat_gpu[:n_self, :]              * scale_own
        U2_gpu = U_feat_gpu[n_self:n_self+n_nbr, :] * scale_h0
        U3_gpu = U_feat_gpu[n_self+n_nbr:, :]       * scale_a

    # Zero-padding U into the LOADED panel's column space makes
    #     X_loaded @ U_pad  ==  X_loaded[:, rel] @ U
    # bit for bit, so asymmetric recovery needs no second sparse matrix on
    # the GPU -- only an (n_load x n_comps) dense array, ~1 MB at 5k x 50.
    # Two kinds of asymmetry reach recovery:
    #   zarr / shared load  -> self_rel into the loaded matrix; handled by
    #                          zero-padding U1s, so NO second upload.
    #   in-memory asymmetric -> X_csr_self is a separate matrix, so the only
    #                          option is to upload its rows for this sample.
    _sep_self = (input_zarr is None and X_csr_self is not None
                 and X_csr_self is not X_csr_nbr)
    self_rel_gpu = None if self_rel is None else cp.asarray(self_rel)
    nbr_rel_gpu  = None if nbr_rel  is None else cp.asarray(nbr_rel)

    def _pad(U, rel_gpu):
        if rel_gpu is None:
            return U
        out = cp.zeros((n_load, U.shape[1]), dtype=U.dtype)
        out[rel_gpu, :] = U
        return out

    print(f"  Recovery (GPU 1-pass, vectorised): {len(sample_slices)} samples ...", flush=True)
    embeddings = np.empty((n_cells_out, n_comps), dtype=np.float32)

    for s, (start, end) in enumerate(sample_slices):
        n_s_full = end - start
        keep_s   = None if keep_locals is None else keep_locals[s]
        n_keep   = n_s_full if keep_s is None else len(keep_s)
        n_s      = n_keep
        X_s_cpu  = _sample_X_cpu(input_zarr, X_csr_nbr, start, end,
                                 n_genes, gene_indices)
        X_self_cpu = (_sample_X_self_cpu(X_s_cpu, X_csr_self, X_csr_nbr,
                                         input_zarr, start, end, keep_s,
                                         self_rel, nbr_rel)
                      if _sep_self else None)
        # maps a tile's local sample indices to rows of X_self_cpu
        _self_row_of = None
        if X_self_cpu is not None and keep_s is not None:
            _self_row_of = np.full(end - start, -1, dtype=np.int64)
            _self_row_of[keep_s] = np.arange(len(keep_s), dtype=np.int64)
        # NB: X_s_cpu is deliberately NOT narrowed to nbr_rel here. Recovery
        # keeps the full loaded width n_load and projects with zero-padded
        # U1s / U2s, so that one uploaded matrix serves both halves. Narrowing
        # it would break the X_core_gpu shapes and the a_c[:, nbr_rel] slice.
        # The covariance builders DO narrow; recovery must not.
        W_s_cpu  = _csr_diag_block(W, start, end)
        coords_s = spatial_coords[start:end] if spatial_coords is not None else None

        # Output rows for this sample. In subset mode a tile's `core` holds
        # local indices into the FULL sample, so map them to output rows.
        if keep_s is None:
            out_lo, out_hi = start, end
            row_of_local   = None
        else:
            out_lo, out_hi = sub_slices[s]
            row_of_local   = np.full(n_s_full, -1, dtype=np.int64)
            row_of_local[keep_s] = np.arange(out_lo, out_hi, dtype=np.int64)

        # Extracted once per sample and reused by both the pack below and
        # the AGF recovery branch (it used to be built twice).
        W1_s_cpu = (_csr_diag_block(W_agf, start, end)
                    if W_agf is not None else None)

        X_pack = W0_pack = W1_pack = None
        if keep_s is not None and (n_tiles is None or n_tiles <= 1):
            X_pack, W0_pack, W1_pack = _build_tile_csr(
                X_s_cpu, W_s_cpu, keep_s, W1_s_cpu)
            needs_tiling = (
                (X_pack.nnz > max_tile_nnz)
                or (X_pack.nnz >= np.iinfo(np.int32).max)
                or (W0_pack.nnz >= np.iinfo(np.int32).max)
                or (W1_pack is not None and W1_pack.nnz >= np.iinfo(np.int32).max)
            )
            if needs_tiling:
                del X_pack, W0_pack, W1_pack
                X_pack = W0_pack = W1_pack = None
        else:
            needs_tiling = (
                (n_tiles is not None and n_tiles > 1)
                or (X_s_cpu.nnz > max_tile_nnz)
                or (X_s_cpu.nnz >= np.iinfo(np.int32).max)
            )

        sx     = cp.asarray(sx_self_all[s])
        sn     = cp.asarray(sn_nbr_all[s])
        mu_x_s = cp.asarray(mu_self_all[s])
        mu_n_s = cp.asarray(mu_nbr_all[s])

        U1s = U1_gpu / sx[:, None]
        U2s = U2_gpu / sn[:, None]

        if W_agf is None:
            offset = mu_x_s @ U1s + mu_n_s @ U2s

            if not needs_tiling:
                if keep_s is None:
                    X_s_gpu = _upload_csr_int32_gpu(X_s_cpu); del X_s_cpu
                    W_s_gpu = _upload_csr_int32_gpu(W_s_cpu); del W_s_cpu
                    X_core_gpu = X_s_gpu
                else:
                    del X_s_cpu, W_s_cpu
                    X_s_gpu = _upload_csr_int32_gpu(X_pack); del X_pack
                    W_s_gpu = _upload_csr_int32_gpu(W0_pack); del W0_pack
                    core_nnz = int(X_s_gpu.indptr[n_keep].get())
                    X_core_gpu = csp.csr_matrix(
                        (X_s_gpu.data[:core_nnz],
                         X_s_gpu.indices[:core_nnz],
                         X_s_gpu.indptr[:n_keep + 1]),
                        shape=(n_keep, n_load),   # loaded panel width
                    )
                if X_self_cpu is not None:
                    _xs = _upload_csr_int32_gpu(X_self_cpu)
                    _self_term = _xs @ U1s
                    del _xs
                else:
                    _self_term = X_core_gpu @ _pad(U1s, self_rel_gpu)
                emb_s = (
                    _self_term - (mu_x_s @ U1s)
                    + W_s_gpu @ (X_s_gpu @ _pad(U2s, nbr_rel_gpu))
                    - (mu_n_s @ U2s)
                )
                embeddings[out_lo:out_hi, :] = cp.asnumpy(emb_s)
                del emb_s, X_core_gpu, X_s_gpu, W_s_gpu
            else:
                for core, X_tile_cpu, W_tile_cpu, _w1u in _iter_safe_spatial_tiles(
                        X_s_cpu, W_s_cpu, coords_s, max_tile_nnz, n_tiles,
                        core_indices=keep_s):
                    n_core     = len(core)
                    X_tile_gpu = _upload_csr_int32_gpu(X_tile_cpu); del X_tile_cpu
                    W_tile_gpu = _upload_csr_int32_gpu(W_tile_cpu); del W_tile_cpu
                    core_nnz   = int(X_tile_gpu.indptr[n_core].get())
                    X_core_gpu = csp.csr_matrix(
                        (X_tile_gpu.data[:core_nnz],
                         X_tile_gpu.indices[:core_nnz],
                         X_tile_gpu.indptr[:n_core + 1]),
                        shape=(n_core, n_load),   # loaded panel width
                    )
                    if X_self_cpu is not None:
                        _r = (core if _self_row_of is None
                              else _self_row_of[core])
                        _xs = _upload_csr_int32_gpu(X_self_cpu[_r])
                        _self_term = _xs @ U1s
                        del _xs
                    else:
                        _self_term = X_core_gpu @ _pad(U1s, self_rel_gpu)
                    emb_tile = (_self_term
                                + W_tile_gpu @ (X_tile_gpu
                                                @ _pad(U2s, nbr_rel_gpu))
                                - offset)
                    _rows = (start + core) if row_of_local is None else row_of_local[core]
                    embeddings[_rows, :] = cp.asnumpy(emb_tile)
                    del emb_tile, X_core_gpu, X_tile_gpu, W_tile_gpu
                del X_s_cpu, W_s_cpu

        else:
            # M=1 AGF recovery (W1_s_cpu bound at the top of the loop)
            mu_a_s   = cp.asarray(mu_agf_all[s])
            sa_s     = cp.asarray(sa_agf_all[s])
            U3s      = U3_gpu / sa_s[:, None]
            offset   = mu_x_s @ U1s + mu_n_s @ U2s + mu_a_s @ U3s

            if not needs_tiling:
                if keep_s is None:
                    X_s_gpu  = _upload_csr_int32_gpu(X_s_cpu); del X_s_cpu
                    W0_gpu   = _upload_csr_int32_gpu(W_s_cpu); del W_s_cpu
                    W1_re_gpu, W1_im_gpu = _upload_w1_split_gpu(W1_s_cpu); del W1_s_cpu
                    X_core_gpu = X_s_gpu
                else:
                    del X_s_cpu, W_s_cpu, W1_s_cpu
                    X_s_gpu = _upload_csr_int32_gpu(X_pack);  del X_pack
                    W0_gpu  = _upload_csr_int32_gpu(W0_pack); del W0_pack
                    W1_re_gpu, W1_im_gpu = _upload_w1_split_gpu(W1_pack); del W1_pack
                    core_nnz = int(X_s_gpu.indptr[n_keep].get())
                    X_core_gpu = csp.csr_matrix(
                        (X_s_gpu.data[:core_nnz],
                         X_s_gpu.indices[:core_nnz],
                         X_s_gpu.indptr[:n_keep + 1]),
                        shape=(n_keep, n_load),   # loaded panel width
                    )

                if X_self_cpu is not None:
                    _xs = _upload_csr_int32_gpu(X_self_cpu)
                    _self_term = _xs @ U1s
                    del _xs
                else:
                    _self_term = X_core_gpu @ _pad(U1s, self_rel_gpu)
                emb_s = (_self_term
                         + W0_gpu @ (X_s_gpu @ _pad(U2s, nbr_rel_gpu))
                         - offset)
                for i in range(0, n_keep, chunk_size):
                    j     = min(i + chunk_size, n_keep)
                    h1_re = (W1_re_gpu[i:j, :] @ X_s_gpu).toarray()
                    h1_im = (W1_im_gpu[i:j, :] @ X_s_gpu).toarray()
                    a_c   = cp.hypot(h1_re, h1_im, out=h1_re); del h1_im
                    if nbr_rel_gpu is not None:
                        a_c = a_c[:, nbr_rel_gpu]
                    emb_s[i:j, :] += a_c @ U3s; del a_c
                embeddings[out_lo:out_hi, :] = cp.asnumpy(emb_s)
                del emb_s, X_core_gpu, X_s_gpu, W0_gpu, W1_re_gpu, W1_im_gpu
            else:
                for core, X_tile_cpu, W0_tile_cpu, W1_tile_cpu in _iter_safe_spatial_tiles(
                        X_s_cpu, W_s_cpu, coords_s, max_tile_nnz, n_tiles,
                        W1_s_cpu=W1_s_cpu, core_indices=keep_s):
                    n_core      = len(core)
                    X_tile_gpu  = _upload_csr_int32_gpu(X_tile_cpu);  del X_tile_cpu
                    W0_tile_gpu = _upload_csr_int32_gpu(W0_tile_cpu); del W0_tile_cpu
                    W1_re_gpu, W1_im_gpu = _upload_w1_split_gpu(W1_tile_cpu); del W1_tile_cpu
                    core_nnz    = int(X_tile_gpu.indptr[n_core].get())
                    X_core_gpu  = csp.csr_matrix(
                        (X_tile_gpu.data[:core_nnz],
                         X_tile_gpu.indices[:core_nnz],
                         X_tile_gpu.indptr[:n_core + 1]),
                        shape=(n_core, n_load),   # loaded panel width
                    )
                    if X_self_cpu is not None:
                        _r = (core if _self_row_of is None
                              else _self_row_of[core])
                        _xs = _upload_csr_int32_gpu(X_self_cpu[_r])
                        _self_term = _xs @ U1s
                        del _xs
                    else:
                        _self_term = X_core_gpu @ _pad(U1s, self_rel_gpu)
                    emb_tile = (_self_term
                                + W0_tile_gpu @ (X_tile_gpu
                                                 @ _pad(U2s, nbr_rel_gpu))
                                - offset)
                    for i in range(0, n_core, chunk_size):
                        j     = min(i + chunk_size, n_core)
                        h1_re = (W1_re_gpu[i:j, :] @ X_tile_gpu).toarray()
                        h1_im = (W1_im_gpu[i:j, :] @ X_tile_gpu).toarray()
                        a_c   = cp.hypot(h1_re, h1_im, out=h1_re); del h1_im
                        if nbr_rel_gpu is not None:
                            a_c = a_c[:, nbr_rel_gpu]
                        emb_tile[i:j, :] += a_c @ U3s; del a_c
                    _rows = (start + core) if row_of_local is None else row_of_local[core]
                    embeddings[_rows, :] = cp.asnumpy(emb_tile)
                    del emb_tile, X_core_gpu, X_tile_gpu, W0_tile_gpu, W1_re_gpu, W1_im_gpu
                del X_s_cpu, W_s_cpu, W1_s_cpu

    ev  = eigenvalues / n_cells_out
    evr = eigenvalues / (total_var * n_cells_out)
    return embeddings, ev, evr


# ---------------------------------------------------------------------------
# Solver: linop_gpu
# ---------------------------------------------------------------------------

def _pca_linop_gpu_asym(X_csr_self, X_csr_nbr, W, lambda_val,
                         X_mean, X_std, nbr_mean, nbr_std, n_comps,
                         zscore, sample_slices,
                         mu_self, std_self, mu_nbr, std_nbr,
                         dtype_str='float32',
                         subset_idx=None, total_var=None):
    """subset_idx: FULL-object row indices to embed. W stays full and only
    its ROWS are sliced, so H0 = W[keep] @ X_full. See _pca_linop_cpu_asym.
    """
    import cupy as cp
    import cupyx.scipy.sparse as csp
    from cupyx.scipy.sparse.linalg import LinearOperator as CuLinOp, svds as cu_svds

    dtype    = cp.float32 if dtype_str == 'float32' else cp.float64
    np_dtype = np.float32 if dtype_str == 'float32' else np.float64
    n_cells  = X_csr_self.shape[0]
    n_self   = X_csr_self.shape[1]
    n_nbr    = X_csr_nbr.shape[1]
    scale_own = dtype(np.sqrt(1.0 - lambda_val))
    scale_nbr = dtype(np.sqrt(lambda_val))

    keep_locals = sub_slices = None
    if subset_idx is None:
        n_cells_out = n_cells
    else:
        n_cells_out = int(len(subset_idx))
        if zscore == 'per_batch':
            # sample_slices here is already the ACTIVE list from the caller.
            _, keep_locals, sub_slices, _ = _partition_subset_by_sample(
                sample_slices, subset_idx)

    if zscore == 'global':
        # W_gpu / Wt_gpu are read only here. per_batch uses per-sample
        # W_gpu_blocks / Wt_gpu_blocks, so uploading a global copy there
        # doubles W's VRAM for nothing.
        print("  Transferring W to GPU ...", flush=True)
        _W_rows    = W if subset_idx is None else W[subset_idx]   # ROWS ONLY
        W_gpu      = csp.csr_matrix(_W_rows.astype(np_dtype))
        Wt_gpu     = csp.csr_matrix(W_gpu.T)
        del _W_rows

        print("  Transferring X to GPU (global mode) ...", flush=True)
        X_self_gpu = csp.csr_matrix(
            (X_csr_self if subset_idx is None
             else X_csr_self[subset_idx]).astype(np_dtype))
        X_nbr_gpu  = csp.csr_matrix(X_csr_nbr.astype(np_dtype))
        sx         = cp.asarray((X_std    + 1e-10).astype(np_dtype))
        sn         = cp.asarray((nbr_std  + 1e-10).astype(np_dtype))
        mu_over_sx = cp.asarray((X_mean   / (X_std   + 1e-10)).astype(np_dtype))
        mu_over_sn = cp.asarray((nbr_mean / (nbr_std + 1e-10)).astype(np_dtype))
        X_mean_g   = cp.asarray(X_mean.astype(np_dtype))
        nbr_mean_g = cp.asarray(nbr_mean.astype(np_dtype))

        def matvec(v):
            v    = cp.asarray(v, dtype=dtype).ravel()
            vsum = v.sum()
            top    = (X_self_gpu.T @ v    - X_mean_g   * vsum) / sx * scale_own
            Wt_v   = Wt_gpu @ v
            bottom = (X_nbr_gpu.T  @ Wt_v - nbr_mean_g * vsum) / sn * scale_nbr
            return cp.concatenate([top, bottom])

        def rmatvec(u):
            u  = cp.asarray(u, dtype=dtype).ravel()
            u1 = u[:n_self] * scale_own
            u2 = u[n_self:] * scale_nbr
            top    = X_self_gpu @ (u1 / sx) - float(mu_over_sx @ u1)
            u2s    = u2 / sn
            bottom = W_gpu @ (X_nbr_gpu @ u2s) - float(mu_over_sn @ u2)
            return top + bottom

    else:  # per_batch — precompute block slices on GPU
        print(f"  Building {len(sample_slices)} GPU block slices ...", flush=True)
        # self block + W rows narrow to the kept cells; the nbr block stays
        # FULL so filtered-out neighbours still contribute to H0.
        def _keep(i):
            return None if keep_locals is None else keep_locals[i]
        X_self_gpu_blocks = [
            csp.csr_matrix((X_csr_self[s:e] if _keep(i) is None
                            else X_csr_self[s:e][_keep(i)]).astype(np_dtype))
            for i, (s, e) in enumerate(sample_slices)]
        X_nbr_gpu_blocks  = [csp.csr_matrix(X_csr_nbr[s:e].astype(np_dtype))
                             for s, e in sample_slices]
        W_gpu_blocks      = [
            csp.csr_matrix((W[s:e, s:e] if _keep(i) is None
                            else W[s:e, s:e][_keep(i)]).astype(np_dtype))
            for i, (s, e) in enumerate(sample_slices)]
        Wt_gpu_blocks     = [csp.csr_matrix(b.T) for b in W_gpu_blocks]
        out_slices        = (sub_slices if sub_slices is not None
                             else list(sample_slices))
        mu_self_gpu  = [cp.asarray(mu_self[s].astype(np_dtype))
                        for s in range(len(sample_slices))]
        std_self_gpu = [cp.asarray(std_self[s].astype(np_dtype))
                        for s in range(len(sample_slices))]
        mu_nbr_gpu   = [cp.asarray(mu_nbr[s].astype(np_dtype))
                        for s in range(len(sample_slices))]
        std_nbr_gpu  = [cp.asarray(std_nbr[s].astype(np_dtype))
                        for s in range(len(sample_slices))]
        def matvec(v):
            v        = cp.asarray(v, dtype=dtype).ravel()
            res_self = cp.zeros(n_self, dtype=dtype)
            res_nbr  = cp.zeros(n_nbr,  dtype=dtype)
            for s, (a, b) in enumerate(out_slices):
                v_s    = v[a:b]
                vsum_s = v_s.sum()
                sx_s   = std_self_gpu[s] + dtype(1e-10)
                sn_s   = std_nbr_gpu[s]  + dtype(1e-10)
                res_self += (X_self_gpu_blocks[s].T @ v_s
                             - mu_self_gpu[s] * vsum_s) / sx_s
                res_nbr  += (X_nbr_gpu_blocks[s].T @ (Wt_gpu_blocks[s] @ v_s)
                             - mu_nbr_gpu[s]  * vsum_s) / sn_s
            return cp.concatenate([res_self * scale_own, res_nbr * scale_nbr])

        def rmatvec(u):
            u   = cp.asarray(u, dtype=dtype).ravel()
            u1  = u[:n_self] * scale_own
            u2  = u[n_self:] * scale_nbr
            res = cp.zeros(n_cells_out, dtype=dtype)
            for s, (a, b) in enumerate(out_slices):
                sx_s = std_self_gpu[s] + dtype(1e-10)
                sn_s = std_nbr_gpu[s]  + dtype(1e-10)
                u1s  = u1 / sx_s
                u2s  = u2 / sn_s
                res[a:b] += (X_self_gpu_blocks[s] @ u1s
                             - float(mu_self_gpu[s] @ u1s))
                res[a:b] += (W_gpu_blocks[s] @ (X_nbr_gpu_blocks[s] @ u2s)
                             - float(mu_nbr_gpu[s] @ u2s))
            return res

    M_op = CuLinOp(shape=(n_self + n_nbr, n_cells_out),
                   matvec=matvec, rmatvec=rmatvec, dtype=dtype)
    print(f"  CuPy LinearOperator shape: {M_op.shape}  k={n_comps}  dtype={dtype}",
          flush=True)
    _monitor = MemMonitor(interval=0.5).start()
    _, S, Vt = cu_svds(M_op, k=n_comps)
    _monitor.stop()

    del M_op
    if zscore == 'global':
        del W_gpu, Wt_gpu, X_self_gpu, X_nbr_gpu
        del sx, sn, mu_over_sx, mu_over_sn, X_mean_g, nbr_mean_g
    else:
        del X_self_gpu_blocks, X_nbr_gpu_blocks, W_gpu_blocks, Wt_gpu_blocks
        del mu_self_gpu, std_self_gpu, mu_nbr_gpu, std_nbr_gpu
    cp.get_default_memory_pool().free_all_blocks()

    S  = cp.asnumpy(S)
    Vt = cp.asnumpy(Vt)
    idx = np.argsort(S)[::-1]
    S, Vt = S[idx], Vt[idx, :]
    embeddings = Vt.T * S
    ev   = S ** 2 / n_cells_out
    _tv  = (total_var if total_var is not None
            else n_self * (1.0 - lambda_val) + n_nbr * lambda_val)
    evr  = ev / _tv
    return embeddings, ev, evr


# ---------------------------------------------------------------------------
# Solver: dask_cpu
# ---------------------------------------------------------------------------

def _pca_dask_cpu_asym(adata, X_csr_self, X_csr_nbr, W, lambda_val,
                        X_mean, X_std, nbr_mean, nbr_std,
                        n_comps, chunk_size, zarr_dir, genes_self, genes_nbr,
                        zscore, sample_slices,
                        mu_self, std_self, mu_nbr, std_nbr,
                        input_zarr=None, gene_indices=None):
    import dask
    import dask.array as da
    import scanpy as sc

    if input_zarr is not None and zscore == 'per_batch':
        # zarr-streaming v2: X_sample cached per sample (1 zarr read per sample
        # instead of 1 per sub-chunk). Requires synchronous scheduler.
        n_genes = mu_self.shape[1]
        _zarr_sample_cache.clear()
        banksy_dask = _build_banksy_dask_asym_persample_zarr_v2(
            input_zarr, n_genes, W, lambda_val,
            mu_self, std_self, mu_nbr, std_nbr, sample_slices,
            chunk_size=chunk_size, gene_indices=gene_indices,
        )
    elif input_zarr is not None and zscore == 'global':
        n_genes = len(X_mean)
        _zarr_sample_cache.clear()
        banksy_dask = _build_banksy_dask_asym_global_zarr(
            input_zarr, n_genes, W, lambda_val,
            X_mean, X_std, nbr_mean, nbr_std, sample_slices,
            chunk_size=chunk_size, gene_indices=gene_indices,
        )
    elif zscore == 'global':
        banksy_dask = _build_banksy_dask_asym(
            X_csr_self, X_csr_nbr, W, lambda_val,
            X_mean, X_std, nbr_mean, nbr_std, chunk_size,
        )
    else:
        banksy_dask = _build_banksy_dask_asym_persample(
            X_csr_self, X_csr_nbr, W, lambda_val,
            mu_self, std_self, mu_nbr, std_nbr, sample_slices,
            chunk_size=chunk_size,
        )

    if zarr_dir is not None:
        print(f"  Writing BANKSY zarr to {zarr_dir} ...", flush=True)
        banksy_dask.to_zarr(zarr_dir, overwrite=True)
        banksy_dask = da.from_zarr(zarr_dir)

    banksy_adata = _make_banksy_adata_asym(adata, genes_self, genes_nbr, banksy_dask)
    dask.config.set(scheduler='synchronous')
    _monitor = MemMonitor(interval=0.5).start()
    sc.pp.pca(banksy_adata, n_comps=n_comps, svd_solver='covariance_eigh')
    _monitor.stop()

    pcs = np.array(banksy_adata.obsm['X_pca'])
    ev  = np.array(banksy_adata.uns['pca']['variance'])
    evr = np.array(banksy_adata.uns['pca']['variance_ratio'])
    return pcs, ev, evr


# ---------------------------------------------------------------------------
# Solver: dask_gpu
# ---------------------------------------------------------------------------

def _pca_dask_gpu_asym(adata, X_csr_self, X_csr_nbr, W, lambda_val,
                        X_mean, X_std, nbr_mean, nbr_std,
                        n_comps, chunk_size, genes_self, genes_nbr,
                        zscore, sample_slices,
                        mu_self, std_self, mu_nbr, std_nbr,
                        input_zarr=None, gene_indices=None):
    import gc
    import cupy as cp
    import rapids_singlecell as rsc
    import rmm
    from rmm.allocators.cupy import rmm_cupy_allocator
    import dask

    rmm.reinitialize(managed_memory=False, pool_allocator=False, devices=0)
    cp.cuda.set_allocator(rmm_cupy_allocator)

    if input_zarr is not None and zscore == 'per_batch':
        n_genes = mu_self.shape[1]
        _zarr_sample_cache.clear()
        banksy_dask = _build_banksy_dask_asym_persample_zarr_v2(
            input_zarr, n_genes, W, lambda_val,
            mu_self, std_self, mu_nbr, std_nbr, sample_slices,
            chunk_size=chunk_size, gene_indices=gene_indices,
        )
    elif input_zarr is not None and zscore == 'global':
        n_genes = len(X_mean)
        _zarr_sample_cache.clear()
        banksy_dask = _build_banksy_dask_asym_global_zarr(
            input_zarr, n_genes, W, lambda_val,
            X_mean, X_std, nbr_mean, nbr_std, sample_slices,
            chunk_size=chunk_size, gene_indices=gene_indices,
        )
    elif zscore == 'global':
        banksy_dask = _build_banksy_dask_asym(
            X_csr_self, X_csr_nbr, W, lambda_val,
            X_mean, X_std, nbr_mean, nbr_std, chunk_size,
        )
    else:
        banksy_dask = _build_banksy_dask_asym_persample(
            X_csr_self, X_csr_nbr, W, lambda_val,
            mu_self, std_self, mu_nbr, std_nbr, sample_slices,
            chunk_size=chunk_size,
        )

    banksy_adata = _make_banksy_adata_asym(adata, genes_self, genes_nbr, banksy_dask)
    dask.config.set(scheduler='synchronous')
    rsc.get.anndata_to_GPU(banksy_adata)

    _monitor = MemMonitor(interval=0.5).start()
    rsc.pp.pca(banksy_adata, n_comps=n_comps, svd_solver='covariance_eigh',
               zero_center=False)
    _monitor.stop()

    pca_result = banksy_adata.obsm['X_pca']
    if hasattr(pca_result, 'compute'):
        pca_result = pca_result.compute()
    if isinstance(pca_result, cp.ndarray):
        pca_result = cp.asnumpy(pca_result)
    pcs = np.array(pca_result)

    evr_raw = banksy_adata.uns['pca']['variance_ratio']
    if isinstance(evr_raw, cp.ndarray):
        evr_raw = cp.asnumpy(evr_raw)
    evr = np.array(evr_raw)

    ev_raw = banksy_adata.uns['pca'].get('variance', np.zeros_like(evr))
    if hasattr(ev_raw, 'compute'):
        ev_raw = ev_raw.compute()
    if isinstance(ev_raw, cp.ndarray):
        ev_raw = cp.asnumpy(ev_raw)
    ev = np.array(ev_raw)

    del banksy_adata, banksy_dask
    cp.get_default_memory_pool().free_all_blocks()
    gc.collect()
    return pcs, ev, evr


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_banksy_pca(adata, W,
                       genes_self=None,
                       genes_nbr=None,
                       lambda_val=0.2,
                       n_comps=50,
                       chunk_size=50_000,
                       zscore='global',
                       batch_key='sample',
                       solver='linop_cpu',
                       dtype='float32',
                       zarr_dir=None,
                       input_zarr=None,
                       linop_svd_solver='propack',
                       gene_indices=None,
                       max_tile_nnz=800_000_000,
                       n_tiles=None,
                       W_agf=None,
                       subset_idx=None):
    """BANKSY PCA with independent gene filters, optional per-sample Z-scoring,
    and multiple solver backends.

    Parameters
    ----------
    adata : AnnData (n_cells, n_all_genes)
        Normalized, log1p'd. Cell order must match W rows/cols.
        When zscore='per_batch', must be sorted by batch_key (contiguous
        per sample) — as returned by prepare_multi_adata / _build_W_block.
    W : scipy sparse (n_cells, n_cells)
        Block-diagonal spatial weight matrix.
    genes_self : array-like of str, or None
        Gene names for X_self. None = all genes.
    genes_nbr : array-like of str, or None
        Gene names for X_nbr (H0 = W @ X_nbr). None = all genes.
    lambda_val : float
    n_comps : int
    chunk_size : int
        Row-chunk size for streaming H0 mean/std (linop solvers) or dask chunks.
    zscore : 'global' or 'per_batch'
        'global'     — mean/std across all cells (default).
        'per_batch' — mean/std within each sample independently.
    batch_key : str
        obs column identifying samples. Used only when zscore='per_batch'.
    solver : str
        One of: 'linop_cpu', 'linop_gpu', 'dask_cpu', 'dask_gpu'.
    dtype : str
        'float32' or 'float64'. GPU solvers only.
    zarr_dir : str or None
        If set, dask_cpu solver caches the BANKSY matrix to this zarr path
        before PCA (avoids recomputing the dask graph twice).
    input_zarr : str or None
        If set, dask_cpu+per_batch: X is read directly from this zarr inside
        each dask task — adata.X is never needed. Keeps peak RAM ~constant
        regardless of n_cells. Only valid with zscore='per_batch'.

    subset_idx : array-like of int or bool, or None
        Round-2 subclustering. Strictly increasing full-object row indices
        of the cells to KEEP. adata, W and input_zarr must all still cover
        the FULL object.

        The neighbourhood is preserved: per sample the solver takes
        W_s[keep_s] -- rows only, every column kept -- and multiplies it
        against the full X_s, so cells filtered out in a previous round
        still contribute their expression to H0 (and to |H1| under AGF) and
        every row of W still sums to 1. Cutting W's columns instead would
        drop those neighbours and leave boundary cells with row sums < 1,
        or 0 for isolated cells.

        Means, standard deviations, the Gram covariance, eigenvalues and
        EVR are computed over the len(subset_idx) kept cells only. Samples
        with no kept cells are skipped. Returned embeddings have shape
        (len(subset_idx), n_comps), aligned 1-to-1 with subset_idx.

    Returns
    -------
    embeddings : ndarray (n_cells_out, n_comps)
        n_cells_out = len(subset_idx) when subsetting, else n_cells.
    explained_variance : ndarray (n_comps,)
    explained_variance_ratio : ndarray (n_comps,)
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got '{solver}'")
    if zscore not in ('global', 'per_batch'):
        raise ValueError(f"zscore must be 'global' or 'per_batch', got '{zscore}'")
    if W_agf is not None:
        _agf_solvers = ('gram_cpu', 'gram_gpu')
        if solver not in _agf_solvers:
            raise NotImplementedError(
                f"W_agf (M=1 AGF) requires solver in {_agf_solvers}, got '{solver}'"
            )


    # subset_idx indexes the FULL object, so it is validated against adata,
    # and W must still be full-shape -- a pre-cut W is the bug this replaces.
    subset_idx = _normalize_subset_idx(subset_idx, len(adata))
    if subset_idx is not None:
        if W.shape[0] != len(adata) or W.shape[1] != len(adata):
            raise ValueError(
                f"subset_idx requires the FULL-object W: expected "
                f"({len(adata)}, {len(adata)}), got {W.shape}. Do not cut W "
                f"before calling; rows are sliced per sample internally and "
                f"the columns must stay so filtered-out neighbours still "
                f"contribute to H0."
            )
        if W_agf is not None and W_agf.shape[0] != len(adata):
            raise ValueError(
                f"subset_idx requires the FULL-object W_agf: expected "
                f"{len(adata)} rows, got {W_agf.shape[0]}"
            )
        if solver in ('dask_cpu', 'dask_gpu'):
            raise NotImplementedError(
                "subset_idx is supported for gram_{cpu,gpu} and "
                "linop_{cpu,gpu}, not dask_*"
            )

    spatial_coords = (np.asarray(adata.obsm['spatial'])
                      if 'spatial' in adata.obsm else None)

    # gram solvers absorb stats computation — no separate stats pass needed.
    _gram_solvers = ('gram_cpu', 'gram_gpu')

    # When input_zarr is set for dask_{cpu,gpu}, X is never loaded into RAM.
    # Covers both per_batch (persample_zarr_v2) and global (global_zarr) paths.
    _use_zarr_x = (input_zarr is not None
                   and solver in ('dask_cpu', 'dask_gpu', 'gram_cpu', 'gram_gpu'))

    if _use_zarr_x:
        import zarr as _zarr_mod
        # pandas 3 / anndata 0.13 store var/_index as a group with a
        # 'values' array rather than an array, so read X's own shape first
        # and only fall back to var/_index.
        _z_meta = _zarr_mod.open_group(input_zarr, mode='r')
        _x_node = _z_meta['X']
        if 'shape' in _x_node.attrs:
            n_genes_zarr = int(_x_node.attrs['shape'][1])
        elif hasattr(_x_node, 'shape') and len(getattr(_x_node, 'shape', ())) == 2:
            n_genes_zarr = int(_x_node.shape[1])
        else:
            _vi = _z_meta['var/_index']
            n_genes_zarr = int(_vi['values'].shape[0] if 'values' in _vi
                               else _vi.shape[0])
        del _z_meta, _x_node
        n_cells = len(adata)
        # The gram solvers express asymmetry as two sets of column positions
        # into the SINGLE matrix loaded per sample, so genes_self != genes_nbr
        # costs one column-slice for the self block and nothing at all when
        # genes_nbr is None (the --n_hvg_self case).
        if solver in _gram_solvers:
            (gene_indices, _self_rel, _nbr_rel,
             n_self, n_nbr) = _resolve_zarr_gene_sets(
                adata, input_zarr, n_genes_zarr,
                genes_self=genes_self, genes_nbr=genes_nbr,
                gene_indices=gene_indices,
            )
            if n_self != n_nbr:
                print(f"  asymmetric gene sets: n_self={n_self} "
                      f"n_nbr={n_nbr} (loaded "
                      f"{len(gene_indices) if gene_indices is not None else n_genes_zarr}"
                      f" columns/sample)", flush=True)
        else:
            # dask_{cpu,gpu} still require a symmetric gene_indices
            if genes_self is not None or genes_nbr is not None:
                raise ValueError(
                    f"solver={solver!r} with input_zarr does not support "
                    f"asymmetric genes_self/genes_nbr; use gram_gpu, "
                    f"gram_cpu, or linop_*")
            _self_rel = _nbr_rel = None
            n_self  = (len(gene_indices) if gene_indices is not None
                       else n_genes_zarr)
            n_nbr   = n_self
        X_csr_self = X_csr_nbr = None
        _fp = np.float32
    else:
        _self_rel = _nbr_rel = None
        _X_self = adata[:, genes_self].X if genes_self is not None else adata.X
        _X_nbr  = adata[:, genes_nbr].X if genes_nbr is not None else adata.X
        # tocsr(copy=False) returns self when already CSR — no copy of bulk data.
        # sparse.csr_matrix(A) ALWAYS copies in scipy 1.17+ (confirmed); avoid it here.
        X_csr_self = (_X_self.tocsr(copy=False) if sparse.issparse(_X_self)
                      else sparse.csr_matrix(_X_self))
        if not np.issubdtype(X_csr_self.dtype, np.floating):
            X_csr_self = X_csr_self.astype(np.float64)
        # Preserve float32 input (saves ~100 GB at 100M+ cells vs float64 upcast).
        _fp = np.float32 if X_csr_self.dtype == np.float32 else np.float64
        # Share when genes_self == genes_nbr — avoids a second no-copy wrapper or conversion.
        if _X_nbr is _X_self:
            X_csr_nbr = X_csr_self
        else:
            X_csr_nbr = (_X_nbr.tocsr(copy=False) if sparse.issparse(_X_nbr)
                         else sparse.csr_matrix(_X_nbr))
            if not np.issubdtype(X_csr_nbr.dtype, np.floating):
                X_csr_nbr = X_csr_nbr.astype(np.float64)
        del _X_self, _X_nbr
        n_cells = X_csr_self.shape[0]
        n_self  = X_csr_self.shape[1]
        n_nbr   = X_csr_nbr.shape[1]


    n_agf_feat = n_nbr if W_agf is not None else 0   # AGF spans genes_nbr
    n_cells_eff = len(subset_idx) if subset_idx is not None else n_cells
    n_comps = min(n_comps, min(n_cells_eff, n_self + n_nbr + n_agf_feat) - 1)

    print(f"[run_banksy_pca] solver={solver}  lambda={lambda_val}  "
          f"n_comps={n_comps}  n_self={n_self}  n_nbr={n_nbr}  zscore={zscore}"
          f"  input_zarr={'yes' if _use_zarr_x else 'no'}"
          + (f"  subset={n_cells_eff:,}/{n_cells:,} cells"
             if subset_idx is not None else ""),
          flush=True)

    # ------------------------------------------------------------------
    # Compute stats
    # ------------------------------------------------------------------

    X_mean = X_std = nbr_mean = nbr_std = None
    sample_slices = mu_self = std_self = mu_nbr = std_nbr = None
    _total_var = None      # exact trace(C)/n for linop; None -> nominal

    if zscore == 'global' and solver in _gram_solvers:
        # The gram solvers reach global z-scoring with Chan's parallel merge
        # inside their single pass, so no separate stats pass runs at all.
        # sample_slices is still built so X is streamed one sample at a time;
        # without a batch_key the whole object is one block.
        if batch_key in adata.obs.columns:
            sample_slices = _get_sample_slices(adata, batch_key)
        else:
            sample_slices = [(0, n_cells)]
            print(f"  zscore='global' with no batch_key='{batch_key}' in obs: "
                  f"treating all {n_cells} cells as one block", flush=True)
        print(f"1-pass solver: global z-score via Chan merge over "
              f"{len(sample_slices)} block(s) — no separate stats pass",
              flush=True)
        # subset_idx is partitioned inside _pca_gram_{cpu,gpu}_asym; doing it
        # here as well would just repeat the work.
    elif zscore == 'global':
        if _use_zarr_x:
            sample_slices = _get_sample_slices(adata, batch_key)
            print(f"Computing global stats from zarr ({len(sample_slices)} samples) ...",
                  flush=True)
            (X_mean, X_std, nbr_mean, nbr_std,
             _sx_raw_g, _sn_raw_g) = _global_stats_from_zarr(
                input_zarr, n_genes_zarr, W, sample_slices, chunk_size,
                gene_indices=gene_indices,
            )
        else:
            print("Computing X_self mean/std (global) ...", flush=True)
            # In subset mode the global statistics must describe the cells
            # being embedded, not the whole cohort: the linop solvers slice
            # X_csr_self[subset_idx] and W[subset_idx] in global mode, so
            # centring them on full-object means would be inconsistent.
            # W's ROWS only -- _nbr_mean_std divides by W.shape[0], and the
            # columns must stay to keep the halo in H0.
            X_mean, X_std = _sparse_mean_std(
                X_csr_self if subset_idx is None else X_csr_self[subset_idx])
            print(f"Streaming H0_nbr mean/std (global, chunk_size={chunk_size}) ...",
                  flush=True)
            nbr_mean, nbr_std = _nbr_mean_std(
                W if subset_idx is None else W[subset_idx], X_csr_nbr,
                chunk_size)
            _sx_raw_g, _sn_raw_g = X_std.copy(), nbr_std.copy()
        # trace(C)/n_total in closed form: a gene contributes
        # (std/(std+1e-10))**2 -- 1 when informative, exactly 0 when constant.
        # linop's nominal n_self*(1-lam) + n_nbr*lam counts constant genes as
        # full variance, so without this its evr disagrees with gram's.
        _rx = _sx_raw_g / (_sx_raw_g + 1e-10)
        _rn = _sn_raw_g / (_sn_raw_g + 1e-10)
        _total_var = (float((1.0 - lambda_val) * np.sum(_rx ** 2))
                      + float(lambda_val * np.sum(_rn ** 2)))
    else:
        if batch_key not in adata.obs.columns:
            raise ValueError(
                f"batch_key='{batch_key}' not found in obs. "
                f"Available: {list(adata.obs.columns)}"
            )
        sample_slices = _get_sample_slices(adata, batch_key)
        # linop needs the same partition the gram solvers build internally.
        if subset_idx is not None and solver not in _gram_solvers:
            _active, _keep_locals, _sub_slices, _ = _partition_subset_by_sample(
                sample_slices, subset_idx)
            _n_skipped = len(sample_slices) - len(_active)
            sample_slices = _active
            print(f"  subset: {len(subset_idx)} of {len(adata)} cells kept "
                  f"across {len(sample_slices)} samples"
                  + (f" ({_n_skipped} sample(s) have no kept cells, skipped)"
                     if _n_skipped else ""), flush=True)
        else:
            _keep_locals = _sub_slices = None
        n_samples     = len(sample_slices)
        if solver in _gram_solvers:
            print(f"1-pass solver: skipping separate stats pass ({n_samples} samples) ...",
                  flush=True)
        else:
            print(f"Computing per-sample stats ({n_samples} samples) ...", flush=True)
            if _use_zarr_x:
                (mu_self, std_self, mu_nbr, std_nbr,
                 _n_keep_ps, _sx_raw, _sn_raw) = _per_batch_stats_from_zarr(
                    input_zarr, n_genes_zarr, W, sample_slices, chunk_size,
                    gene_indices=gene_indices, keep_locals=_keep_locals,
                )
            else:
                (mu_self, std_self, mu_nbr, std_nbr,
                 _n_keep_ps, _sx_raw, _sn_raw) = _per_batch_stats(
                    X_csr_self, X_csr_nbr, W, sample_slices, chunk_size,
                    keep_locals=_keep_locals,
                )
            # Exact total_var, matching gram's trace(C) / n_cells_out even
            # when a gene is constant within a sample.
            _n_out = int(_n_keep_ps.sum())
            _total_var = _per_batch_total_var(_sx_raw, _sn_raw, _n_keep_ps,
                                              lambda_val, _n_out)

    # ------------------------------------------------------------------
    # Dispatch to solver
    # ------------------------------------------------------------------

    if solver == 'linop_cpu':
        return _pca_linop_cpu_asym(
            X_csr_self, X_csr_nbr, W, lambda_val,
            X_mean, X_std, nbr_mean, nbr_std, n_comps,
            zscore, sample_slices, mu_self, std_self, mu_nbr, std_nbr,
            fp_dtype=_fp,
            linop_svd_solver=linop_svd_solver,
            subset_idx=subset_idx,
            total_var=_total_var,
        )

    if solver == 'linop_gpu':
        return _pca_linop_gpu_asym(
            X_csr_self, X_csr_nbr, W, lambda_val,
            X_mean, X_std, nbr_mean, nbr_std, n_comps,
            zscore, sample_slices, mu_self, std_self, mu_nbr, std_nbr,
            dtype_str=dtype,
            subset_idx=subset_idx,
            total_var=_total_var,
        )

    if solver == 'dask_cpu':
        return _pca_dask_cpu_asym(
            adata, X_csr_self, X_csr_nbr, W, lambda_val,
            X_mean, X_std, nbr_mean, nbr_std,
            n_comps, chunk_size, zarr_dir, genes_self, genes_nbr,
            zscore, sample_slices, mu_self, std_self, mu_nbr, std_nbr,
            input_zarr=input_zarr, gene_indices=gene_indices,
        )

    if solver == 'dask_gpu':
        return _pca_dask_gpu_asym(
            adata, X_csr_self, X_csr_nbr, W, lambda_val,
            X_mean, X_std, nbr_mean, nbr_std,
            n_comps, chunk_size, genes_self, genes_nbr,
            zscore, sample_slices, mu_self, std_self, mu_nbr, std_nbr,
            input_zarr=input_zarr, gene_indices=gene_indices,
        )

    if solver == 'gram_cpu':
        return _pca_gram_cpu_asym(
            X_csr_self, X_csr_nbr, W, lambda_val,
            n_comps, sample_slices,
            chunk_size=chunk_size, fp_dtype=_fp,
            input_zarr=input_zarr if _use_zarr_x else None,
            n_genes=n_genes_zarr if _use_zarr_x else None,
            gene_indices=gene_indices,
            W_agf=W_agf,
            subset_idx=subset_idx,
            self_rel=_self_rel, nbr_rel=_nbr_rel,
            zscore=zscore,
        )

    if solver == 'gram_gpu':
        return _pca_gram_gpu_asym(
            X_csr_self, X_csr_nbr, W, lambda_val,
            n_comps, sample_slices,
            chunk_size=chunk_size,
            input_zarr=input_zarr if _use_zarr_x else None,
            n_genes=n_genes_zarr if _use_zarr_x else None,
            gene_indices=gene_indices,
            max_tile_nnz=max_tile_nnz, n_tiles=n_tiles,
            spatial_coords=spatial_coords,
            W_agf=W_agf,
            subset_idx=subset_idx,
            self_rel=_self_rel, nbr_rel=_nbr_rel,
            zscore=zscore,
        )

