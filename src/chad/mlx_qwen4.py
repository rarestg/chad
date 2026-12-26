"""Loader for quantized MLX safetensors checkpoints of Qwen4-35B-A3B with
SSD-offloaded PLE n-gram tables and native MTP speculative drafting.

Designed for 32 GB Apple Silicon Macs running 4-bit MLX Qwen4-35B-A3B checkpoints
such as `rapid-mlx/Qwen4-35B-A3B-4bit-MTP` (~19.7 GB active weights + ~0.46 GB MTP
in RAM, ~10.7 GiB PLE n-gram table kept on SSD):

* The 16 per-head PLE n-gram tables (~10.7 GiB) are never loaded into Metal RAM.
  `DiskMLXPLETable` opens the safetensors shards with `F_NOCACHE` on macOS (0 MB
  Unified Buffer Cache creep) and gathers rows via parallel 4 KiB-aligned `pread()`
  behind a bounded in-RAM two-generation hot-row cache.
* After loading the resident backbone and MTP tensors, `ubc_evict` releases the
  duplicate OS page-cache mirror of the safetensors shards via `msync(MS_INVALIDATE)`.
* If the checkpoint includes `model-mtp.safetensors` (or `mtp.*` weights), a
  `SplitMTP` block (`fc_embedding` + `fc_hidden`, matching the MLX checkpoint layout)
  is attached to `gguf_qwen4`'s `DraftingModel` so chad's MTP speculative decoding,
  compiled decode fast path, `DraftHead` vocab slice, `Rewind` rollback, and 8-bit
  sparse KV cache all work identically to the GGUF path.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import fcntl
import glob
import json
import os
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional, cast

from . import config, gguf_qwen4
from .diag import log

if TYPE_CHECKING:
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

_QWEN4_MODEL_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text", "qwen4_exp"})
_DTYPES = {"U32": "<u4", "BF16": "<u2", "F16": "<f2", "F32": "<f4", "U8": "u1"}
_PLE_META = (
    "ple_embedding.layer_multipliers",
    "ple_embedding.ngram_heads_vocab_sizes",
    "ple_embedding.ngram_heads_offsets",
)
_FOLD_ONE = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)

# Default 4-bit MLX Qwen4-35B-A3B checkpoint with bundled MTP drafter and PLE table.
DEFAULT_HF_MODEL = "rapid-mlx/Qwen4-35B-A3B-4bit-MTP"
DEFAULT_DOWNLOAD_GB = 31.8

# Default bounded RAM cache for hot PLE n-gram rows (MiB). Set CHAD_PLE_CACHE_MB=0
# to disable row caching and test pure F_NOCACHE SSD reads.
DEFAULT_PLE_CACHE_MB = 64

# Darwin mmap/msync constants for UBC eviction after weight load.
_PROT_READ = 0x01
_MAP_SHARED = 0x0001
_MS_INVALIDATE = 0x0002
_MMAP_FAILED = ctypes.c_void_p(-1).value
_F_NOCACHE = 48  # Darwin fcntl(fd, F_NOCACHE, 1) constant from <sys/fcntl.h>

_libc_lock = threading.Lock()
_libc: Optional[ctypes.CDLL] = None


def _get_libc() -> Optional[ctypes.CDLL]:
    global _libc
    if sys.platform != "darwin":
        return None
    if _libc is not None:
        return _libc
    with _libc_lock:
        if _libc is not None:
            return _libc
        try:
            libname = ctypes.util.find_library("c") or "libSystem.dylib"
            lib = ctypes.CDLL(libname, use_errno=True)
            lib.mmap.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_longlong,
            ]
            lib.mmap.restype = ctypes.c_void_p
            lib.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            lib.msync.restype = ctypes.c_int
            lib.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.munmap.restype = ctypes.c_int
            _libc = lib
        except OSError:
            _libc = None
    return _libc


def ubc_evict(path: str) -> int:
    """Best-effort eviction of macOS Unified Buffer Cache pages for `path` via
    `msync(MS_INVALIDATE)` after MLX has materialized its weights into Metal RAM."""
    libc = _get_libc()
    if libc is None:
        return 0
    try:
        real = os.path.realpath(path)
        size = os.path.getsize(real)
        if size <= 0:
            return 0
        fd = os.open(real, os.O_RDONLY)
    except OSError:
        return 0
    try:
        addr = libc.mmap(None, size, _PROT_READ, _MAP_SHARED, fd, 0)
        if not addr or addr == _MMAP_FAILED:
            return 0
        try:
            rc = libc.msync(addr, size, _MS_INVALIDATE)
            return size if rc == 0 else 0
        finally:
            libc.munmap(addr, size)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


# ---------------------------------------------------------------- detection & sizing


def _safetensors_files(model_path: str) -> list[str]:
    idx = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx, encoding="utf-8") as f:
            wmap = json.load(f).get("weight_map") or {}
        names = sorted(set(wmap.values()))
        return [os.path.join(model_path, n) for n in names if os.path.isfile(os.path.join(model_path, n))]
    return sorted(glob.glob(os.path.join(model_path, "*.safetensors")))


def _read_header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        hlen = struct.unpack("<Q", raw)[0]
        hdr = json.loads(f.read(hlen))
    return 8 + hlen, hdr


def _norm_key(key: str) -> str:
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model.") :]
    if key.startswith("language_model."):
        return key[len("language_model.") :]
    return key


def is_mlx_qwen4(model_path: str, cfg: dict) -> bool:
    """True for an MLX safetensors Qwen4-35B-A3B checkpoint directory (not a GGUF pack)."""
    if gguf_qwen4.is_pack(cfg):
        return False
    mtype = str(cfg.get("model_type") or "")
    ttype = str((cfg.get("text_config") or {}).get("model_type") or "")
    if mtype not in _QWEN4_MODEL_TYPES and ttype not in _QWEN4_MODEL_TYPES:
        return False
    if not os.path.isdir(model_path):
        return False
    return bool(_safetensors_files(model_path))


def has_mtp_weights(model_path: str) -> bool:
    """True when the MLX Qwen4 directory carries `mtp.*` tensors (e.g. `model-mtp.safetensors`)."""
    if os.path.isfile(os.path.join(model_path, "model-mtp.safetensors")):
        return True
    idx = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(idx):
        try:
            with open(idx, encoding="utf-8") as f:
                wmap = json.load(f).get("weight_map") or {}
            return any(k.startswith(("mtp.", "model.mtp.")) for k in wmap)
        except (OSError, ValueError):
            return False
    return False


@dataclass(frozen=True)
class _TensorSlice:
    path: str
    offset: int
    shape: tuple[int, ...]
    dtype: str
    nbytes: int


def _scan_ple_tensors(model_path: str) -> tuple[dict[str, _TensorSlice], int]:
    """Scan only the safetensors headers that hold PLE n-gram tensors.
    Returns `(normalized_key -> _TensorSlice, total_ple_bytes)`."""
    idx = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx, encoding="utf-8") as f:
            wmap = json.load(f).get("weight_map") or {}
        files = sorted({
            os.path.join(model_path, v)
            for k, v in wmap.items()
            if "ngram_embedding" in k and not k.startswith(("mtp.", "model.mtp.", "visual.", "model.visual."))
        })
    else:
        files = _safetensors_files(model_path)

    tensors: dict[str, _TensorSlice] = {}
    total = 0
    for src in files:
        if not os.path.isfile(src):
            continue
        real = os.path.realpath(src)
        base_off, hdr = _read_header(real)
        for key, info in hdr.items():
            if key == "__metadata__" or "ngram_embedding" not in key:
                continue
            if any(p in key.split(".") for p in ("visual", "vision_tower", "mtp")):
                continue
            nk = _norm_key(key)
            s, e = info["data_offsets"]
            nbytes = int(e - s)
            tensors[nk] = _TensorSlice(
                path=real,
                offset=base_off + int(s),
                shape=tuple(int(d) for d in info["shape"]),
                dtype=str(info["dtype"]),
                nbytes=nbytes,
            )
            total += nbytes
    return tensors, total


def resident_weight_bytes(model_path: str, mtp: bool = True) -> int:
    """Approximate bytes that will reside in Metal RAM (excluding SSD-offloaded PLE
    tables, vision tensors, and unloaded MTP weights)."""
    files = _safetensors_files(model_path)
    total = 0
    for fpath in files:
        real = os.path.realpath(fpath)
        if not os.path.isfile(real):
            continue
        if not mtp and os.path.basename(fpath) == "model-mtp.safetensors":
            continue
        _, hdr = _read_header(real)
        for key, info in hdr.items():
            if key == "__metadata__":
                continue
            if "ngram_embedding" in key and not config.flag("CHAD_NO_PLE_OFFLOAD"):
                continue
            if key.startswith(("visual.", "model.visual.", "vision_tower.")):
                continue
            if not mtp and key.startswith(("mtp.", "model.mtp.")):
                continue
            s, e = info["data_offsets"]
            total += int(e - s)
    return total


# ---------------------------------------------------------------- F_NOCACHE PLE reader


@dataclass(frozen=True)
class _HeadLayout:
    fd: int
    rows: int
    w_off: int
    w_row_bytes: int
    s_off: int
    s_row_bytes: int
    b_off: int
    b_row_bytes: int


def _pread_4k(fd: int, offset: int, size: int) -> bytes:
    """Read `size` bytes at `offset` using a 4 KiB-aligned `os.pread` so macOS APFS
    `F_NOCACHE` I/O avoids unaligned read-modify penalties."""
    aligned = offset & ~4095
    delta = offset - aligned
    read_len = (delta + size + 4095) & ~4095
    buf = os.pread(fd, read_len, aligned)
    end = delta + size
    if len(buf) < end:
        raise OSError(f"short pread from PLE table (wanted {end}, got {len(buf)})")
    return buf[delta:end]


class _NoCachePLEReader:
    """Parallel `F_NOCACHE` + 4 KiB-aligned `pread()` gatherer with a bounded
    two-generation in-RAM hot-row cache (0 MB macOS UBC growth)."""

    _pool: Optional[ThreadPoolExecutor] = None

    def __init__(self, heads: list[_HeadLayout], fds: list[int],
                 w_cols: int, w_dtype: str,
                 s_cols: int, s_dtype: str,
                 b_cols: int, b_dtype: str,
                 cache_mb: int = DEFAULT_PLE_CACHE_MB):
        self._heads = heads
        self._fds = fds
        self.w_cols, self.w_dtype = w_cols, w_dtype
        self.s_cols, self.s_dtype = s_cols, s_dtype
        self.b_cols, self.b_dtype = b_cols, b_dtype
        self.quantized = s_cols > 0
        self.has_biases = b_cols > 0
        self.w_rb = heads[0].w_row_bytes
        self.s_rb = heads[0].s_row_bytes
        self.b_rb = heads[0].b_row_bytes
        self._row_total_bytes = self.w_rb + self.s_rb + self.b_rb
        # ~180-220 bytes Python dict + int + bytes overhead per cached row.
        self._gen_cap = (max(2048, (cache_mb * 1024 * 1024) // 220 // 2)
                         if cache_mb > 0 else 0)
        self._cur: dict[int, bytes] = {}
        self._prev: dict[int, bytes] = {}
        self.hits = 0
        self.misses = 0

    def _fetch_one(self, key: int) -> bytes:
        h = key >> 28
        r = key & 0x0FFFFFFF
        hl = self._heads[h]
        wb = _pread_4k(hl.fd, hl.w_off + r * hl.w_row_bytes, hl.w_row_bytes)
        if not self.quantized:
            return wb
        sb = _pread_4k(hl.fd, hl.s_off + r * hl.s_row_bytes, hl.s_row_bytes)
        if not self.has_biases:
            return wb + sb
        bb = _pread_4k(hl.fd, hl.b_off + r * hl.b_row_bytes, hl.b_row_bytes)
        return wb + sb + bb

    def gather(self, rows: "np.ndarray") -> tuple["np.ndarray", Optional["np.ndarray"], Optional["np.ndarray"]]:
        """`rows`: int64 array of shape `[N, n_heads]` with per-head local indices.
        Returns `(weights, scales, biases)` flat arrays of shape `[N * n_heads, cols]`."""
        import numpy as np

        n_tok, n_heads = rows.shape
        keys: list[int] = []
        raw_list: list[bytes] = []
        miss_pos: dict[int, list[int]] = {}
        cur, prev, cap = self._cur, self._prev, self._gen_cap

        # Fast path: single-pass lookup into 2-gen hot-row cache.
        rows_list = rows.tolist()
        idx = 0
        for tok_rows in rows_list:
            for h, r in enumerate(tok_rows):
                k = (h << 28) | int(r)
                keys.append(k)
                if cap:
                    val = cur.get(k)
                    if val is not None:
                        self.hits += 1
                        raw_list.append(val)
                        idx += 1
                        continue
                    val = prev.get(k)
                    if val is not None:
                        self.hits += 1
                        cur[k] = val
                        raw_list.append(val)
                        idx += 1
                        continue
                self.misses += 1
                raw_list.append(b"")
                miss_pos.setdefault(k, []).append(idx)
                idx += 1

        if miss_pos:
            miss_keys = list(miss_pos.keys())
            if _NoCachePLEReader._pool is None:
                _NoCachePLEReader._pool = ThreadPoolExecutor(
                    max_workers=16, thread_name_prefix="chad-ple-nocache"
                )
            if len(miss_keys) == 1:
                fetched = [self._fetch_one(miss_keys[0])]
            else:
                fetched = list(_NoCachePLEReader._pool.map(self._fetch_one, miss_keys))
            for k, val in zip(miss_keys, fetched):
                for pos in miss_pos[k]:
                    raw_list[pos] = val
                if cap:
                    cur[k] = val
            if cap and len(cur) >= cap:
                self._prev = cur
                self._cur = {}

        total = n_tok * n_heads
        # Assemble contiguous packed buffers in one bytes join.
        blob = b"".join(raw_list)
        arr = np.frombuffer(blob, dtype=np.uint8).reshape(total, self._row_total_bytes)
        w_end = self.w_rb
        w_np = np.ascontiguousarray(arr[:, :w_end]).view(self.w_dtype).reshape(total, self.w_cols)
        if not self.quantized:
            return w_np, None, None
        s_end = w_end + self.s_rb
        s_np = np.ascontiguousarray(arr[:, w_end:s_end]).view(self.s_dtype).reshape(total, self.s_cols)
        if not self.has_biases:
            return w_np, s_np, None
        b_np = np.ascontiguousarray(arr[:, s_end:]).view(self.b_dtype).reshape(total, self.b_cols)
        return w_np, s_np, b_np

    def close(self) -> None:
        for fd in self._fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
        self._cur.clear()
        self._prev.clear()


# ---------------------------------------------------------------- MLX module builders


def _to_mx(arr: "np.ndarray") -> "mx.array":
    import mlx.core as mx
    import numpy as np

    val = mx.array(arr)
    return val.view(mx.bfloat16) if arr.dtype == np.dtype("<u2") else val


def _build_ple_module(args, ple_layer_index: int, layer_idx: int,
                      ple_tensors: dict[str, _TensorSlice], mode: str,
                      cache_mb: int):
    """Build `DiskMLXPLETable` replacing `mlx_lm`'s resident `NGramEmbedding`."""
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx_lm.models.qwen4_exp.layers import (
        _PRIME_1,
        NGramEmbedding,
        _keep_last,
        _ngram_multipliers,
        _nth_prime_after,
    )

    n_heads = (args.ngram_size - 1) * args.heads_per_ngram
    head_dim = args.ple_embed_dim // n_heads
    prefix = f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding"

    sizes = [
        _nth_prime_after(args.ngram_vocab_size_base - 1, count=ple_layer_index * n_heads + h + 1)
        for h in range(n_heads)
    ]
    offsets, total = [], 0
    for s in sizes:
        offsets.append(total)
        total += s
    mults = _ngram_multipliers(
        vocab_size=args.vocab_size,
        ngram_size=args.ngram_size,
        seed=args.seed + _PRIME_1 * ple_layer_index,
    )

    fd_by_path: dict[str, int] = {}
    heads: list[_HeadLayout] = []
    w_cols = s_cols = b_cols = 0
    w_dt = s_dt = b_dt = ""
    offloaded_bytes = 0
    try:
        for h, want_rows in enumerate(sizes):
            w_info = ple_tensors.get(f"{prefix}.{h}.weight")
            if w_info is None:
                raise ValueError(f"missing PLE tensor {prefix}.{h}.weight")
            if w_info.shape[0] != want_rows:
                raise ValueError(
                    f"PLE head {h} row count mismatch: checkpoint {w_info.shape[0]} vs config {want_rows}"
                )
            s_info = ple_tensors.get(f"{prefix}.{h}.scales")
            b_info = ple_tensors.get(f"{prefix}.{h}.biases")
            fd = fd_by_path.get(w_info.path)
            if fd is None:
                fd = os.open(w_info.path, os.O_RDONLY)
                if sys.platform == "darwin":
                    try:
                        fcntl.fcntl(fd, _F_NOCACHE, 1)
                    except OSError as e:
                        log.warning("F_NOCACHE failed on %s: %s", w_info.path, e)
                fd_by_path[w_info.path] = fd
            if s_info is not None and s_info.path != w_info.path:
                raise ValueError(f"PLE head {h} scales in different shard than weight")
            if b_info is not None and b_info.path != w_info.path:
                raise ValueError(f"PLE head {h} biases in different shard than weight")
            w_rb = w_info.nbytes // want_rows
            s_rb = (s_info.nbytes // want_rows) if s_info is not None else 0
            b_rb = (b_info.nbytes // want_rows) if b_info is not None else 0
            offloaded_bytes += w_info.nbytes + (s_info.nbytes if s_info else 0) + (b_info.nbytes if b_info else 0)
            if h == 0:
                w_cols, w_dt = w_info.shape[1], _DTYPES[w_info.dtype]
                if s_info is not None:
                    s_cols, s_dt = s_info.shape[1], _DTYPES[s_info.dtype]
                if b_info is not None:
                    b_cols, b_dt = b_info.shape[1], _DTYPES[b_info.dtype]
            heads.append(_HeadLayout(
                fd=fd,
                rows=want_rows,
                w_off=w_info.offset,
                w_row_bytes=w_rb,
                s_off=s_info.offset if s_info is not None else 0,
                s_row_bytes=s_rb,
                b_off=b_info.offset if b_info is not None else 0,
                b_row_bytes=b_rb,
            ))
    except Exception:
        for fd in fd_by_path.values():
            try:
                os.close(fd)
            except OSError:
                pass
        raise

    quantized = s_cols > 0
    if quantized:
        bits = (w_cols * 32) // head_dim
        group_size = head_dim // s_cols
        qmode = mode or ("affine" if b_cols > 0 else "mxfp4")
    else:
        bits = group_size = 0
        qmode = ""

    reader = _NoCachePLEReader(
        heads=heads,
        fds=list(fd_by_path.values()),
        w_cols=w_cols,
        w_dtype=w_dt,
        s_cols=s_cols,
        s_dtype=s_dt,
        b_cols=b_cols,
        b_dtype=b_dt,
        cache_mb=cache_mb,
    )

    class DiskMLXPLETable(NGramEmbedding):
        def __init__(self):
            # Deliberately skip NGramEmbedding.__init__ so no 10M-row nn.Embeddings exist.
            nn.Module.__init__(self)
            self.ngram_size = args.ngram_size
            self.heads_per_ngram = args.heads_per_ngram
            self.ngram_heads = n_heads
            self.eos_token_id = (
                args.eos_token_id[0]
                if isinstance(args.eos_token_id, list)
                else args.eos_token_id
            )
            self.head_vocab_sizes = list(sizes)
            self._mults = mx.array(mults, dtype=mx.int64)
            self._sizes = mx.array(sizes, dtype=mx.int64)
            self._offsets = mx.array(offsets, dtype=mx.int64)
            self._mults_np = np.asarray(mults, dtype=np.int64)
            self._sizes_np = np.asarray(sizes, dtype=np.int64)
            self._reader = reader
            self._head_dim = head_dim
            self._quantized = quantized
            self._bits = bits
            self._group_size = group_size
            self._mode = qmode
            self.offloaded_bytes = offloaded_bytes

        def _host_rows(self, ids, cache):
            if cache is not None and cache.lengths is not None:
                return None
            n, eos = self.ngram_size, self.eos_token_id
            ids_h = np.asarray(ids)
            if cache is not None and cache[3] is not None:
                prev = np.asarray(cache[3]) ^ ids_h.dtype.type(eos)
            else:
                prev = np.full((ids_h.shape[0], n - 1), eos, dtype=ids_h.dtype)
            history = np.concatenate([prev, ids_h], axis=1)
            if cache is not None:
                cache[3] = mx.array(
                    np.ascontiguousarray(history[:, -(n - 1) :]) ^ ids_h.dtype.type(eos)
                )
            hist = history.astype(np.int64)
            new = hist.shape[1] - (n - 1)
            tokens = [hist[:, n - 1 :], hist[:, n - 2 : n - 2 + new]]
            for s in range(2, n):
                older = hist[:, n - 1 - s : n - 1 - s + new]
                tokens.append(np.where(tokens[-1] == eos, eos, older))
            mults_np, sizes_np = self._mults_np, self._sizes_np
            mixed = tokens[0] * mults_np[0]
            rows = []
            for s in range(1, n):
                mixed = mixed ^ (tokens[s] * mults_np[s])
                lo = (s - 1) * self.heads_per_ngram
                hi = lo + self.heads_per_ngram
                rows.append(mixed[..., None] % sizes_np[lo:hi])
            return np.concatenate(rows, axis=-1)

        def _graph_rows(self, ids, cache):
            n, eos = self.ngram_size, self.eos_token_id
            if cache is not None and cache[3] is not None:
                prev = cache[3] ^ eos
            else:
                prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
            history = mx.concatenate([prev, ids], axis=1)
            if cache is not None:
                cache[3] = _keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos
            tokens = self._ngram_tokens(history.astype(mx.int64))
            mixed = tokens[0] * self._mults[0]
            rows = []
            for s in range(1, n):
                mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
                lo = (s - 1) * self.heads_per_ngram
                hi = lo + self.heads_per_ngram
                rows.append(mixed[..., None] % self._sizes[lo:hi])
            return np.asarray(mx.concatenate(rows, axis=-1))

        def __call__(self, ids, cache=None):
            rows = self._host_rows(ids, cache)
            if rows is None:
                rows = self._graph_rows(ids, cache)
            lead_shape = rows.shape[:-1]
            flat_rows = rows.reshape(-1, self.ngram_heads)
            w_np, s_np, b_np = self._reader.gather(flat_rows)
            w_mx = _to_mx(w_np)
            if self._quantized:
                assert s_np is not None
                s_mx = _to_mx(s_np)
                b_mx = _to_mx(b_np) if b_np is not None else None
                emb = mx.dequantize(
                    w_mx, s_mx, b_mx,
                    group_size=self._group_size,
                    bits=self._bits,
                    mode=self._mode,
                )
            else:
                emb = w_mx
            return emb.reshape(*lead_shape, self.ngram_heads * self._head_dim)

        def close(self):
            self._reader.close()

    return DiskMLXPLETable()


# ---------------------------------------------------------------- SplitMTP (MLX layout)


def _install_split_mtp(model: "nn.Module") -> None:
    """Attach a split-projection MTP block (`fc_embedding` + `fc_hidden`, matching
    `rapid-mlx/Qwen4-35B-A3B-4bit-MTP`'s `model-mtp.safetensors`) onto `model.model`,
    wrapped in `gguf_qwen4`'s `DraftingModel` so cache updates, rollback, and
    `_MTPDrafter` work identically to the GGUF path."""
    import mlx.nn as nn
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.models.qwen4_exp import layers as q4

    _, DraftingModel = gguf_qwen4._mtp_classes()

    class SplitMTP(nn.Module):
        def __init__(self, args):
            super().__init__()
            self.d, self.hc = args.hidden_size, args.hc_count
            self.block = q4.DecoderLayer(
                args, layer_idx=args.layer_types.index("full_attention")
            )
            self.block.ple = None
            self.fc_embedding = nn.Linear(self.d, self.d, bias=False)
            self.fc_hidden = nn.Linear(self.d, self.d, bias=False)
            self.enorm = q4.RMSNorm(self.d, eps=args.rms_norm_eps)
            self.hnorm = q4.RMSNorm(
                self.d * self.hc, group_size=self.d, eps=args.rms_norm_eps
            )
            self.head = q4.GatedResidual(args, use_combine=False)

        def __call__(self, embeddings, residual, cache):
            B, S, _ = embeddings.shape
            e = self.fc_embedding(self.enorm(embeddings))
            h = self.fc_hidden(self.hnorm(residual).reshape(B, S, self.hc, self.d))
            x = (h + e[:, :, None, :]).reshape(B, S, -1)
            mask = create_attention_mask(x, cache=cache[0])
            return self.block(x, mask=mask, conv_mask=None, cache=cache, ids=None)

        def draft_step(self, embed, token, residual, cache):
            if "_draft_front" not in self.__dict__:
                residual = self(embed(token), residual, cache)
                return residual, self.head(residual)
            h, x, inject = self._draft_front(token, residual)
            attended = self.block.self_attn(x, None, cache)
            return self._draft_back(h, attended, inject)

    old = model.model
    new = dict.__new__(DraftingModel)
    new.__dict__.update(old.__dict__)
    dict.update(new, old)
    new.mtp = SplitMTP(model.args.text)
    model.model = new
    gguf_qwen4.install_attention(model)


def _infer_quant(path: str, module: "nn.Module", weights: dict[str, "mx.array"],
                 default_mode: str = "affine"):
    """Infer exact `(bits, group_size, mode)` for `module` from the checkpoint's
    packed `weight` and `scales` tensors, or False if unquantized."""
    if not hasattr(module, "to_quantized"):
        return False
    scales = weights.get(f"{path}.scales")
    packed = weights.get(f"{path}.weight")
    if scales is None or packed is None:
        return False
    in_dim = int(module.weight.shape[-1])
    s_cols = int(scales.shape[-1])
    w_cols = int(packed.shape[-1])
    if s_cols <= 0 or in_dim % s_cols != 0:
        return False
    if (w_cols * 32) % in_dim != 0:
        return False
    group_size = in_dim // s_cols
    bits = (w_cols * 32) // in_dim
    has_biases = f"{path}.biases" in weights
    mode = default_mode if has_biases else (default_mode if default_mode != "affine" else "mxfp4")
    return {"group_size": group_size, "bits": bits, "mode": mode}


def _sanitize_mtp(raw: dict[str, "mx.array"], fold_one: bool) -> dict[str, "mx.array"]:
    """Map `mtp.*` tensors from `model-mtp.safetensors` into `model.mtp.*`."""
    import mlx.core as mx

    out: dict[str, mx.array] = {}
    for orig_k, v in raw.items():
        if orig_k.startswith("model.mtp."):
            k = orig_k[len("model.mtp.") :]
        elif orig_k.startswith("mtp."):
            k = orig_k[len("mtp.") :]
        else:
            continue
        # Map expert packing if present
        if ".mlp.experts.gate_up_proj" in k:
            mid = v.shape[-2] // 2
            pfx, sfx = k.split("experts.gate_up_proj", 1)
            leaf = {"": "weight", ".scales": "scales", ".biases": "biases"}.get(sfx)
            if leaf is not None:
                k_base = f"{pfx}switch_mlp"
                out[f"{k_base}.gate_proj.{leaf}"] = v[..., :mid, :]
                out[f"{k_base}.up_proj.{leaf}"] = v[..., mid:, :]
                continue
        if ".mlp.experts.down_proj" in k:
            pfx, sfx = k.split("experts.down_proj", 1)
            leaf = {"": "weight", ".scales": "scales", ".biases": "biases"}.get(sfx)
            if leaf is not None:
                k = f"{pfx}switch_mlp.down_proj.{leaf}"

        if k == "pre_fc_norm_embedding.weight":
            k = "enorm.weight"
        elif k == "pre_fc_norm_hidden.weight":
            k = "hnorm.weight"
        elif k.startswith("hyper_connection_mixer."):
            k = "head." + k[len("hyper_connection_mixer.") :]
        elif k.startswith("layers.0."):
            k = "block." + k[len("layers.0.") :]

        if fold_one and (k.endswith(_FOLD_ONE) or k in ("enorm.weight", "hnorm.weight")):
            v = 1.0 + v
        out[k] = v

    # Merge `block_inject_weight` onto `input_mix_weight_down` along axis 0 (works
    # directly on quantized weight/scales/biases since both share 8-bit group-64).
    for k in [k for k in out if k.endswith("block_inject_weight.weight")]:
        pfx = k[: -len("block_inject_weight.weight")]
        down = pfx + "input_mix_weight_down"
        for leaf in ("weight", "scales", "biases"):
            k_down = f"{down}.{leaf}"
            k_inj = f"{pfx}block_inject_weight.{leaf}"
            if k_down in out and k_inj in out:
                out[k_down] = mx.concatenate([out.pop(k_down), out.pop(k_inj)], axis=-2)

    return {f"model.mtp.{k}": v for k, v in out.items()}


def _needs_fold_one(weights: dict[str, "mx.array"]) -> bool:
    """Detect whether backbone RMSNorm weights are stored zero-centered (`w`) rather
    than already folded (`1 + w`)."""
    import mlx.core as mx

    anchors = [
        weights[k]
        for k in weights
        if k.endswith(".attn_hyper_connection.hc_norm.weight")
    ]
    if not anchors:
        return False
    # SAFETY: mx.mean on a float32 tensor yields a float32 scalar whose .item() is float.
    means = sorted(cast(float, mx.mean(a.astype(mx.float32)).item()) for a in anchors)
    median = means[len(means) // 2]
    return median < 0.35


def _load_safetensors(fpath: str) -> dict[str, "mx.array"]:
    import mlx.core as mx

    # SAFETY: mx.load() on a .safetensors path with default return_metadata=False
    # always returns a mapping of tensor name -> mx.array.
    return cast("dict[str, mx.array]", mx.load(fpath))


# ---------------------------------------------------------------- entry point


def load_dir(
    model_path: str,
    cfg: Optional[dict] = None,
    *,
    mtp: bool = True,
    override: Optional[dict] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> "nn.Module":
    """Load an MLX quantized Qwen4-35B-A3B directory with F_NOCACHE SSD PLE offload
    and optional native MTP drafter."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models import qwen4_exp

    say = progress or (lambda _note: None)
    if cfg is None:
        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    if override:
        cfg = {**cfg, "text_config": {**(cfg.get("text_config") or {}), **override}}

    qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
    default_mode = str(qcfg.get("mode") or "affine")
    offload_ple = not config.flag("CHAD_NO_PLE_OFFLOAD")
    cache_mb = max(0, config.env_int("CHAD_PLE_CACHE_MB", DEFAULT_PLE_CACHE_MB))

    args = qwen4_exp.ModelArgs.from_dict(cfg)
    model = qwen4_exp.Model(args)

    # 1. Replace PLE n-gram tables with F_NOCACHE SSD readers before touching weights.
    offloaded_bytes = 0
    if offload_ple:
        ple_tensors, _ = _scan_ple_tensors(model_path)
        if ple_tensors:
            for ple_idx, layer_num in enumerate(args.text.ple_layer_ids):
                layer_idx = layer_num - 1
                rep = _build_ple_module(
                    args.text, ple_idx, layer_idx, ple_tensors, default_mode, cache_mb
                )
                model.model.layers[layer_idx].ple.ple_embedding = rep
                offloaded_bytes += rep.offloaded_bytes

    # 2. Discover safetensors shards (backbone vs MTP).
    all_files = _safetensors_files(model_path)
    mtp_files = [f for f in all_files if os.path.basename(f) == "model-mtp.safetensors"]
    main_files = [f for f in all_files if f not in mtp_files]
    want_mtp = mtp and (bool(mtp_files) or has_mtp_weights(model_path))

    if want_mtp:
        _install_split_mtp(model)
    else:
        gguf_qwen4.install_attention(model)

    # 3. Lazily gather non-PLE backbone tensors (PLE keys are dropped before mx.eval
    #    so the ~10.7 GiB table never touches Metal RAM).
    say("loading 4-bit MLX Qwen4 weights (PLE offloaded to SSD)")
    raw_main: dict[str, mx.array] = {}
    raw_mtp: dict[str, mx.array] = {}
    for fpath in main_files:
        shard = _load_safetensors(fpath)
        for k, v in shard.items():
            if offload_ple and "ngram_embedding" in k:
                continue
            if k.startswith(("visual.", "model.visual.", "vision_tower.")):
                continue
            if k.startswith(("mtp.", "model.mtp.")):
                if want_mtp:
                    raw_mtp[k] = v
                continue
            raw_main[k] = v

    if want_mtp:
        for fpath in mtp_files:
            shard = _load_safetensors(fpath)
            for k, v in shard.items():
                raw_mtp[k] = v

    # Sanitize main weights (prefix normalization, conv1d layout, block_inject merge).
    weights: dict[str, mx.array] = {}
    for orig_k, v in raw_main.items():
        k = _norm_key(orig_k)
        if k.endswith(_PLE_META):
            continue
        if k.endswith("mlp.experts.gate_up_proj"):
            base = k[: -len("experts.gate_up_proj")]
            mid = v.shape[-2] // 2
            weights[base + "switch_mlp.gate_proj.weight"] = v[..., :mid, :]
            weights[base + "switch_mlp.up_proj.weight"] = v[..., mid:, :]
            continue
        if k.endswith("mlp.experts.down_proj"):
            base = k[: -len("experts.down_proj")]
            weights[base + "switch_mlp.down_proj.weight"] = v
            continue
        if k.endswith("conv1d.weight") and v.ndim == 3 and v.shape[1] == 1:
            v = v.transpose(0, 2, 1)
        weights[k] = v

    fold_one = _needs_fold_one(weights)
    if fold_one:
        for k in list(weights):
            if k.endswith(_FOLD_ONE):
                weights[k] = 1.0 + weights[k]

    for k in [k for k in weights if k.endswith("block_inject_weight.weight")]:
        pfx = k[: -len("block_inject_weight.weight")]
        down = pfx + "input_mix_weight_down"
        for leaf in ("weight", "scales", "biases"):
            k_down = f"{down}.{leaf}"
            k_inj = f"{pfx}block_inject_weight.{leaf}"
            if k_down in weights and k_inj in weights:
                weights[k_down] = mx.concatenate(
                    [weights.pop(k_down), weights.pop(k_inj)], axis=-2
                )

    if want_mtp and raw_mtp:
        weights.update(_sanitize_mtp(raw_mtp, fold_one))

    # 4. Quantize every module to match the checkpoint's exact per-layer bits & group_size.
    nn.quantize(
        model,
        class_predicate=lambda p, m: _infer_quant(p, m, weights, default_mode),
    )

    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())

    # 5. Evict macOS UBC mirror of loaded safetensors shards so RAM stays free.
    evicted = 0
    for fpath in main_files + (mtp_files if want_mtp else []):
        evicted += ubc_evict(fpath)

    say("")
    log.info(
        "Qwen4 4-bit MLX loaded: %s | active=%.2f GB | PLE SSD-offloaded=%.2f GB "
        "(F_NOCACHE + %d MB cache) | MTP=%s | UBC evicted=%.2f GB",
        model_path,
        mx.get_active_memory() / 1e9,
        offloaded_bytes / 1e9,
        cache_mb,
        want_mtp,
        evicted / 1e9,
    )
    return model
