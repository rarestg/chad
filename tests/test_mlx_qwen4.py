"""Unit tests for 4-bit MLX Qwen4-35B-A3B loader, F_NOCACHE PLE reader,
quantized DraftHead/gate_up fusion, and SplitMTP."""

from __future__ import annotations

import json
import os
import struct

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from chad import gguf_qwen4, mlx_qwen4


def _write_safetensors(path: str, arrays: dict[str, np.ndarray]) -> None:
    """Write a minimal valid safetensors file from numpy arrays (using BF16 for <u2)."""
    header = {}
    chunks = []
    offset = 0
    for name, arr in arrays.items():
        raw = np.ascontiguousarray(arr).tobytes()
        if arr.dtype == np.dtype("<u4"):
            dt = "U32"
        elif arr.dtype == np.dtype("<u2"):
            dt = "BF16"
        elif arr.dtype == np.dtype("<f4"):
            dt = "F32"
        else:
            raise ValueError(arr.dtype)
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def test_nocache_ple_reader_exact_and_cached(tmp_path):
    """_NoCachePLEReader gathers exact 4-bit quantized rows across 2 heads with
    4 KiB-aligned F_NOCACHE pread and 2-gen hot-row cache hits."""
    rng = np.random.default_rng(7)
    rows_per_head = 64
    head_dim = 128
    # Build two fake 4-bit group-64 heads using mx.quantize
    ref_tables = []
    tensors: dict[str, np.ndarray] = {}
    for h in range(2):
        f32 = mx.array(rng.standard_normal((rows_per_head, head_dim)).astype(np.float32)).astype(mx.bfloat16)
        w, s, b = mx.quantize(f32, group_size=64, bits=4, mode="affine")
        mx.eval(w, s, b)
        ref = mx.dequantize(w, s, b, group_size=64, bits=4, mode="affine")
        mx.eval(ref)
        ref_tables.append(ref)
        pfx = f"model.layers.1.ple.ple_embedding.ngram_embedding.{h}"
        tensors[f"{pfx}.weight"] = np.asarray(w)
        tensors[f"{pfx}.scales"] = np.asarray(s.view(mx.uint16))
        tensors[f"{pfx}.biases"] = np.asarray(b.view(mx.uint16))

    st_path = str(tmp_path / "model-00001-of-00001.safetensors")
    _write_safetensors(st_path, tensors)
    scanned, total_bytes = mlx_qwen4._scan_ple_tensors(str(tmp_path))
    assert len(scanned) == 6
    assert total_bytes == sum(arr.nbytes for arr in tensors.values())

    fd = os.open(st_path, os.O_RDONLY)
    heads = []
    for h in range(2):
        pfx = f"model.layers.1.ple.ple_embedding.ngram_embedding.{h}"
        wi, si, bi = scanned[f"{pfx}.weight"], scanned[f"{pfx}.scales"], scanned[f"{pfx}.biases"]
        heads.append(mlx_qwen4._HeadLayout(
            fd=fd,
            rows=rows_per_head,
            w_off=wi.offset,
            w_row_bytes=wi.nbytes // rows_per_head,
            s_off=si.offset,
            s_row_bytes=si.nbytes // rows_per_head,
            b_off=bi.offset,
            b_row_bytes=bi.nbytes // rows_per_head,
        ))
    reader = mlx_qwen4._NoCachePLEReader(
        heads=heads,
        fds=[fd],
        w_cols=16,
        w_dtype="<u4",
        s_cols=2,
        s_dtype="<u2",
        b_cols=2,
        b_dtype="<u2",
        cache_mb=4,
    )
    try:
        idx = np.array([[0, 5], [17, 63], [0, 5]], dtype=np.int64)
        w_np, s_np, b_np = reader.gather(idx)
        assert reader.misses == 6
        assert reader.hits == 0
        emb = mx.dequantize(
            mlx_qwen4._to_mx(w_np),
            mlx_qwen4._to_mx(s_np),
            mlx_qwen4._to_mx(b_np),
            group_size=64,
            bits=4,
            mode="affine",
        ).reshape(3, 2, head_dim)
        mx.eval(emb)
        for t in range(3):
            for h in range(2):
                assert bool(mx.array_equal(emb[t, h], ref_tables[h][int(idx[t, h])]).item())
        # Second call with same rows must be 100% cache hits
        w2, s2, b2 = reader.gather(idx)
        assert reader.hits == 6
        assert reader.misses == 6
        assert np.array_equal(w_np, w2) and np.array_equal(s_np, s2) and np.array_equal(b_np, b2)
    finally:
        reader.close()


def test_quantized_draft_head_and_gate_up_fusion():
    """DraftHead and _fuse_gate_up work on nn.QuantizedLinear with exact outputs."""
    mx.random.seed(0)
    lin = nn.Linear(128, 256, bias=False)
    qhead = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
    mx.eval(qhead.parameters())

    ranked = np.arange(256, dtype=np.uint32)
    dh = gguf_qwen4.DraftHead(qhead, ranked, rows=64)
    h = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)
    sub_logits = dh.logits(h)
    full_logits = qhead(h).reshape(-1)
    mx.eval(sub_logits, full_logits)
    assert bool(mx.allclose(sub_logits[:64], full_logits[:64], atol=1e-3).item())
    assert bool(mx.all(mx.isneginf(sub_logits[64:])).item())

    # Note an out-of-base token and refresh
    dh.note([200, 201])
    dh.refresh()
    sub2 = dh.logits(h)
    mx.eval(sub2)
    assert bool(mx.allclose(sub2[200], full_logits[200], atol=1e-3).item())
    assert bool(mx.allclose(sub2[201], full_logits[201], atol=1e-3).item())

    # Gate/up fusion on QuantizedLinear MLP
    class _MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.QuantizedLinear.from_linear(nn.Linear(128, 64, bias=False), group_size=64, bits=4)
            self.up_proj = nn.QuantizedLinear.from_linear(nn.Linear(128, 64, bias=False), group_size=64, bits=4)
            self.down_proj = nn.QuantizedLinear.from_linear(nn.Linear(64, 128, bias=False), group_size=64, bits=4)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    mlp = _MLP()
    mx.eval(mlp.parameters())
    x = mx.random.normal((1, 2, 128)).astype(mx.bfloat16)
    ref_out = mlp(x)
    mx.eval(ref_out)
    gguf_qwen4._fuse_gate_up(mlp)
    assert hasattr(mlp, "gate_up")
    fused_out = mlp(x)
    mx.eval(fused_out)
    assert bool(mx.allclose(ref_out, fused_out, atol=1e-2).item())


def test_sanitize_mtp_merges_block_inject_quantized():
    """_sanitize_mtp renames MTP keys and concatenates quantized block_inject_weight
    onto input_mix_weight_down without dequantizing."""
    raw = {
        "mtp.pre_fc_norm_embedding.weight": mx.ones((64,)),
        "mtp.pre_fc_norm_hidden.weight": mx.ones((256,)),
        "mtp.hyper_connection_mixer.hc_norm.weight": mx.ones((256,)),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": mx.zeros((16, 8), dtype=mx.uint32),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.scales": mx.ones((16, 4), dtype=mx.bfloat16),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.biases": mx.zeros((16, 4), dtype=mx.bfloat16),
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": mx.ones((4, 8), dtype=mx.uint32),
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.scales": mx.full((4, 4), 2.0, dtype=mx.bfloat16),
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.biases": mx.ones((4, 4), dtype=mx.bfloat16),
    }
    out = mlx_qwen4._sanitize_mtp(raw, fold_one=False)
    assert "model.mtp.enorm.weight" in out
    assert "model.mtp.hnorm.weight" in out
    assert "model.mtp.head.hc_norm.weight" in out
    assert "model.mtp.block.attn_hyper_connection.block_inject_weight.weight" not in out
    w = out["model.mtp.block.attn_hyper_connection.input_mix_weight_down.weight"]
    s = out["model.mtp.block.attn_hyper_connection.input_mix_weight_down.scales"]
    assert tuple(w.shape) == (20, 8)
    assert tuple(s.shape) == (20, 4)
    assert int(w[15, 0].item()) == 0 and int(w[16, 0].item()) == 1


def test_is_mlx_qwen4_and_resident_bytes(tmp_path):
    """resident_weight_bytes excludes SSD-offloaded PLE tensors and optional MTP."""
    st_main = str(tmp_path / "model-00001-of-00001.safetensors")
    st_mtp = str(tmp_path / "model-mtp.safetensors")
    _write_safetensors(st_main, {
        "model.embed_tokens.weight": np.zeros((10, 4), dtype="<u4"),
        "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight": np.zeros((100, 16), dtype="<u4"),
    })
    _write_safetensors(st_mtp, {
        "mtp.pre_fc_norm_embedding.weight": np.zeros((16,), dtype="<f4"),
    })
    cfg = {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}
    assert mlx_qwen4.is_mlx_qwen4(str(tmp_path), cfg)
    assert mlx_qwen4.has_mtp_weights(str(tmp_path))
    assert mlx_qwen4.resident_weight_bytes(str(tmp_path), mtp=False) == 10 * 4 * 4
    assert mlx_qwen4.resident_weight_bytes(str(tmp_path), mtp=True) == 10 * 4 * 4 + 16 * 4
