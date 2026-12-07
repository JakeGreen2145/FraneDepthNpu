"""Export ZipDepth ONNX models to the FrameNPU W8A16 resident format (.zdnpu)
and verify accuracy with a bit-accurate FP16 reference simulator.

Algebraic folds (mathematically exact before quantization):
  1. Input normalization (x - mean) / std folded into stem_half weights/bias.
  2. All 5 BatchNormalization layers folded into preceding conv weights/biases.
  3. Cross-scale 0.3 scalar multipliers folded into low_to_high / high_to_low.
  4. Cross-scale high_to_low commuted after 2x2 AveragePool (4x fewer MACs).
  5. Decoder fuse3/fuse2/fuse1/fuse_half proj_low 1x1 convs commuted BEFORE
     2x bilinear Resize (4x fewer MACs, 3x smaller peak VTCM).
  6. group=4 1x1 convs expanded to block-diagonal group=1 1x1 convs (+160 KB).

Weight quantization (W8A16):
  - Per-output-channel symmetric int8 in [-127, 127], with scale_adj[o] =
    128.0 * scale[o] in IEEE FP16.
  - Inside Hexagon v75 HVX, unpacking int8 -> fp16 multiplies by 1/128 (exact
    power-of-two) so HMX FP16 products stay well inside FP16 range, and HVX
    post applies scale_adj[o] * acc + bias[o] in QFloat16.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper

# ---------------------------------------------------------------------------
# Grid layout (matches framenpu _mercury_common.Grid, R = 2 halo)
# ---------------------------------------------------------------------------

R = 2


class Grid:
    __slots__ = ("w", "h", "ws", "g0", "blk0", "nj", "nbin")

    def __init__(self, w: int, h: int):
        self.w = int(w)
        self.h = int(h)
        self.ws = self.w + R
        g = (-R * self.ws) % 32
        self.g0 = g + 32 if g < R else g
        self.blk0 = (self.g0 + R * self.ws) // 32
        self.nj = math.ceil(self.h * self.ws / 32)
        last_read = 32 * (self.blk0 + self.nj) + R * self.ws + R + 31
        whole = self.g0 + (self.h + 2 * R) * self.ws
        self.nbin = max(last_read // 32 + 1, math.ceil(whole / 32))

    def word(self, y: int, x: int) -> int:
        return self.g0 + (y + R) * self.ws + R + x

    def interior_mask(self) -> np.ndarray:
        idx = np.arange(self.nbin * 32) - self.g0
        row, col = np.divmod(idx, self.ws)
        return (idx >= 0) & (row >= R) & (row < R + self.h) & (col >= R)

    def mask_bytes(self) -> bytes:
        ok = self.interior_mask()[32 * self.blk0 : 32 * (self.blk0 + self.nj)]
        return np.where(ok, 0xFFFFFFFF, 0).astype("<u4").tobytes()

    def to_bytes(self, tensor: np.ndarray) -> bytes:
        """[C, H, W] float -> channel-pair Grid bytes (C padded up to even)."""
        c, h, w = tensor.shape
        assert h == self.h and w == self.w
        cp = (c + 1) // 2
        if c % 2:
            tensor = np.concatenate([tensor, np.zeros((1, h, w), tensor.dtype)], axis=0)
        ys, xs = np.divmod(np.arange(h * w), w)
        idx = self.g0 + (ys + R) * self.ws + R + xs
        pairs = np.asarray(tensor, "<f2").reshape(cp, 2, h * w).transpose(0, 2, 1).copy()
        out = np.zeros((cp, self.nbin * 32), "<u4")
        out[:, idx] = pairs.view("<u4")[..., 0]
        return out.tobytes()

    def from_bytes(self, raw: bytes, c: int) -> np.ndarray:
        cp = (c + 1) // 2
        words = np.frombuffer(raw, "<u4").reshape(cp, self.nbin * 32)
        ys, xs = np.divmod(np.arange(self.h * self.w), self.w)
        idx = self.g0 + (ys + R) * self.ws + R + xs
        gathered = words[:, idx].copy().view("<f2").reshape(cp, self.h, self.w, 2)
        return gathered.transpose(0, 3, 1, 2).reshape(cp * 2, self.h, self.w)[:c].astype(np.float32)


# ---------------------------------------------------------------------------
# Weight packing for Hexagon v75 HMX FP16 with INT8 storage (W8A16)
# ---------------------------------------------------------------------------


def expand_grouped_1x1(w: np.ndarray, groups: int) -> np.ndarray:
    """[Cout, Cin/g, 1, 1] -> block-diagonal [Cout, Cin, 1, 1]."""
    if groups == 1:
        return w
    cout, cin_g, kh, kw = w.shape
    assert kh == 1 and kw == 1 and cout % groups == 0
    cout_g = cout // groups
    out = np.zeros((cout, cin_g * groups, 1, 1), dtype=np.float32)
    for g in range(groups):
        out[g * cout_g : (g + 1) * cout_g, g * cin_g : (g + 1) * cin_g, 0, 0] = w[
            g * cout_g : (g + 1) * cout_g, :, 0, 0
        ]
    return out


def quantize_conv_w8a16(w: np.ndarray, b: np.ndarray | None, is_3x3: bool) -> dict:
    """Quantize Conv weight [Cout, Cin, kh, kw] to per-output-channel INT8 +
    FP16 scale_adj (128 * scale) + FP16 bias, and pack into HMX INT8 tiles.

    For 3x3 convs: K = 9 * Cin_even (tap-major: tap t in 0..8, then cin_even).
    For 1x1 convs: K = Cin_even.
    Tile layout: [no, nk, 8] HVX vectors of int8 (each 128-byte vector holds
    2 output-channel pairs x 32 input lanes x 2 channels = 128 int8s, so
    Q6_Wh_vunpack_Vb produces 2 consecutive FP16 HMX A-tile vectors:
      lo -> pair 2*v   (rows 4*v,   4*v+1)
      hi -> pair 2*v+1 (rows 4*v+2, 4*v+3)
    matching framenpu's pack(): [16 pairs, 32 k-lanes, 2 out-channels]).
    """
    cout, cin, kh, kw = w.shape
    if b is None:
        b = np.zeros((cout,), dtype=np.float32)
    else:
        b = np.asarray(b, dtype=np.float32).reshape(cout)

    # Per-output-channel symmetric int8 quantization
    w_flat = w.reshape(cout, -1)
    max_abs = np.max(np.abs(w_flat), axis=1)
    scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.round(w / scale[:, None, None, None]).clip(-127, 127).astype(np.int8)

    # Pad cin to even (channel pairs)
    cin_even = (cin + 1) & ~1
    if cin_even != cin:
        q = np.pad(q, ((0, 0), (0, cin_even - cin), (0, 0), (0, 0)))

    if is_3x3:
        assert kh == 3 and kw == 3
        # Tap-major [Cout, 9 * Cin_even]: tap t = dy*3 + dx, then channel c
        mat = q.reshape(cout, cin_even, 9).transpose(0, 2, 1).reshape(cout, 9 * cin_even)
    else:
        assert kh == 1 and kw == 1
        mat = q.reshape(cout, cin_even)

    K = mat.shape[1]
    no = (cout + 31) // 32
    nk = (K + 31) // 32
    mat_pad = np.zeros((no * 32, nk * 32), dtype=np.int8)
    mat_pad[:cout, :K] = mat

    # Pack into [no, nk, 16, 32, 2] int8 (= [no, nk, 8, 128] bytes)
    tiles = (
        mat_pad.reshape(no, 16, 2, nk, 32)
        .transpose(0, 3, 1, 4, 2)
        .copy()
        .reshape(no, nk, 8, 128)
    )

    # Scale_adj = 128.0 * scale, and bias, packed as [no, 16] pairs (u32 words: (ch 2p, ch 2p+1) in fp16)
    scale_adj = np.zeros((no * 32,), dtype=np.float32)
    bias_pad = np.zeros((no * 32,), dtype=np.float32)
    scale_adj[:cout] = scale * 128.0
    bias_pad[:cout] = b

    scale_fp16 = scale_adj.astype("<f2")
    bias_fp16 = bias_pad.astype("<f2")

    return {
        "cout": cout,
        "cin": cin,
        "cin_even": cin_even,
        "no": no,
        "nk": nk,
        "K": K,
        "tiles_i8": tiles.tobytes(),
        "scale_fp16": scale_fp16,
        "bias_fp16": bias_fp16,
        # Keep quantized dequantized FP16 weights for simulator
        "q_i8": q[:, :cin, :, :],
        "scale_adj": scale_fp16[:cout].astype(np.float32),
        "bias_f16": bias_fp16[:cout].astype(np.float32),
    }


# ---------------------------------------------------------------------------
# ONNX graph extraction + exact algebraic folding
# ---------------------------------------------------------------------------


def extract_zipdepth(onnx_path: str | Path) -> dict:
    m = onnx.load(str(onnx_path))
    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in m.graph.initializer}
    nodes = {n.name: n for n in m.graph.node}

    inp_shape = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    H, W = inp_shape[2], inp_shape[3]

    def get_conv(name: str):
        n = nodes[name]
        w = inits[n.input[1]].copy()
        b = inits[n.input[2]].copy() if len(n.input) > 2 and n.input[2] else np.zeros(w.shape[0], np.float32)
        group = 1
        for a in n.attribute:
            if a.name == "group":
                group = a.i
        return w, b, group

    def get_bn(name: str):
        n = nodes[name]
        gamma = inits[n.input[1]]
        beta = inits[n.input[2]]
        mean = inits[n.input[3]]
        var = inits[n.input[4]]
        eps = 1e-5
        for a in n.attribute:
            if a.name == "epsilon":
                eps = a.f
        inv_std = gamma / np.sqrt(var + eps)
        offset = beta - mean * inv_std
        return inv_std.astype(np.float32), offset.astype(np.float32)

    # 1. Input normalization params (applied during host RGB -> FP16 Grid staging
    #    so zero-padding around stem_half is 100% exact!)
    sub_n = nodes["/Sub"]
    div_n = nodes["/Div"]
    mean = inits[sub_n.input[1]].reshape(3)
    std = inits[div_n.input[1]].reshape(3)

    w_sh, b_sh, _ = get_conv("/encoder/stem_half/conv/Conv")

    layers = {}
    layers["input_norm"] = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}
    layers["stem_half"] = quantize_conv_w8a16(w_sh, b_sh, is_3x3=True)

    # Standard 3x3 convs
    conv3_names = [
        ("stem_quarter", "/encoder/stem_quarter/conv/Conv"),
        ("stage1.0", "/encoder/stage1/stage1.0/fused_conv/Conv"),
        ("stage1.1", "/encoder/stage1/stage1.1/fused_conv/Conv"),
        ("down2", "/encoder/down2/fused_conv/Conv"),
        ("stage2.0", "/encoder/stage2/stage2.0/fused_conv/Conv"),
        ("stage2.1", "/encoder/stage2/stage2.1/fused_conv/Conv"),
        ("down3", "/encoder/down3/fused_conv/Conv"),
        ("stage3.0", "/encoder/stage3/stage3.0/fused_conv/Conv"),
        ("stage3.1", "/encoder/stage3/stage3.1/fused_conv/Conv"),
        ("stage3.2", "/encoder/stage3/stage3.2/fused_conv/Conv"),
        ("stage3.3", "/encoder/stage3/stage3.3/fused_conv/Conv"),
        ("stage3.4", "/encoder/stage3/stage3.4/fused_conv/Conv"),
        ("stage3.5", "/encoder/stage3/stage3.5/fused_conv/Conv"),
        ("down4", "/encoder/down4/fused_conv/Conv"),
        ("stage4.0", "/encoder/stage4/stage4.0/fused_conv/Conv"),
        ("stage4.1", "/encoder/stage4/stage4.1/fused_conv/Conv"),
        ("head_half", "/decoder/head_half/Conv"),
    ]
    for key, oname in conv3_names:
        w, b, g = get_conv(oname)
        assert g == 1
        layers[key] = quantize_conv_w8a16(w, b, is_3x3=True)

    # Stage 2.2: DW3x3 d=1 + DW3x3 d=2 + BN folded + residual
    w_b1, b_b1, _ = get_conv("/encoder/stage2/stage2.2/branch1/Conv")
    w_b2, b_b2, _ = get_conv("/encoder/stage2/stage2.2/branch2/Conv")
    bn_s, bn_o = get_bn("/encoder/stage2/stage2.2/bn/BatchNormalization")
    layers["stage2.2_dw"] = {
        "w_d1": (w_b1 * bn_s[:, None, None, None]).astype("<f2"),
        "w_d2": (w_b2 * bn_s[:, None, None, None]).astype("<f2"),
        "bias": ((b_b1 + b_b2) * bn_s + bn_o).astype("<f2"),
    }

    # Stage 2.3: CoordAttn gate_conv (1x1 DW)
    w_ca, b_ca, _ = get_conv("/encoder/stage2/stage2.3/gate_conv/gate_conv.0/Conv")
    layers["stage2.3_ca"] = {
        "w": w_ca.reshape(-1).astype("<f2"),
        "b": b_ca.reshape(-1).astype("<f2"),
    }

    # Stage 3.6 SE + Stage 3.7 Context (tiny 1x1 MLPs kept in FP32/FP16)
    w_se0, b_se0, _ = get_conv("/encoder/stage3/stage3.6/fc/fc.0/Conv")
    w_se2, b_se2, _ = get_conv("/encoder/stage3/stage3.6/fc/fc.2/Conv")
    w_ct0, b_ct0, _ = get_conv("/encoder/stage3/stage3.7/transform/transform.0/Conv")
    w_ct3, b_ct3, _ = get_conv("/encoder/stage3/stage3.7/transform/transform.3/Conv")
    layers["stage3_se_ctx"] = {
        "se_w0": w_se0.reshape(24, 192).astype(np.float32),
        "se_b0": b_se0.reshape(24).astype(np.float32),
        "se_w2": w_se2.reshape(192, 24).astype(np.float32),
        "se_b2": b_se2.reshape(192).astype(np.float32),
        "ct_w0": w_ct0.reshape(48, 192).astype(np.float32),
        "ct_b0": b_ct0.reshape(48).astype(np.float32),
        "ct_w3": w_ct3.reshape(192, 48).astype(np.float32),
        "ct_b3": b_ct3.reshape(192).astype(np.float32),
    }

    # SPP 1x1 convs
    for key, oname in [
        ("spp.cv1", "/encoder/spp/cv1/conv/Conv"),
        ("spp.cv2", "/encoder/spp/cv2/conv/Conv"),
        ("decoder.proj4", "/decoder/proj4/conv/Conv"),
    ]:
        w, b, g = get_conv(oname)
        assert g == 1
        layers[key] = quantize_conv_w8a16(w, b, is_3x3=False)

    # Cross-scale 1x1 g=4 convs with 0.3 scalar folded in!
    cs_scale = 0.3
    for n in m.graph.node:
        if n.name == "/encoder/cross_scale/Constant_4":
            cs_scale = float(numpy_helper.to_array(n.attribute[0].t))
    w_l2h, b_l2h, g_l2h = get_conv("/encoder/cross_scale/low_to_high/Conv")
    w_h2l, b_h2l, g_h2l = get_conv("/encoder/cross_scale/high_to_low/Conv")
    layers["cs.low_to_high"] = quantize_conv_w8a16(
        expand_grouped_1x1(w_l2h * cs_scale, g_l2h), b_l2h * cs_scale, is_3x3=False
    )
    layers["cs.high_to_low"] = quantize_conv_w8a16(
        expand_grouped_1x1(w_h2l * cs_scale, g_h2l), b_h2l * cs_scale, is_3x3=False
    )

    # Decoder fuse3, fuse2, fuse1, fuse_half (BN folded + group=4 expanded)
    for stage in ("fuse3", "fuse2", "fuse1", "fuse_half"):
        w_hi, b_hi, g_hi = get_conv(f"/decoder/{stage}/proj_high/Conv")
        w_lo, b_lo, g_lo = get_conv(f"/decoder/{stage}/proj_low/Conv")
        bn_s, bn_o = get_bn(f"/decoder/{stage}/bn/BatchNormalization")
        w_hi_f = expand_grouped_1x1(w_hi * bn_s[:, None, None, None], g_hi)
        w_lo_f = expand_grouped_1x1(w_lo * bn_s[:, None, None, None], g_lo)
        # Put BN offset on proj_high (which runs with residual add of upsampled proj_low)
        b_lo_f = b_lo * bn_s
        b_hi_f = b_hi * bn_s + bn_o
        layers[f"decoder.{stage}.low"] = quantize_conv_w8a16(w_lo_f, b_lo_f, is_3x3=False)
        layers[f"decoder.{stage}.high"] = quantize_conv_w8a16(w_hi_f, b_hi_f, is_3x3=False)

    # Convex upsample head
    w_wc0, b_wc0, _ = get_conv("/decoder/convex_up/where_conv/where_conv.0/Conv")
    w_wc3, b_wc3, _ = get_conv("/decoder/convex_up/where_conv/where_conv.3/Conv")
    w_wc6, b_wc6, _ = get_conv("/decoder/convex_up/where_conv/where_conv.6/Conv")
    layers["convex.wc0"] = quantize_conv_w8a16(w_wc0, b_wc0, is_3x3=False)
    layers["convex.wc3_dw5"] = {
        "w": w_wc3.reshape(16, 5, 5).astype("<f2"),
        "b": b_wc3.reshape(16).astype("<f2"),
    }
    layers["convex.wc6"] = quantize_conv_w8a16(w_wc6, b_wc6, is_3x3=False)

    return {"width": W, "height": H, "layers": layers}


# ---------------------------------------------------------------------------
# Bit-accurate FP16 W8A16 Reference Simulator
# ---------------------------------------------------------------------------


def _f16(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float16).astype(np.float32)


def _conv_w8a16_ref(x: np.ndarray, layer: dict, stride: int = 1, relu: bool = False, res: np.ndarray | None = None) -> np.ndarray:
    """Exact match to Hexagon HMX FP16 + W8A16 unpack (q/128) + HVX post."""
    x = _f16(x)
    c, h, w = x.shape
    q = layer["q_i8"]  # [cout, cin, kh, kw] int8
    cout, cin, kh, kw = q.shape
    assert cin == c
    w_f16 = (q.astype(np.float32) / 128.0).astype(np.float16).astype(np.float32)
    scale_adj = layer["scale_adj"]  # fp16 as f32
    bias = layer["bias_f16"]  # fp16 as f32

    if kh == 1 and kw == 1:
        # 1x1 conv
        y = np.einsum("oc,chw->ohw", w_f16[:, :, 0, 0], x)
    else:
        assert kh == 3 and kw == 3
        pad = 1
        xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
        oh = (h + 2 * pad - 3) // stride + 1
        ow = (w + 2 * pad - 3) // stride + 1
        y = np.zeros((cout, oh, ow), dtype=np.float32)
        for dy in range(3):
            for dx in range(3):
                sub = xp[:, dy : dy + stride * oh : stride, dx : dx + stride * ow : stride]
                y += np.einsum("oc,chw->ohw", w_f16[:, :, dy, dx], sub)

    # HMX converts accumulator to IEEE FP16 at store
    y = _f16(y)
    # HVX post: scale_adj * y + bias -> fp16 -> optional relu -> optional res add
    y = _f16(y * scale_adj[:, None, None] + bias[:, None, None])
    if res is not None:
        y = _f16(y + _f16(res))
    if relu:
        y = np.maximum(y, 0.0)
    return _f16(y)


def _dw_ref(x: np.ndarray, w: np.ndarray, dil: int = 1) -> np.ndarray:
    x = _f16(x)
    w = w.astype(np.float32)
    c, h, width = x.shape
    kh, kw = w.shape[-2], w.shape[-1]
    pad = (kh // 2) * dil
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    y = np.zeros_like(x)
    for dy in range(kh):
        for dx in range(kw):
            y += xp[:, dy * dil : dy * dil + h, dx * dil : dx * dil + width] * w[:, 0, dy, dx][:, None, None]
    return _f16(y)


def _resize_linear_2x(x: np.ndarray) -> np.ndarray:
    """Exact ONNX Resize(mode='linear', coordinate_transformation_mode='half_pixel') x2."""
    x = _f16(x)
    c, h, w = x.shape
    # Output coordinate oy maps to sy = (oy + 0.5) / 2 - 0.5 = 0.5*oy - 0.25
    # Clamped to [0, h-1]: weights are (0.75, 0.25) everywhere inside and (1.0, 0.0) at borders
    oy = np.arange(2 * h, dtype=np.float32)
    sy = np.clip(0.5 * oy - 0.25, 0.0, h - 1.0)
    y0 = np.floor(sy).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    wy = (sy - y0)[None, :, None]

    ox = np.arange(2 * w, dtype=np.float32)
    sx = np.clip(0.5 * ox - 0.25, 0.0, w - 1.0)
    x0 = np.floor(sx).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    wx = (sx - x0)[None, None, :]

    tmp = (1.0 - wy) * x[:, y0, :] + wy * x[:, y1, :]
    out = (1.0 - wx) * tmp[:, :, x0] + wx * tmp[:, :, x1]
    return _f16(out)


def _resize_nearest_2x(x: np.ndarray) -> np.ndarray:
    return _f16(x.repeat(2, axis=1).repeat(2, axis=2))


def _maxpool5x5(x: np.ndarray) -> np.ndarray:
    c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (2, 2), (2, 2)), constant_values=-65504.0)
    out = np.full_like(x, -65504.0)
    for dy in range(5):
        for dx in range(5):
            out = np.maximum(out, xp[:, dy : dy + h, dx : dx + w])
    return _f16(out)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def simulate_zdnpu(model: dict, rgb_chw: np.ndarray) -> np.ndarray:
    """Run bit-accurate FP16 W8A16 forward pass matching Hexagon v75 kernel."""
    L = model["layers"]
    norm = L["input_norm"]
    x = _f16((rgb_chw - norm["mean"][:, None, None]) / norm["std"][:, None, None])

    # Stem
    skip_half = _conv_w8a16_ref(x, L["stem_half"], stride=2, relu=True)
    x = _conv_w8a16_ref(skip_half, L["stem_quarter"], stride=2, relu=True)

    # Stage 1
    x = _conv_w8a16_ref(x, L["stage1.0"], stride=1, relu=True)
    skip1 = _conv_w8a16_ref(x, L["stage1.1"], stride=1, relu=True)

    # Stage 2
    x = _conv_w8a16_ref(skip1, L["down2"], stride=2, relu=True)
    x = _conv_w8a16_ref(x, L["stage2.0"], stride=1, relu=True)
    s2_base = _conv_w8a16_ref(x, L["stage2.1"], stride=1, relu=True)

    # Stage 2.2: DW d=1 + DW d=2 + folded BN + residual
    dw = L["stage2.2_dw"]
    y_d1 = _dw_ref(s2_base, dw["w_d1"], dil=1)
    y_d2 = _dw_ref(s2_base, dw["w_d2"], dil=2)
    s2_dw = _f16(s2_base + _f16(y_d1 + y_d2 + dw["bias"].astype(np.float32)[:, None, None]))

    # Stage 2.3: CoordAttn
    ca = L["stage2.3_ca"]
    avg_h = _f16(s2_dw.mean(axis=2, keepdims=True))
    avg_w = _f16(s2_dw.mean(axis=1, keepdims=True))
    gate_in = _f16(avg_h + avg_w)
    gate = _f16(_sigmoid(_f16(gate_in * ca["w"].astype(np.float32)[:, None, None] + ca["b"].astype(np.float32)[:, None, None])))
    skip2 = _f16(s2_dw * gate)

    # Stage 3
    x = _conv_w8a16_ref(skip2, L["down3"], stride=2, relu=True)
    for i in range(6):
        x = _conv_w8a16_ref(x, L[f"stage3.{i}"], stride=1, relu=True)

    # Stage 3.6 SE + Stage 3.7 Context
    sc = L["stage3_se_ctx"]
    gap1 = x.mean(axis=(1, 2))
    se = np.maximum(sc["se_w0"] @ gap1 + sc["se_b0"], 0.0)
    se = _sigmoid(sc["se_w2"] @ se + sc["se_b2"])
    x = _f16(x * _f16(se)[:, None, None])

    gap2 = x.mean(axis=(1, 2))
    ctx = np.maximum(sc["ct_w0"] @ gap2 + sc["ct_b0"], 0.0)
    ctx = sc["ct_w3"] @ ctx + sc["ct_b3"]
    s3_out = _f16(x + _f16(ctx)[:, None, None])

    # Stage 4 + SPP
    x = _conv_w8a16_ref(s3_out, L["down4"], stride=2, relu=True)
    x = _conv_w8a16_ref(x, L["stage4.0"], stride=1, relu=True)
    x = _conv_w8a16_ref(x, L["stage4.1"], stride=1, relu=True)
    p0 = _conv_w8a16_ref(x, L["spp.cv1"], stride=1, relu=True)
    p1 = _maxpool5x5(p0)
    p2 = _maxpool5x5(p1)
    p3 = _maxpool5x5(p2)
    spp_cat = np.concatenate([p0, p1, p2, p3], axis=0)
    s4_spp = _conv_w8a16_ref(spp_cat, L["spp.cv2"], stride=1, relu=True)

    # Cross-scale (commuted!)
    l2h = _conv_w8a16_ref(s4_spp, L["cs.low_to_high"], stride=1, relu=False)
    skip3 = _f16(s3_out + _resize_nearest_2x(l2h))

    c3, h3, w3 = s3_out.shape
    s3_avg = _f16(s3_out.reshape(c3, h3 // 2, 2, w3 // 2, 2).mean(axis=(2, 4)))
    s4_cs = _conv_w8a16_ref(s3_avg, L["cs.high_to_low"], stride=1, relu=False, res=s4_spp)

    # Decoder (commuted proj_low before Resize!)
    d = _conv_w8a16_ref(s4_cs, L["decoder.proj4"], stride=1, relu=True)

    for stage, skip in [
        ("fuse3", skip3),
        ("fuse2", skip2),
        ("fuse1", skip1),
        ("fuse_half", skip_half),
    ]:
        lo = _conv_w8a16_ref(d, L[f"decoder.{stage}.low"], stride=1, relu=False)
        lo_up = _resize_linear_2x(lo)
        d = _conv_w8a16_ref(skip, L[f"decoder.{stage}.high"], stride=1, relu=True, res=lo_up)

    # Head half + Convex upsample
    d_half = _conv_w8a16_ref(d, L["head_half"], stride=1, relu=False)
    wc = _conv_w8a16_ref(d, L["convex.wc0"], stride=1, relu=True)
    wc3 = L["convex.wc3_dw5"]
    wc = _f16(_dw_ref(wc, wc3["w"][:, None, :, :], dil=1) + wc3["b"].astype(np.float32)[:, None, None])
    wc = np.maximum(wc, 0.0)
    w_logit = _conv_w8a16_ref(wc, L["convex.wc6"], stride=1, relu=False)

    d_near = _resize_nearest_2x(d_half)
    d_lin = _resize_linear_2x(d_half)
    w_up = _f16(_sigmoid(_resize_linear_2x(w_logit)))
    depth = np.maximum(_f16(w_up * d_near + _f16(1.0 - w_up) * d_lin), 0.0)
    return depth[0]


# ---------------------------------------------------------------------------
# Save / Load .zdnpu archive (npz containing all packed W8A16 weights + meta)
# ---------------------------------------------------------------------------


def save_zdnpu(model: dict, out_path: str | Path) -> dict:
    arrays = {
        "meta.width": np.array(model["width"], np.int32),
        "meta.height": np.array(model["height"], np.int32),
    }
    total_i8_bytes = 0
    for name, item in model["layers"].items():
        if "tiles_i8" in item:
            b = np.frombuffer(item["tiles_i8"], dtype=np.uint8)
            total_i8_bytes += len(b)
            arrays[f"{name}.tiles_i8"] = b
            arrays[f"{name}.scale_fp16"] = item["scale_fp16"]
            arrays[f"{name}.bias_fp16"] = item["bias_fp16"]
            arrays[f"{name}.dims"] = np.array(
                [item["cout"], item["cin"], item["cin_even"], item["no"], item["nk"], item["K"]], np.int32
            )
        else:
            for k, v in item.items():
                arrays[f"{name}.{k}"] = np.asarray(v)
    with open(out_path, "wb") as f:
        np.savez(f, **arrays)
    return {"total_i8_bytes": total_i8_bytes, "num_arrays": len(arrays)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("onnx_model", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--eval-dir", type=Path, default=None, help="Verify W8A16 FP16 simulator against FP32 ONNX")
    ap.add_argument("--eval-limit", type=int, default=16)
    args = ap.parse_args()

    model = extract_zipdepth(args.onnx_model)
    stats = save_zdnpu(model, args.output)
    print(
        f"Exported {args.output} ({model['width']}x{model['height']}): "
        f"{stats['total_i8_bytes'] / 1e6:.3f} MB packed INT8 HMX tiles ({stats['num_arrays']} arrays)"
    )

    if args.eval_dir is not None:
        import onnxruntime as ort
        from PIL import Image

        sess = ort.InferenceSession(str(args.onnx_model), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        imgs = sorted(glob.glob(str(args.eval_dir / "*.png")))[: args.eval_limit]
        errs, corrs = [], []
        for p in imgs:
            im = Image.open(p).convert("RGB").resize((model["width"], model["height"]))
            x = np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0
            y_ref = sess.run(None, {inp_name: x[None]})[0][0, 0]
            y_sim = simulate_zdnpu(model, x)
            rng = float(np.percentile(y_ref, 95) - np.percentile(y_ref, 5))
            errs.append(float(np.mean(np.abs(y_ref - y_sim)) / (rng + 1e-8) * 100.0))
            corrs.append(float(np.corrcoef(y_ref.ravel(), y_sim.ravel())[0, 1]))
        print(
            f"FP16 W8A16 Simulator vs FP32 ONNX ({len(imgs)} frames): "
            f"median err={np.median(errs):.2f}%, max err={np.max(errs):.2f}%, "
            f"median corr={np.median(corrs):.5f}, min corr={np.min(corrs):.5f}"
        )


if __name__ == "__main__":
    main()
