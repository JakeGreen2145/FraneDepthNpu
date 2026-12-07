"""Export ZipDepth ONNX models to Native INT8 HMX format (.zdi8) and verify
accuracy with a bit-accurate SM8650 INT8 HMX simulator.

Hardware-verified SM8650 INT8 HMX contract (probed on Steam Frame):
  - fnpu_i8_clear: 0xa6e0c011
  - fnpu_i8_load(act, wei):
      act: 2048 B = [16 groups of 4 pixels, 32 K, 4 pixels] uint8 (64 pixels x 32 K)
      wei: 1024 B = [8 groups of 4 K, 32 N, 4 K] int8 (32 K x 32 N)
  - fnpu_i8_store(out, bias_block, rs=0):
      bias_block: 256 B = uint32[32] w0 (FP16 scale in low 16b) | int32[32] w1 (int32 bias)
      out: 2048 B = [16 groups of 4 pixels, 32 N, 4 pixels] uint8
      Exact silicon formula per (m, n):
        out[m, n] = clamp(floor((acc[m, n] + w1[n]) * fp16(w0[n]) / 512), 0, 255)

Every tensor uses uint8 with static calibrated (scale, zero_point):
  - Post-ReLU tensors: zp = 0, scale = amax / 255
  - Signed tensors (rgb, s2_dw, skip2, s3_out, l2h, skip3, s4_cs, proj_low):
    zp = 128, scale = amax / 127 (zero-point correction folded into w1[n]!)
  - Final 1-channel head_half + convex_up run in FP16 for full depth precision.
"""

from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path
import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zipdepth_export as ZE


# ---------------------------------------------------------------------------
# Exact SM8650 INT8 HMX weight & bias packing
# ---------------------------------------------------------------------------


def pack_i8_weights(q_w: np.ndarray, is_3x3: bool) -> bytes:
    """Pack int8 weight [Cout, Cin, kh, kw] into HMX INT8 tiles [no, nk, 8, 32, 4].
    K = 9 * Cin_pad32 (tap-major: tap t in 0..8, then c in 0..Cin_pad32-1) for 3x3
      Wait: if Cin is padded to multiple of 32 (cblk = ceil(Cin/32)), then for 3x3:
      K = 9 * cblk * 32, nk = 9 * cblk! Each tap t is an EXACT set of cblk HMX depth tiles!
      That means tap-major [t=0..8, cb=0..cblk-1, k=0..31] aligns 1-to-1 with input tensor cblks!
    For 1x1: K = cblk * 32, nk = cblk!
    Each [32 K, 32 N] tile -> [8 k4, 32 N, 4 k0] int8 = 1024 bytes."""
    cout, cin, kh, kw = q_w.shape
    cblk = (cin + 31) // 32
    no = (cout + 31) // 32
    w_pad = np.zeros((no * 32, cblk * 32, kh, kw), dtype=np.int8)
    w_pad[:cout, :cin, :, :] = q_w

    if is_3x3:
        assert kh == 3 and kw == 3
        # [no*32, cblk, 32, 9] -> tap-major [no*32, 9, cblk, 32] -> [no*32, nk*32]
        nk = 9 * cblk
        mat = w_pad.reshape(no * 32, cblk, 32, 9).transpose(0, 3, 1, 2).reshape(no * 32, nk * 32)
    else:
        assert kh == 1 and kw == 1
        nk = cblk
        mat = w_pad[:, :, 0, 0]

    # mat is [no*32 (N), nk*32 (K)]. Transpose to [no, nk, K(32), N(32)] -> [no, nk, 8, 4, 32] -> [no, nk, 8, 32, 4]
    tiles = (
        mat.reshape(no, 32, nk, 8, 4)
        .transpose(0, 2, 3, 1, 4)
        .copy()
        .reshape(no, nk, 1024)
    )
    return tiles.tobytes()


def quantize_conv_i8(
    w_f32: np.ndarray,
    b_f32: np.ndarray,
    in_scale: float,
    in_zp: int,
    out_scale: float,
    out_zp: int,
    is_3x3: bool,
) -> dict:
    """Quantize Conv to SM8650 INT8 HMX format:
      out = clamp(floor((acc + w1[n]) * fp16(w0[n]) / 512), 0, 255)
    where acc = sum_k x_u8[k] * q_w[n, k]."""
    cout, cin, kh, kw = w_f32.shape
    w_flat = w_f32.reshape(cout, -1)
    max_abs = np.max(np.abs(w_flat), axis=1)
    w_scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float64)
    q_w = np.round(w_f32 / w_scale[:, None, None, None]).clip(-127, 127).astype(np.int8)

    # Real output: y_real = sum((x_u8 - in_zp)*in_scale * q_w*w_scale) + b_f32
    #                     = (in_scale * w_scale) * (acc - in_zp * sum(q_w)) + b_f32
    # Quantized output: y_q = out_zp + y_real / out_scale
    #                       = (acc + b_int32) * eff_scale
    # where eff_scale = (in_scale * w_scale) / out_scale
    # and   b_int32   = round(b_f32 / (in_scale * w_scale) + out_zp / eff_scale - in_zp * sum(q_w) + 0.5 / eff_scale)
    # Note: +0.5 / eff_scale converts hardware floor() into round-to-nearest!
    eff_scale = (in_scale * w_scale) / out_scale  # shape [cout]
    w0_real = 512.0 * eff_scale
    w0_fp16 = np.clip(w0_real, 1e-4, 65504.0).astype(np.float16)
    # Use the EXACT quantized fp16 w0 value when computing w1 so rounding error cancels!
    eff_actual = w0_fp16.astype(np.float64) / 512.0
    w_sum = q_w.reshape(cout, -1).astype(np.int64).sum(axis=1)
    b_real_in_acc = b_f32.astype(np.float64) / (in_scale * w_scale)
    # Adjust for any tiny mismatch between eff_scale and eff_actual? Scale b_real_in_acc by eff_scale/eff_actual:
    ratio = eff_scale / np.where(eff_actual > 0, eff_actual, 1.0)
    b_i32 = np.round(
        b_real_in_acc * ratio + (out_zp + 0.5) / np.where(eff_actual > 0, eff_actual, 1.0) - in_zp * w_sum
    ).astype(np.int64)
    b_i32 = np.clip(b_i32, -(1 << 30), (1 << 30) - 1).astype(np.int32)

    no = (cout + 31) // 32
    cblk = (cin + 31) // 32
    nk = (9 * cblk) if is_3x3 else cblk

    # Pack 256-byte HMX bias blocks [no, 64] uint32: words 0..31 = w0_fp16 (u16 in low 16b), words 32..63 = w1_i32
    bias_blocks = np.zeros((no, 64), dtype="<u4")
    for o in range(no):
        c0 = o * 32
        c1 = min(c0 + 32, cout)
        n = c1 - c0
        bias_blocks[o, :n] = w0_fp16[c0:c1].view(np.uint16).astype(np.uint32)
        bias_blocks[o, 32 : 32 + n] = b_i32[c0:c1].view(np.uint32)

    return {
        "cout": cout,
        "cin": cin,
        "cblk": cblk,
        "no": no,
        "nk": nk,
        "in_scale": float(in_scale),
        "in_zp": int(in_zp),
        "out_scale": float(out_scale),
        "out_zp": int(out_zp),
        "tiles_i8": pack_i8_weights(q_w, is_3x3),
        "bias_blocks": bias_blocks.tobytes(),
        # Keep for simulator
        "q_w": q_w,
        "w0_fp16": w0_fp16,
        "w1_i32": b_i32,
    }


# ---------------------------------------------------------------------------
# Extract raw folded FP32 weights + calibrate activation ranges on train set
# ---------------------------------------------------------------------------


def extract_folded_fp32(onnx_path: str | Path) -> dict:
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
        gamma, beta, mean, var = inits[n.input[1]], inits[n.input[2]], inits[n.input[3]], inits[n.input[4]]
        eps = 1e-5
        for a in n.attribute:
            if a.name == "epsilon":
                eps = a.f
        inv_std = gamma / np.sqrt(var + eps)
        return inv_std.astype(np.float32), (beta - mean * inv_std).astype(np.float32)

    mean = inits[nodes["/Sub"].input[1]].reshape(3)
    std = inits[nodes["/Div"].input[1]].reshape(3)

    convs = {}
    for key, oname in [
        ("stem_half", "/encoder/stem_half/conv/Conv"),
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
        ("spp.cv1", "/encoder/spp/cv1/conv/Conv"),
        ("spp.cv2", "/encoder/spp/cv2/conv/Conv"),
        ("decoder.proj4", "/decoder/proj4/conv/Conv"),
        ("head_half", "/decoder/head_half/Conv"),
        ("convex.wc0", "/decoder/convex_up/where_conv/where_conv.0/Conv"),
        ("convex.wc6", "/decoder/convex_up/where_conv/where_conv.6/Conv"),
    ]:
        w, b, g = get_conv(oname)
        assert g == 1
        convs[key] = (w, b)

    cs_scale = 0.3
    for n in m.graph.node:
        if n.name == "/encoder/cross_scale/Constant_4":
            cs_scale = float(numpy_helper.to_array(n.attribute[0].t))
    for key, oname in [
        ("cs.low_to_high", "/encoder/cross_scale/low_to_high/Conv"),
        ("cs.high_to_low", "/encoder/cross_scale/high_to_low/Conv"),
    ]:
        w, b, g = get_conv(oname)
        convs[key] = (ZE.expand_grouped_1x1(w * cs_scale, g), b * cs_scale)

    for stg in ("fuse3", "fuse2", "fuse1", "fuse_half"):
        w_hi, b_hi, g_hi = get_conv(f"/decoder/{stg}/proj_high/Conv")
        w_lo, b_lo, g_lo = get_conv(f"/decoder/{stg}/proj_low/Conv")
        bn_s, bn_o = get_bn(f"/decoder/{stg}/bn/BatchNormalization")
        convs[f"decoder.{stg}.low"] = (ZE.expand_grouped_1x1(w_lo * bn_s[:, None, None, None], g_lo), b_lo * bn_s)
        convs[f"decoder.{stg}.high"] = (
            ZE.expand_grouped_1x1(w_hi * bn_s[:, None, None, None], g_hi),
            b_hi * bn_s + bn_o,
        )

    w_b1, b_b1, _ = get_conv("/encoder/stage2/stage2.2/branch1/Conv")
    w_b2, b_b2, _ = get_conv("/encoder/stage2/stage2.2/branch2/Conv")
    bn2_s, bn2_o = get_bn("/encoder/stage2/stage2.2/bn/BatchNormalization")
    w_ca, b_ca, _ = get_conv("/encoder/stage2/stage2.3/gate_conv/gate_conv.0/Conv")
    w_se0, b_se0, _ = get_conv("/encoder/stage3/stage3.6/fc/fc.0/Conv")
    w_se2, b_se2, _ = get_conv("/encoder/stage3/stage3.6/fc/fc.2/Conv")
    w_ct0, b_ct0, _ = get_conv("/encoder/stage3/stage3.7/transform/transform.0/Conv")
    w_ct3, b_ct3, _ = get_conv("/encoder/stage3/stage3.7/transform/transform.3/Conv")
    w_wc3, b_wc3, _ = get_conv("/decoder/convex_up/where_conv/where_conv.3/Conv")

    return {
        "width": W,
        "height": H,
        "mean": mean,
        "std": std,
        "convs": convs,
        "stage2.2_dw": {
            "w_d1": (w_b1 * bn2_s[:, None, None, None]).astype(np.float32),
            "w_d2": (w_b2 * bn2_s[:, None, None, None]).astype(np.float32),
            "bias": ((b_b1 + b_b2) * bn2_s + bn2_o).astype(np.float32),
        },
        "stage2.3_ca": {"w": w_ca.reshape(-1), "b": b_ca.reshape(-1)},
        "stage3_se_ctx": {
            "se_w0": w_se0.reshape(24, 192),
            "se_b0": b_se0.reshape(24),
            "se_w2": w_se2.reshape(192, 24),
            "se_b2": b_se2.reshape(192),
            "ct_w0": w_ct0.reshape(48, 192),
            "ct_b0": b_ct0.reshape(48),
            "ct_w3": w_ct3.reshape(192, 48),
            "ct_b3": b_ct3.reshape(192),
        },
        "convex.wc3_dw5": {"w": w_wc3.reshape(16, 5, 5), "b": b_wc3.reshape(16)},
    }


def _conv_fp32(x, wb, stride=1, relu=True, res=None):
    w, b = wb
    c, h, width = x.shape
    cout, cin, kh, kw = w.shape
    assert cin == c
    if kh == 1:
        y = np.einsum("oc,chw->ohw", w[:, :, 0, 0], x)
    else:
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        oh = (h + 2 - 3) // stride + 1
        ow = (width + 2 - 3) // stride + 1
        y = np.zeros((cout, oh, ow), np.float32)
        for dy in range(3):
            for dx in range(3):
                y += np.einsum("oc,chw->ohw", w[:, :, dy, dx], xp[:, dy : dy + stride * oh : stride, dx : dx + stride * ow : stride])
    y = y + b[:, None, None]
    if res is not None:
        y = y + res
    if relu:
        y = np.maximum(y, 0.0)
    return y


def calibrate_scales(fp32_model: dict, train_dir: Path, limit: int = 32) -> dict[str, tuple[float, int]]:
    """Run FP32 forward pass on calibration frames to find static (scale, zp) for every tensor."""
    W, H = fp32_model["width"], fp32_model["height"]
    C = fp32_model["convs"]
    imgs = sorted(glob.glob(str(train_dir / "*.png")))[:limit]
    if not imgs:
        raise FileNotFoundError(f"No calibration PNGs found in {train_dir}")

    amax: dict[str, float] = {}
    signed: dict[str, bool] = {}

    def rec(name: str, t: np.ndarray, is_signed: bool):
        p = float(np.percentile(np.abs(t), 99.98))
        amax[name] = max(amax.get(name, 0.0), p)
        signed[name] = is_signed

    for p in imgs:
        im = Image.open(p).convert("RGB").resize((W, H))
        rgb = np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0
        x = (rgb - fp32_model["mean"][:, None, None]) / fp32_model["std"][:, None, None]
        rec("rgb", x, True)

        skip_half = _conv_fp32(x, C["stem_half"], 2, True); rec("skip_half", skip_half, False)
        x = _conv_fp32(skip_half, C["stem_quarter"], 2, True); rec("stem_quarter", x, False)
        x = _conv_fp32(x, C["stage1.0"], 1, True); rec("stage1.0", x, False)
        skip1 = _conv_fp32(x, C["stage1.1"], 1, True); rec("skip1", skip1, False)
        x = _conv_fp32(skip1, C["down2"], 2, True); rec("down2", x, False)
        x = _conv_fp32(x, C["stage2.0"], 1, True); rec("stage2.0", x, False)
        s2_base = _conv_fp32(x, C["stage2.1"], 1, True); rec("s2_base", s2_base, False)

        dw = fp32_model["stage2.2_dw"]
        s2_dw = s2_base + ZE._dw_ref(s2_base, dw["w_d1"], 1) + ZE._dw_ref(s2_base, dw["w_d2"], 2) + dw["bias"][:, None, None]
        ca = fp32_model["stage2.3_ca"]
        gate = ZE._sigmoid((s2_dw.mean(2, keepdims=True) + s2_dw.mean(1, keepdims=True)) * ca["w"][:, None, None] + ca["b"][:, None, None])
        skip2 = s2_dw * gate; rec("skip2", skip2, True)

        x = _conv_fp32(skip2, C["down3"], 2, True); rec("down3", x, False)
        for i in range(6):
            x = _conv_fp32(x, C[f"stage3.{i}"], 1, True); rec(f"stage3.{i}", x, False)
        sc = fp32_model["stage3_se_ctx"]
        g1 = x.mean((1, 2))
        se = ZE._sigmoid(sc["se_w2"] @ np.maximum(sc["se_w0"] @ g1 + sc["se_b0"], 0) + sc["se_b2"])
        x = x * se[:, None, None]
        g2 = x.mean((1, 2))
        ctx = sc["ct_w3"] @ np.maximum(sc["ct_w0"] @ g2 + sc["ct_b0"], 0) + sc["ct_b3"]
        s3_out = x + ctx[:, None, None]; rec("s3_out", s3_out, True)

        x = _conv_fp32(s3_out, C["down4"], 2, True); rec("down4", x, False)
        x = _conv_fp32(x, C["stage4.0"], 1, True); rec("stage4.0", x, False)
        x = _conv_fp32(x, C["stage4.1"], 1, True); rec("stage4.1", x, False)
        p0 = _conv_fp32(x, C["spp.cv1"], 1, True); rec("spp.cv1", p0, False)
        p1 = ZE._maxpool5x5(p0); p2 = ZE._maxpool5x5(p1); p3 = ZE._maxpool5x5(p2)
        s4_spp = _conv_fp32(np.concatenate([p0, p1, p2, p3], 0), C["spp.cv2"], 1, True); rec("s4_spp", s4_spp, False)

        l2h = _conv_fp32(s4_spp, C["cs.low_to_high"], 1, False); rec("l2h", l2h, True)
        skip3 = s3_out + ZE._resize_nearest_2x(l2h); rec("skip3", skip3, True)
        c3, h3, w3 = s3_out.shape
        s3_avg = s3_out.reshape(c3, h3 // 2, 2, w3 // 2, 2).mean((2, 4)); rec("s3_avg", s3_avg, True)
        h2l = _conv_fp32(s3_avg, C["cs.high_to_low"], 1, False); rec("h2l", h2l, True)
        s4_cs = s4_spp + h2l; rec("s4_cs", s4_cs, True)

        d = _conv_fp32(s4_cs, C["decoder.proj4"], 1, True); rec("d4", d, False)
        for stg, sk in [("fuse3", skip3), ("fuse2", skip2), ("fuse1", skip1), ("fuse_half", skip_half)]:
            lo = _conv_fp32(d, C[f"decoder.{stg}.low"], 1, False); rec(f"{stg}.lo", lo, True)
            hi = _conv_fp32(sk, C[f"decoder.{stg}.high"], 1, False); rec(f"{stg}.hi", hi, True)
            d = np.maximum(hi + ZE._resize_linear_2x(lo), 0.0); rec(f"{stg}.out", d, False)

    # Convert amax -> (scale, zp) with slight 1.05 headroom to avoid clipping
    scales: dict[str, tuple[float, int]] = {}
    for k, a in amax.items():
        if signed[k]:
            scales[k] = (max(a * 1.05, 1e-5) / 127.0, 128)
        else:
            scales[k] = (max(a * 1.05, 1e-5) / 255.0, 0)
    # Fixed exact range for ImageNet-normalized RGB: [-2.12, 2.64] -> amax 2.65
    scales["rgb"] = (2.65 / 127.0, 128)
    return scales


# ---------------------------------------------------------------------------
# Build full quantized .zdi8 model + bit-accurate SM8650 INT8 HMX simulator
# ---------------------------------------------------------------------------


def build_i8_model(fp32_model: dict, scales: dict[str, tuple[float, int]]) -> dict:
    C = fp32_model["convs"]
    qconvs = {}

    def q(name: str, in_t: str, out_t: str, is_3x3: bool):
        is_, iz = scales[in_t]
        os_, oz = scales[out_t]
        qconvs[name] = quantize_conv_i8(C[name][0], C[name][1], is_, iz, os_, oz, is_3x3)

    q("stem_half", "rgb", "skip_half", True)
    q("stem_quarter", "skip_half", "stem_quarter", True)
    q("stage1.0", "stem_quarter", "stage1.0", True)
    q("stage1.1", "stage1.0", "skip1", True)
    q("down2", "skip1", "down2", True)
    q("stage2.0", "down2", "stage2.0", True)
    q("stage2.1", "stage2.0", "s2_base", True)
    q("down3", "skip2", "down3", True)
    q("stage3.0", "down3", "stage3.0", True)
    for i in range(1, 6):
        q(f"stage3.{i}", f"stage3.{i-1}", f"stage3.{i}", True)
    q("down4", "s3_out", "down4", True)
    q("stage4.0", "down4", "stage4.0", True)
    q("stage4.1", "stage4.0", "stage4.1", True)
    q("spp.cv1", "stage4.1", "spp.cv1", False)
    q("spp.cv2", "spp.cv1", "s4_spp", False)
    q("cs.low_to_high", "s4_spp", "l2h", False)
    q("cs.high_to_low", "s3_avg", "h2l", False)
    q("decoder.proj4", "s4_cs", "d4", False)
    for stg, in_d, in_sk in [
        ("fuse3", "d4", "skip3"),
        ("fuse2", "fuse3.out", "skip2"),
        ("fuse1", "fuse2.out", "skip1"),
        ("fuse_half", "fuse1.out", "skip_half"),
    ]:
        q(f"decoder.{stg}.low", in_d, f"{stg}.lo", False)
        q(f"decoder.{stg}.high", in_sk, f"{stg}.hi", False)

    return {
        "width": fp32_model["width"],
        "height": fp32_model["height"],
        "mean": fp32_model["mean"],
        "std": fp32_model["std"],
        "scales": scales,
        "qconvs": qconvs,
        "stage2.2_dw": fp32_model["stage2.2_dw"],
        "stage2.3_ca": fp32_model["stage2.3_ca"],
        "stage3_se_ctx": fp32_model["stage3_se_ctx"],
        # Keep final tiny 1-ch head_half + convex_up in FP16!
        "head_half": C["head_half"],
        "convex.wc0": C["convex.wc0"],
        "convex.wc3_dw5": fp32_model["convex.wc3_dw5"],
        "convex.wc6": C["convex.wc6"],
    }


def _hmx_i8_conv_sim(x_u8: np.ndarray, qc: dict, stride: int) -> np.ndarray:
    """Bit-exact simulation of SM8650 INT8 HMX fnpu_i8_load + fnpu_i8_store(rs=0)."""
    q_w = qc["q_w"]  # [cout, cin, kh, kw] int8
    cout, cin, kh, kw = q_w.shape
    c, h, width = x_u8.shape
    assert c == cin
    if kh == 1:
        acc = np.einsum("oc,chw->ohw", q_w[:, :, 0, 0].astype(np.int64), x_u8.astype(np.int64))
    else:
        # Pad with in_zp so zero-padded borders represent real 0.0!
        xp = np.pad(x_u8, ((0, 0), (1, 1), (1, 1)), constant_values=qc["in_zp"]).astype(np.int64)
        oh = (h + 2 - 3) // stride + 1
        ow = (width + 2 - 3) // stride + 1
        acc = np.zeros((cout, oh, ow), dtype=np.int64)
        for dy in range(3):
            for dx in range(3):
                sub = xp[:, dy : dy + stride * oh : stride, dx : dx + stride * ow : stride]
                acc += np.einsum("oc,chw->ohw", q_w[:, :, dy, dx].astype(np.int64), sub)
    acc = acc + qc["w1_i32"].astype(np.int64)[:, None, None]
    sc = qc["w0_fp16"].astype(np.float64)[:, None, None] / 512.0
    y = np.floor(acc * sc).clip(0, 255).astype(np.uint8)
    return y


def _quant(x_f32: np.ndarray, sc_zp: tuple[float, int]) -> np.ndarray:
    s, z = sc_zp
    return np.round(x_f32 / s + z).clip(0, 255).astype(np.uint8)


def _dequant(x_u8: np.ndarray, sc_zp: tuple[float, int]) -> np.ndarray:
    s, z = sc_zp
    return (x_u8.astype(np.float32) - z) * s


def simulate_i8(model: dict, rgb_chw: np.ndarray) -> np.ndarray:
    S = model["scales"]
    Q = model["qconvs"]

    x_f = (rgb_chw - model["mean"][:, None, None]) / model["std"][:, None, None]
    x = _quant(x_f, S["rgb"])

    skip_half = _hmx_i8_conv_sim(x, Q["stem_half"], 2)
    x = _hmx_i8_conv_sim(skip_half, Q["stem_quarter"], 2)
    x = _hmx_i8_conv_sim(x, Q["stage1.0"], 1)
    skip1 = _hmx_i8_conv_sim(x, Q["stage1.1"], 1)
    x = _hmx_i8_conv_sim(skip1, Q["down2"], 2)
    x = _hmx_i8_conv_sim(x, Q["stage2.0"], 1)
    s2_base = _hmx_i8_conv_sim(x, Q["stage2.1"], 1)

    # stage2.2 + stage2.3 in FP16 -> quantize skip2
    s2_f = _dequant(s2_base, S["s2_base"])
    dw = model["stage2.2_dw"]
    s2_dw = ZE._f16(s2_f + ZE._dw_ref(s2_f, dw["w_d1"], 1) + ZE._dw_ref(s2_f, dw["w_d2"], 2) + dw["bias"][:, None, None])
    ca = model["stage2.3_ca"]
    gate = ZE._f16(ZE._sigmoid((s2_dw.mean(2, keepdims=True) + s2_dw.mean(1, keepdims=True)) * ca["w"][:, None, None] + ca["b"][:, None, None]))
    skip2 = _quant(ZE._f16(s2_dw * gate), S["skip2"])

    x = _hmx_i8_conv_sim(skip2, Q["down3"], 2)
    for i in range(6):
        x = _hmx_i8_conv_sim(x, Q[f"stage3.{i}"], 1)

    # stage3 SE + Context in FP16 -> quantize s3_out
    x_f = _dequant(x, S["stage3.5"])
    sc = model["stage3_se_ctx"]
    g1 = x_f.mean((1, 2))
    se = ZE._sigmoid(sc["se_w2"] @ np.maximum(sc["se_w0"] @ g1 + sc["se_b0"], 0) + sc["se_b2"])
    x_f = ZE._f16(x_f * ZE._f16(se)[:, None, None])
    g2 = x_f.mean((1, 2))
    ctx = sc["ct_w3"] @ np.maximum(sc["ct_w0"] @ g2 + sc["ct_b0"], 0) + sc["ct_b3"]
    s3_f = ZE._f16(x_f + ZE._f16(ctx)[:, None, None])
    s3_out = _quant(s3_f, S["s3_out"])

    x = _hmx_i8_conv_sim(s3_out, Q["down4"], 2)
    x = _hmx_i8_conv_sim(x, Q["stage4.0"], 1)
    x = _hmx_i8_conv_sim(x, Q["stage4.1"], 1)
    p0 = _hmx_i8_conv_sim(x, Q["spp.cv1"], 1)
    # 5x5 maxpool on u8 is exact monotonic!
    p1 = ZE._maxpool5x5(p0.astype(np.float32)).astype(np.uint8)
    p2 = ZE._maxpool5x5(p1.astype(np.float32)).astype(np.uint8)
    p3 = ZE._maxpool5x5(p2.astype(np.float32)).astype(np.uint8)
    s4_spp = _hmx_i8_conv_sim(np.concatenate([p0, p1, p2, p3], 0), Q["spp.cv2"], 1)

    # Cross-scale
    l2h = _hmx_i8_conv_sim(s4_spp, Q["cs.low_to_high"], 1)
    skip3_f = _dequant(s3_out, S["s3_out"]) + _dequant(l2h.repeat(2, 1).repeat(2, 2), S["l2h"])
    skip3 = _quant(skip3_f, S["skip3"])

    c3, h3, w3 = s3_out.shape
    s3_avg_f = _dequant(s3_out, S["s3_out"]).reshape(c3, h3 // 2, 2, w3 // 2, 2).mean((2, 4))
    s3_avg = _quant(s3_avg_f, S["s3_avg"])
    h2l = _hmx_i8_conv_sim(s3_avg, Q["cs.high_to_low"], 1)
    s4_cs = _quant(_dequant(s4_spp, S["s4_spp"]) + _dequant(h2l, S["h2l"]), S["s4_cs"])

    # Decoder fuse3..fuse_half (u8 -> u8 add + relu)
    d = _hmx_i8_conv_sim(s4_cs, Q["decoder.proj4"], 1)
    for stg, sk in [("fuse3", skip3), ("fuse2", skip2), ("fuse1", skip1), ("fuse_half", skip_half)]:
        lo = _hmx_i8_conv_sim(d, Q[f"decoder.{stg}.low"], 1)
        hi = _hmx_i8_conv_sim(sk, Q[f"decoder.{stg}.high"], 1)
        lo_up_f = ZE._resize_linear_2x(_dequant(lo, S[f"{stg}.lo"]))
        hi_f = _dequant(hi, S[f"{stg}.hi"])
        d = _quant(np.maximum(hi_f + lo_up_f, 0.0), S[f"{stg}.out"])

    # Final tiny FP16 head_half + convex_up!
    dh_f = _dequant(d, S["fuse_half.out"])
    d_half = ZE._f16(_conv_fp32(dh_f, model["head_half"], 1, False))
    wc = ZE._f16(_conv_fp32(dh_f, model["convex.wc0"], 1, True))
    wc3 = model["convex.wc3_dw5"]
    wc = np.maximum(ZE._f16(ZE._dw_ref(wc, wc3["w"][:, None, :, :], 1) + wc3["b"][:, None, None]), 0.0)
    w_logit = ZE._f16(_conv_fp32(wc, model["convex.wc6"], 1, False))
    w_up = ZE._f16(ZE._sigmoid(ZE._resize_linear_2x(w_logit)))
    return np.maximum(ZE._f16(w_up * ZE._resize_nearest_2x(d_half) + (1.0 - w_up) * ZE._resize_linear_2x(d_half)), 0.0)[0]


def save_zdi8(model: dict, out_path: Path) -> dict:
    arrays = {
        "meta.width": np.array(model["width"], np.int32),
        "meta.height": np.array(model["height"], np.int32),
        "meta.mean": model["mean"].astype(np.float32),
        "meta.std": model["std"].astype(np.float32),
    }
    for k, (sc, zp) in model["scales"].items():
        arrays[f"scale.{k}"] = np.array([sc, float(zp)], np.float32)

    total_i8 = 0
    for name, qc in model["qconvs"].items():
        b = np.frombuffer(qc["tiles_i8"], dtype=np.uint8)
        total_i8 += len(b)
        arrays[f"q.{name}.tiles_i8"] = b
        arrays[f"q.{name}.bias_blocks"] = np.frombuffer(qc["bias_blocks"], dtype=np.uint8)
        arrays[f"q.{name}.dims"] = np.array([qc["cout"], qc["cin"], qc["cblk"], qc["no"], qc["nk"], qc["in_zp"], qc["out_zp"]], np.int32)

    # Aux FP16/FP32 weights
    for k, v in model["stage2.2_dw"].items():
        arrays[f"stage2.2_dw.{k}"] = v.astype("<f2")
    for k, v in model["stage2.3_ca"].items():
        arrays[f"stage2.3_ca.{k}"] = v.astype("<f2")
    for k, v in model["stage3_se_ctx"].items():
        arrays[f"stage3_se_ctx.{k}"] = v.astype(np.float32)
    for key in ("head_half", "convex.wc0", "convex.wc6"):
        w, b = model[key]
        arrays[f"fp.{key}.w"] = w.astype("<f2")
        arrays[f"fp.{key}.b"] = b.astype("<f2")
    arrays["convex.wc3_dw5.w"] = model["convex.wc3_dw5"]["w"].astype("<f2")
    arrays["convex.wc3_dw5.b"] = model["convex.wc3_dw5"]["b"].astype("<f2")

    with open(out_path, "wb") as f:
        np.savez(f, **arrays)
    return {"total_i8_bytes": total_i8, "num_arrays": len(arrays)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("onnx_model", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, default=None)
    ap.add_argument("--train-limit", type=int, default=32)
    ap.add_argument("--eval-limit", type=int, default=16)
    args = ap.parse_args()

    fp32 = extract_folded_fp32(args.onnx_model)
    scales = calibrate_scales(fp32, args.train_dir, limit=args.train_limit)
    model = build_i8_model(fp32, scales)
    stats = save_zdi8(model, args.output)
    print(
        f"Exported {args.output} ({model['width']}x{model['height']}): "
        f"{stats['total_i8_bytes']/1e6:.3f} MB packed INT8 HMX tiles ({stats['num_arrays']} arrays)"
    )

    if args.eval_dir is not None:
        sess = ort.InferenceSession(str(args.onnx_model), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        imgs = sorted(glob.glob(str(args.eval_dir / "*.png")))[: args.eval_limit]
        errs, corrs = [], []
        for p in imgs:
            im = Image.open(p).convert("RGB").resize((model["width"], model["height"]))
            x = np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0
            y_ref = sess.run(None, {inp_name: x[None]})[0][0, 0]
            y_sim = simulate_i8(model, x)
            rng = float(np.percentile(y_ref, 95) - np.percentile(y_ref, 5))
            errs.append(float(np.mean(np.abs(y_ref - y_sim)) / (rng + 1e-8) * 100.0))
            corrs.append(float(np.corrcoef(y_ref.ravel(), y_sim.ravel())[0, 1]))
        print(
            f"Bit-exact SM8650 INT8 HMX Sim vs FP32 ONNX ({len(imgs)} frames): "
            f"median err={np.median(errs):.2f}%, max err={np.max(errs):.2f}%, "
            f"median corr={np.median(corrs):.5f}, min corr={np.min(corrs):.5f}"
        )


if __name__ == "__main__":
    main()
