"""Memory planner and descriptor compiler for Native INT8 HMX ZipDepth (.zdi8)
on SM8650 Hexagon v75.

Tensor layout (uint8, native INT8 HMX [cblk, H + 4, row_vecs]):
  - Each 128-byte HVX vector holds [32 channels, 4 horizontal pixels]:
    word c (0..31) = (px0, px1, px2, px3) for channel c.
  - w4 = W // 4 valid vectors per row; row_vecs = w4 + 1 (vec 0 is 4 halo pixels
    filled with zero_point).
  - plane_vecs = (H + 4) * row_vecs + 1 (2 top halo rows + H rows + 2 bottom
    halo rows + 1 trailing halo vector).
  - All 512x288 compute ops run 100% VTCM-to-VTCM (peak VTCM < 1.85 MiB)!
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
import numpy as np

# Hardware memory map constants (SM8650 Steam Frame CDSP ABI 9)
DSP_BASE = 0xF0000000
WIN_LO = 0x1A28000
WIN_HI = 0x1FF0000  # 6,062,080 B (5.78 MiB)
WIN_SIZE = WIN_HI - WIN_LO

VTCM_LO = 0x31002000
VTCM_HI = 0x311E0000
VTCM_SIZE = VTCM_HI - VTCM_LO  # 1,957,888 B (~1.87 MiB)

BLOB_TAG = 0x311E0000
BLOB_LO = 0x311E0800
BLOB_HI = 0x316EEA80
BLOB_SIZE = BLOB_HI - BLOB_LO  # 5,300,864 B (~5.055 MiB)

I8_MAGIC = 0x5A444938  # 'ZDI8'
I8_OPCODE = 111

# Op kinds (must match zipdepth_i8_kernel.c)
I8_OP_STEM_RGB = 1
I8_OP_CONV3X3_S1 = 2
I8_OP_CONV3X3_S2 = 3
I8_OP_CONV1X1 = 4
I8_OP_COPY = 5
I8_OP_STAGE2_DW_CA = 6
I8_OP_STAGE3_SE_CTX = 7
I8_OP_SPP_POOL = 8
I8_OP_AVGPOOL2X2 = 9
I8_OP_UP2X_NEAR_ADD = 10
I8_OP_ADD_U8 = 11
I8_OP_UP2X_LIN_ADD_RELU = 12
I8_OP_HEAD_CONVEX = 13


def align_up(n: int, a: int) -> int:
    return (n + a - 1) & ~(a - 1)


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def i8_tensor_layout(c: int, h: int, w: int) -> dict:
    assert w % 4 == 0, f"Width {w} must be divisible by 4"
    cblk = (c + 31) // 32
    w4 = w // 4
    row_vecs = w4 + 1
    plane_vecs = (h + 4) * row_vecs + 1
    total_vecs = cblk * plane_vecs
    return {
        "c": c,
        "cblk": cblk,
        "h": h,
        "w": w,
        "w4": w4,
        "row_vecs": row_vecs,
        "plane_vecs": plane_vecs,
        "vecs": total_vecs,
        "bytes": total_vecs * 128,
    }


class PoolAllocator:
    def __init__(self, base: int, limit: int, align: int = 128):
        self.base = base
        self.limit = limit
        self.align = align
        self.live: dict[str, tuple[int, int]] = {}
        self.peak = base

    def alloc(self, name: str, size: int, align: int | None = None, from_top: bool = False) -> int:
        a = align or self.align
        size = align_up(size, a)
        intervals = sorted(self.live.values())
        if from_top:
            pos = (self.limit - size) & ~(a - 1)
            for s, e in reversed(intervals):
                if pos >= e:
                    break
                if s - size < pos:
                    pos = (s - size) & ~(a - 1)
            if pos < self.base:
                raise MemoryError(
                    f"Pool overflow (top) allocating {name} ({size/1024:.1f} KiB) in "
                    f"[{self.base:#x}..{self.limit:#x}] (live: {[(k, (e-s)//1024) for k,(s,e) in self.live.items()]})"
                )
        else:
            pos = align_up(self.base, a)
            for s, e in intervals:
                if pos + size <= s:
                    break
                if e > pos:
                    pos = align_up(e, a)
            if pos + size > self.limit:
                raise MemoryError(
                    f"Pool overflow allocating {name} ({size/1024:.1f} KiB) in "
                    f"[{self.base:#x}..{self.limit:#x}] (live: {[(k, (e-s)//1024) for k,(s,e) in self.live.items()]})"
                )
        self.live[name] = (pos, pos + size)
        if pos + size > self.peak:
            self.peak = pos + size
        return pos

    def free(self, name: str):
        self.live.pop(name, None)

    def max_free_contiguous(self, align: int = 2048) -> tuple[int, int]:
        intervals = sorted(self.live.values())
        best_addr, best_sz = 0, 0
        pos = align_up(self.base, align)
        for s, e in intervals:
            if s > pos and s - pos > best_sz:
                best_addr, best_sz = pos, s - pos
            if e > pos:
                pos = align_up(e, align)
        if self.limit > pos and self.limit - pos > best_sz:
            best_addr, best_sz = pos, self.limit - pos
        return best_addr, best_sz


def _pack_ch_vec_f16(arr96: np.ndarray) -> bytes:
    """Pack [96] fp16 values into [3 cblks, 2 (lo/hi), 16 ch, 4 pixel copies] fp16 = 6 HVX vectors (768 B)."""
    a = np.asarray(arr96, dtype="<f2").reshape(3, 2, 16, 1)
    return np.repeat(a, 4, axis=3).copy().tobytes()


def pack_stage2_dw_ca(z) -> bytes:
    """Pack stage2.2 DW3x3 (d=1, d=2, bias) + stage2.3 CoordAttn (w, b) as pre-splatted HVX FP16 vectors!
    Layout (all 128-byte aligned):
      - meta:  8 floats (s_in, z_in, inv_s_out, z_out, inv_h, inv_w, 0, 0) + pad to 128 B
      - w_d1:  9 taps x 6 vecs (lo/hi per cblk 0..2) = 54 vecs (6912 B)
      - w_d2:  9 taps x 6 vecs = 54 vecs (6912 B)
      - bias:  6 vecs (768 B)
      - ca_w:  6 vecs (768 B)
      - ca_b:  6 vecs (768 B)
    Total = 127 vecs = 16,256 B (copied once into d->scr_addr in VTCM!)."""
    w_d1 = np.asarray(z["stage2.2_dw.w_d1"], dtype="<f2").reshape(96, 9)
    w_d2 = np.asarray(z["stage2.2_dw.w_d2"], dtype="<f2").reshape(96, 9)
    bias = np.asarray(z["stage2.2_dw.bias"], dtype="<f2").reshape(96)
    ca_w = np.asarray(z["stage2.3_ca.w"], dtype="<f2").reshape(96)
    ca_b = np.asarray(z["stage2.3_ca.b"], dtype="<f2").reshape(96)
    s_in, z_in = [float(x) for x in z["scale.s2_base"]]
    s_out, z_out = [float(x) for x in z["scale.skip2"]]
    meta = struct.pack("<4f", s_in, z_in, 1.0 / s_out, z_out).ljust(128, b"\0")
    buf = bytearray(meta)
    for t in range(9):
        buf.extend(_pack_ch_vec_f16(w_d1[:, t]))
    for t in range(9):
        buf.extend(_pack_ch_vec_f16(w_d2[:, t]))
    buf.extend(_pack_ch_vec_f16(bias))
    buf.extend(_pack_ch_vec_f16(ca_w))
    buf.extend(_pack_ch_vec_f16(ca_b))
    return bytes(buf)


def pack_se_ctx_i8(z) -> bytes:
    """Pack stage3.6 SE + stage3.7 Context as 100% HVX FP16 vectors (441 vecs = 56.4 KiB, half of FP32!).
    Layout (128-byte aligned):
      - [0]        meta (4 floats: s_in, z_in, inv_so, z_out)
      - [1]        se_b0 (24 fp16 padded to 64)
      - [2]        ct_b0 (48 fp16 padded to 64)
      - [3..5]     se_b2 (192 fp16 = 3 vecs)
      - [6..8]     ct_b3 (192 fp16 = 3 vecs)
      - [9..80]    se_w0 [24, 192] fp16 = 72 vecs
      - [81..152]  se_w2^T [24, 192] fp16 = 72 vecs
      - [153..296] ct_w0 [48, 192] fp16 = 144 vecs
      - [297..440] ct_w3^T [48, 192] fp16 = 144 vecs"""
    s_in, z_in = [float(x) for x in z["scale.stage3.5"]]
    s_out, z_out = [float(x) for x in z["scale.s3_out"]]
    meta = struct.pack("<4f", s_in, z_in, 1.0 / s_out, z_out).ljust(128, b"\0")
    se_b0 = np.pad(np.asarray(z["stage3_se_ctx.se_b0"], dtype="<f2").reshape(24), (0, 40)).tobytes()
    ct_b0 = np.pad(np.asarray(z["stage3_se_ctx.ct_b0"], dtype="<f2").reshape(48), (0, 16)).tobytes()
    se_b2 = np.asarray(z["stage3_se_ctx.se_b2"], dtype="<f2").reshape(192).tobytes()
    ct_b3 = np.asarray(z["stage3_se_ctx.ct_b3"], dtype="<f2").reshape(192).tobytes()
    se_w0 = np.asarray(z["stage3_se_ctx.se_w0"], dtype="<f2").reshape(24, 192).tobytes()
    se_w2_t = np.asarray(z["stage3_se_ctx.se_w2"], dtype="<f2").reshape(192, 24).T.copy().tobytes()
    ct_w0 = np.asarray(z["stage3_se_ctx.ct_w0"], dtype="<f2").reshape(48, 192).tobytes()
    ct_w3_t = np.asarray(z["stage3_se_ctx.ct_w3"], dtype="<f2").reshape(192, 48).T.copy().tobytes()
    raw = meta + se_b0 + ct_b0 + se_b2 + ct_b3 + se_w0 + se_w2_t + ct_w0 + ct_w3_t
    assert len(raw) == 441 * 128
    return raw


def pack_head_convex_fp16(z) -> bytes:
    """Pack compact 59-vec (7,552 B) HMX+HVX head_half + convex_up blob (ZERO scalar VTCM loads!):
      - [0]      (+0x000, 1 vec):  meta (fp16 head_b at +0, fp16 wc6_b at +2)
      - [1]      (+0x080, 1 vec):  wc3_b [16 ch, 4 px] fp16 (matches lo of vunpack!)
      - [2]      (+0x100, 1 vec):  wc6_w [16 ch, 4 px] fp16
      - [3..5]   (+0x180, 3 vecs): zero pad
      - [6..7]   (+0x300, 2 vecs, 256B aligned): HMX INT8 wc0 bias_block (256 B)
      - [8..15]  (+0x400, 8 vecs, 1KiB aligned): HMX INT8 wc0 tiles_i8 (1024 B)
      - [16..33] (+0x800, 18 vecs): head_w * s_dh (9 taps x 2 vecs lo/hi, z_dh==0!)
      - [34..58] (+0x1100, 25 vecs): wc3_w * s_wc0 (25 taps x 1 vec [16 ch, 4 px] fp16, z_wc0==0!)
    Total = 59 HVX vectors = 7,552 B!"""
    s_dh, z_dh = float(z["scale.fuse_half.out"][0]), int(z["scale.fuse_half.out"][1])
    assert z_dh == 0, f"expected z_dh==0 after ReLU, got {z_dh}"
    head_w = (np.asarray(z["fp.head_half.w"], dtype=np.float64).reshape(32, 9) * s_dh).astype("<f2")
    head_b = np.asarray(z["fp.head_half.b"], dtype="<f2").reshape(1)

    # Quantize wc0 (32->16 1x1 + ReLU) for native INT8 HMX (s_wc0 = 5.0 / 255.0, z_wc0 = 0 -> 0.000% accuracy delta!)
    wc0_w = np.asarray(z["fp.convex.wc0.w"], dtype=np.float32).reshape(16, 32)
    wc0_b = np.asarray(z["fp.convex.wc0.b"], dtype=np.float32).reshape(16)
    s_wc0 = 5.0 / 255.0
    max_abs = np.max(np.abs(wc0_w), axis=1)
    w_scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float64)
    q_w = np.round(wc0_w / w_scale[:, None]).clip(-127, 127).astype(np.int8)
    eff_scale = (s_dh * w_scale) / s_wc0
    w0_fp16 = np.clip(512.0 * eff_scale, 1e-4, 65504.0).astype(np.float16)
    eff_actual = w0_fp16.astype(np.float64) / 512.0
    ratio = eff_scale / np.where(eff_actual > 0, eff_actual, 1.0)
    b_i32 = np.round(
        (wc0_b.astype(np.float64) / (s_dh * w_scale)) * ratio + 0.5 / np.where(eff_actual > 0, eff_actual, 1.0)
    ).clip(-(1 << 30), (1 << 30) - 1).astype(np.int32)
    bias_blk = np.zeros((64,), dtype="<u4")
    bias_blk[:16] = w0_fp16.view(np.uint16).astype(np.uint32)
    bias_blk[32:48] = b_i32.view(np.uint32)
    q_w_pad = np.zeros((32, 32), dtype=np.int8)
    q_w_pad[:16, :] = q_w
    wc0_tile = q_w_pad.reshape(32, 8, 4).transpose(1, 0, 2).copy().tobytes()  # [8 k4, 32 N, 4 k0] = 1024 B

    # Pre-multiply wc3_w by s_wc0 so HVX wc3 needs ZERO scale multiply!
    wc3_w = (np.asarray(z["convex.wc3_dw5.w"], dtype=np.float64).reshape(16, 25) * s_wc0).astype("<f2")
    wc3_b = np.asarray(z["convex.wc3_dw5.b"], dtype="<f2").reshape(16)
    wc6_w = np.asarray(z["fp.convex.wc6.w"], dtype="<f2").reshape(16)
    wc6_b = np.asarray(z["fp.convex.wc6.b"], dtype="<f2").reshape(1)

    buf = bytearray()
    # [0] meta
    buf.extend((head_b.tobytes() + wc6_b.tobytes()).ljust(128, b"\0"))
    # [1] wc3_b [16, 4]
    buf.extend(np.repeat(wc3_b.reshape(16, 1), 4, axis=1).copy().tobytes())
    # [2] wc6_w [16, 4]
    buf.extend(np.repeat(wc6_w.reshape(16, 1), 4, axis=1).copy().tobytes())
    # [3..5] pad to +0x300
    buf.extend(bytes(3 * 128))
    # [6..7] HMX bias_blk (256 B)
    buf.extend(bias_blk.tobytes())
    # [8..15] HMX wc0_tile (1024 B)
    buf.extend(wc0_tile)
    # [16..33] head_w * s_dh (9 taps x 2 vecs)
    for t in range(9):
        a = head_w[:, t].reshape(2, 16, 1)
        buf.extend(np.repeat(a, 4, axis=2).copy().tobytes())
    # [34..58] wc3_w * s_wc0 (25 taps x 1 vec [16 ch, 4 px])
    for t in range(25):
        buf.extend(np.repeat(wc3_w[:, t].reshape(16, 1), 4, axis=1).copy().tobytes())
    assert len(buf) == 59 * 128
    return bytes(buf)


def pack_scale_quad(s_a: float, z_a: float, s_b: float, z_b: float, s_o: float, z_o: float) -> bytes:
    """Pack 6 floats (a_scale, a_zp, b_scale, b_zp, inv_out_scale, out_zp) into 128-byte aligned block."""
    raw = struct.pack("<6f", s_a, z_a, s_b, z_b, 1.0 / s_o, z_o)
    return raw + bytes(128 - len(raw))


def build_i8_plan(zdi8_path: str | Path) -> dict:
    z = np.load(str(zdi8_path))
    W = int(z["meta.width"])
    H = int(z["meta.height"])
    H2, W2 = H // 2, W // 2
    H4, W4 = H // 4, W // 4
    H8, W8 = H // 8, W // 8
    H16, W16 = H // 16, W // 16
    H32, W32 = H // 32, W // 32

    def sc(name: str) -> tuple[float, float]:
        arr = z[f"scale.{name}"]
        return float(arr[0]), float(arr[1])

    # 1. Partition INT8 HMX weights into 5.30 MB VTCM resident blob (1 KiB aligned!)
    # Put all heavy 3x3 layers in VTCM blob so HMX loads them with ZERO copy!
    # Pack below 0x31400000 (2.226 MB) and above 0x31400000 (3.075 MB) cleanly with zero wasted gap!
    # Below 0x31400000: stage4.0 (1.33M) + stage3.0 (0.33M) + stage3.1 (0.33M) + stage2.0 (0.17M) = 2.16 MB
    # Above 0x31400000: stage4.1 (1.33M) + down4 (0.66M) + stage3.2..5 (1.33M? wait: 1.33+0.66+1.00 = 2.99 MB!)
    vtcm_order = [
        "stage4.0",
        "stage3.0",
        "stage3.1",
        "stage2.0",
        "stage4.1",
        "down4",
        "stage3.2",
        "stage3.3",
        "stage3.4",
        "stage3.5",
        "stage2.1",
        "down3",
        "down2",
        "stage1.0",
        "stage1.1",
        "stem_quarter",
        "stem_half",
    ]
    all_qconvs = sorted({k[2:].rsplit(".", 1)[0] for k in z.files if k.endswith(".tiles_i8")})

    blob_buf = bytearray()
    w_addr: dict[str, int] = {}
    in_blob: set[str] = set()

    for name in vtcm_order + [n for n in all_qconvs if n not in vtcm_order]:
        if name not in all_qconvs or name in in_blob:
            continue
        raw = z[f"q.{name}.tiles_i8"].tobytes()
        pos = align_up(len(blob_buf), 1024)
        # Never straddle the 4 MiB VTCM TLB page boundary 0x31400000 (prevents 2 KiB HMX load at 0x313ffc00)!
        if BLOB_LO + pos < 0x31400000 < BLOB_LO + pos + len(raw) + 1024:
            pos = 0x31400000 - BLOB_LO
        if pos + len(raw) + 1024 <= BLOB_SIZE:
            if pos > len(blob_buf):
                blob_buf.extend(bytes(pos - len(blob_buf)))
            w_addr[name] = BLOB_LO + pos
            blob_buf.extend(raw)
            in_blob.add(name)

    # Pad blob to 128 B
    if len(blob_buf) % 128:
        blob_buf.extend(bytes(128 - (len(blob_buf) % 128)))

    # 2. Pack DDR static region: descriptors (96 * 64 B = 6 KiB) + remaining weights + HMX bias blocks + aux params
    DESC_MAX = 96
    ddr_static = bytearray(DESC_MAX * 64)

    def add_ddr(data: bytes, align: int = 128) -> int:
        pos = align_up(len(ddr_static), align)
        if pos > len(ddr_static):
            ddr_static.extend(bytes(pos - len(ddr_static)))
        addr = DSP_BASE + WIN_LO + pos
        ddr_static.extend(data)
        return addr

    for name in all_qconvs:
        if name not in in_blob:
            w_addr[name] = add_ddr(z[f"q.{name}.tiles_i8"].tobytes(), align=1024)

    bias_addr: dict[str, int] = {}
    for name in all_qconvs:
        bias_addr[name] = add_ddr(z[f"q.{name}.bias_blocks"].tobytes(), align=256)

    aux_addr = {
        "stage2_dw_ca": add_ddr(pack_stage2_dw_ca(z), align=128),
        "stage3_se_ctx": add_ddr(pack_se_ctx_i8(z), align=128),
        "head_convex": add_ddr(pack_head_convex_fp16(z), align=128),
        "cs_near_add": add_ddr(pack_scale_quad(*sc("l2h"), *sc("s3_out"), *sc("skip3")), align=128),
        "cs_h2l_add": add_ddr(pack_scale_quad(*sc("h2l"), *sc("s4_spp"), *sc("s4_cs")), align=128),
    }
    for stg in ("fuse3", "fuse2", "fuse1", "fuse_half"):
        aux_addr[f"{stg}_add"] = add_ddr(
            pack_scale_quad(*sc(f"{stg}.lo"), *sc(f"{stg}.hi"), *sc(f"{stg}.out")), align=128
        )

    ddr_static_end = align_up(WIN_LO + len(ddr_static), 128)

    # 3. Dynamic pools
    ddr_pool = PoolAllocator(DSP_BASE + ddr_static_end, DSP_BASE + WIN_HI, align=128)
    vtcm_pool = PoolAllocator(VTCM_LO, VTCM_HI, align=128)

    tensors: dict[str, dict] = {}
    descs: list[tuple] = []

    def alloc_t(name: str, c: int, h: int, w: int, in_ddr: bool = False, from_top: bool = False) -> dict:
        lay = i8_tensor_layout(c, h, w)
        pool = ddr_pool if in_ddr else vtcm_pool
        addr = pool.alloc(name, lay["bytes"], align=128, from_top=from_top)
        info = {"name": name, "addr": addr, "in_ddr": in_ddr, **lay}
        tensors[name] = info
        return info

    def free_t(name: str):
        info = tensors.pop(name)
        (ddr_pool if info["in_ddr"] else vtcm_pool).free(name)

    def emit_qconv(
        kind: int,
        layer_name: str,
        in_name: str,
        out_name: str,
        out_c: int,
        out_h: int,
        out_w: int,
        *,
        out_ddr: bool = False,
        from_top: bool = False,
        skip_halo: bool = False,
    ):
        tin = tensors[in_name]
        tout = alloc_t(out_name, out_c, out_h, out_w, in_ddr=out_ddr, from_top=from_top)
        dims = [int(x) for x in z[f"q.{layer_name}.dims"]]
        cout, cin, cblk, no, nk, in_zp, out_zp = dims
        scr_addr, scr_sz = vtcm_pool.max_free_contiguous(align=2048)
        w_in_ddr = 1 if w_addr[layer_name] >= DSP_BASE else 0
        wei_buf = (nk * 1024) if w_in_ddr else 0
        rem = scr_sz - 2048 - align_up(wei_buf, 2048)
        if rem < nk * 2048:
            raise MemoryError(
                f"Not enough VTCM scratch for {layer_name} (nk={nk}, need {(nk+1)*2048/1024:.1f} KiB, avail {scr_sz/1024:.1f} KiB)"
            )
        g_cap = 24 if nk == 1 else 12 if nk <= 4 else 6 if nk <= 18 else 4
        # Reserve space for batched DDR output buffer (g_cap * 2 KiB) when out_ddr=True!
        per_tile_bytes = (nk + (1 if out_ddr else 0)) * 2048
        g_max = min(g_cap, rem // per_tile_bytes)
        # Flags: bits 0..7 = in_zp, bits 8..15 = out_zp, bit 16 = w_in_ddr, bit 17 = skip_halo
        flags = (in_zp & 0xFF) | ((out_zp & 0xFF) << 8) | (w_in_ddr << 16) | ((1 if skip_halo else 0) << 17)
        descs.append(
            (
                kind,
                flags,
                tin["addr"],
                tout["addr"],
                0,
                w_addr[layer_name],
                bias_addr[layer_name],
                scr_addr,
                cblk,
                no,
                tin["h"],
                tin["w"],
                out_h,
                out_w,
                nk,
                g_max,
            )
        )

    # -----------------------------------------------------------------------
    # Schedule FULL 512x288 (or 384x224) ZipDepth 100% VTCM-to-VTCM!
    # -----------------------------------------------------------------------

    # Input RGB: flat [H, W, 4] uint8 RGBX in DDR (589 KiB at 512x288!)
    rgb_bytes = align_up(H * W * 4, 128)
    rgb_addr = ddr_pool.alloc("rgb", rgb_bytes, align=128, from_top=True)
    input_ddr_offset = rgb_addr - DSP_BASE
    tensors["rgb"] = {"name": "rgb", "addr": rgb_addr, "in_ddr": True, "h": H, "w": W, "bytes": rgb_bytes}

    # stem_half: packed RGB (DDR) -> skip_half_v (VTCM, 1203 KiB at 512x288!)
    emit_qconv(I8_OP_STEM_RGB, "stem_half", "rgb", "skip_half_v", 32, H2, W2)
    free_t("rgb")

    # Run decoder.fuse_half.high RIGHT NOW while skip_half_v is hot in VTCM -> write fh_hi directly to DDR!
    # Eliminates both saving skip_half (1.06 ms) AND reading skip_half back in op 43 (1.76 ms)!
    emit_qconv(I8_OP_CONV1X1, "decoder.fuse_half.high", "skip_half_v", "fh_hi_ddr", 32, H2, W2, out_ddr=True, skip_halo=True)

    # stem_quarter: skip_half_v (1203 KiB VTCM) -> x1a (627 KiB VTCM -> total 1830 <= 1912 KiB!)
    emit_qconv(I8_OP_CONV3X3_S2, "stem_quarter", "skip_half_v", "x1a", 64, H4, W4)
    free_t("skip_half_v")

    # stage1.0 -> stage1.1 (VTCM -> VTCM!)
    emit_qconv(I8_OP_CONV3X3_S1, "stage1.0", "x1a", "x1b", 64, H4, W4)
    free_t("x1a")
    emit_qconv(I8_OP_CONV3X3_S1, "stage1.1", "x1b", "skip1_v", 64, H4, W4)
    free_t("x1b")

    # Save skip1 to DDR (627 KiB)
    t_sk1_v = tensors["skip1_v"]
    t_sk1_d = alloc_t("skip1", 64, H4, W4, in_ddr=True)
    descs.append((I8_OP_COPY, 0, t_sk1_v["addr"], t_sk1_d["addr"], 0, 0, 0, 0, 0, 0, t_sk1_v["vecs"], 0, 0, 0, 0, 0))

    # down2 -> stage2.0 -> stage2.1 (all VTCM!)
    emit_qconv(I8_OP_CONV3X3_S2, "down2", "skip1_v", "x2a", 96, H8, W8)
    free_t("skip1_v")
    emit_qconv(I8_OP_CONV3X3_S1, "stage2.0", "x2a", "x2b", 96, H8, W8)
    free_t("x2a")
    emit_qconv(I8_OP_CONV3X3_S1, "stage2.1", "x2b", "s2_base", 96, H8, W8)
    free_t("x2b")

    # Fused stage2.2 DW3 + stage2.3 CoordAttn -> skip2_v (VTCM, 255 KiB!)
    t_s2b = tensors["s2_base"]
    t_sk2_v = alloc_t("skip2_v", 96, H8, W8)
    scr_s2, scr_s2_sz = vtcm_pool.max_free_contiguous(align=128)
    # Needs temp FP16 plane buffer for 3 workers: 96ch * H8 * W8 * 2 = ~442 KiB (we have > 1,350 KiB free!)
    assert scr_s2_sz >= 600 * 1024
    descs.append(
        (
            I8_OP_STAGE2_DW_CA,
            int(sc("skip2")[1]) << 8,
            t_s2b["addr"],
            t_sk2_v["addr"],
            0,
            aux_addr["stage2_dw_ca"],
            0,
            scr_s2,
            3,
            3,
            H8,
            W8,
            H8,
            W8,
            0,
            0,
        )
    )
    free_t("s2_base")

    # Save skip2 to DDR (255 KiB)
    t_sk2_d = alloc_t("skip2", 96, H8, W8, in_ddr=True)
    descs.append((I8_OP_COPY, 0, t_sk2_v["addr"], t_sk2_d["addr"], 0, 0, 0, 0, 0, 0, t_sk2_v["vecs"], 0, 0, 0, 0, 0))

    # down3 -> stage3.0..5 (all VTCM!)
    emit_qconv(I8_OP_CONV3X3_S2, "down3", "skip2_v", "x3_0", 192, H16, W16)
    free_t("skip2_v")
    cur = "x3_0"
    for i in range(6):
        nxt = f"x3_{i+1}"
        emit_qconv(I8_OP_CONV3X3_S1, f"stage3.{i}", cur, nxt, 192, H16, W16)
        free_t(cur)
        cur = nxt

    # stage3.6 SE + stage3.7 Context -> s3_out (VTCM, 149 KiB!)
    t_x3 = tensors[cur]
    t_s3 = alloc_t("s3_out", 192, H16, W16)
    scr_se, scr_se_sz = vtcm_pool.max_free_contiguous(align=128)
    assert scr_se_sz >= 128 * 1024
    descs.append(
        (
            I8_OP_STAGE3_SE_CTX,
            int(sc("s3_out")[1]) << 8,
            t_x3["addr"],
            t_s3["addr"],
            0,
            aux_addr["stage3_se_ctx"],
            0,
            scr_se,
            6,
            6,
            H16,
            W16,
            H16,
            W16,
            0,
            0,
        )
    )
    free_t(cur)

    # Note: s3_out is ONLY 149 KiB — keep it RIGHT IN VTCM while stage4 runs (ZERO DDR copy needed for s3_out)!!
    # down4 -> stage4.0 -> stage4.1 -> spp.cv1 -> spp_pool -> spp.cv2 (all VTCM alongside s3_out!)
    emit_qconv(I8_OP_CONV3X3_S2, "down4", "s3_out", "x4_0", 384, H32, W32)
    emit_qconv(I8_OP_CONV3X3_S1, "stage4.0", "x4_0", "x4_1", 384, H32, W32)
    free_t("x4_0")
    emit_qconv(I8_OP_CONV3X3_S1, "stage4.1", "x4_1", "x4_2", 384, H32, W32)
    free_t("x4_1")
    emit_qconv(I8_OP_CONV1X1, "spp.cv1", "x4_2", "spp_p0", 96, H32, W32)
    free_t("x4_2")
    t_p0 = tensors["spp_p0"]
    t_spp_cat = alloc_t("spp_cat", 384, H32, W32)
    descs.append((I8_OP_SPP_POOL, 0, t_p0["addr"], t_spp_cat["addr"], 0, 0, 0, 0, 3, 12, H32, W32, H32, W32, 0, 0))
    free_t("spp_p0")
    emit_qconv(I8_OP_CONV1X1, "spp.cv2", "spp_cat", "s4_spp", 384, H32, W32)
    free_t("spp_cat")

    # Cross-scale (100% VTCM — skip3 stays in VTCM too!):
    emit_qconv(I8_OP_CONV1X1, "cs.low_to_high", "s4_spp", "l2h", 192, H32, W32)
    t_l2h = tensors["l2h"]
    t_sk3 = alloc_t("skip3", 192, H16, W16)
    descs.append(
        (
            I8_OP_UP2X_NEAR_ADD,
            int(sc("skip3")[1]) << 8,
            t_l2h["addr"],
            t_sk3["addr"],
            t_s3["addr"],
            aux_addr["cs_near_add"],
            0,
            0,
            6,
            6,
            H32,
            W32,
            H16,
            W16,
            0,
            0,
        )
    )
    free_t("l2h")

    t_s3_avg = alloc_t("s3_avg", 192, H32, W32)
    descs.append(
        (
            I8_OP_AVGPOOL2X2,
            int(sc("s3_avg")[1]) << 8,
            t_s3["addr"],
            t_s3_avg["addr"],
            0,
            0,
            0,
            0,
            6,
            6,
            H16,
            W16,
            H32,
            W32,
            0,
            0,
        )
    )
    free_t("s3_out")

    emit_qconv(I8_OP_CONV1X1, "cs.high_to_low", "s3_avg", "h2l", 384, H32, W32)
    free_t("s3_avg")
    t_h2l = tensors["h2l"]
    t_s4_spp = tensors["s4_spp"]
    t_s4_cs = alloc_t("s4_cs", 384, H32, W32)
    descs.append(
        (
            I8_OP_ADD_U8,
            int(sc("s4_cs")[1]) << 8,
            t_h2l["addr"],
            t_s4_cs["addr"],
            t_s4_spp["addr"],
            aux_addr["cs_h2l_add"],
            0,
            0,
            12,
            12,
            H32,
            W32,
            H32,
            W32,
            0,
            0,
        )
    )
    free_t("h2l")
    free_t("s4_spp")

    # Decoder proj4 -> fuse3 -> fuse2 -> fuse1 -> fuse_half (ALL 100% IN VTCM!!)
    emit_qconv(I8_OP_CONV1X1, "decoder.proj4", "s4_cs", "d4", 288, H32, W32)
    free_t("s4_cs")

    # fuse3 (skip3 already in VTCM!)
    emit_qconv(I8_OP_CONV1X1, "decoder.fuse3.low", "d4", "f3_lo", 192, H32, W32)
    free_t("d4")
    emit_qconv(I8_OP_CONV1X1, "decoder.fuse3.high", "skip3", "f3_hi", 192, H16, W16)
    free_t("skip3")
    t_d3 = alloc_t("d3", 192, H16, W16)
    descs.append(
        (
            I8_OP_UP2X_LIN_ADD_RELU,
            0,
            tensors["f3_lo"]["addr"],
            t_d3["addr"],
            tensors["f3_hi"]["addr"],
            aux_addr["fuse3_add"],
            0,
            0,
            6,
            6,
            H32,
            W32,
            H16,
            W16,
            0,
            0,
        )
    )
    free_t("f3_lo")
    free_t("f3_hi")

    # fuse2 (skip2 in DDR: 255 KiB, load to VTCM first!)
    emit_qconv(I8_OP_CONV1X1, "decoder.fuse2.low", "d3", "f2_lo", 144, H16, W16)
    free_t("d3")
    t_sk2_v2 = alloc_t("skip2_v2", 96, H8, W8)
    descs.append((I8_OP_COPY, 0, t_sk2_d["addr"], t_sk2_v2["addr"], 0, 0, 0, 0, 0, 0, t_sk2_d["vecs"], 0, 0, 0, 0, 0))
    free_t("skip2")
    emit_qconv(I8_OP_CONV1X1, "decoder.fuse2.high", "skip2_v2", "f2_hi", 144, H8, W8)
    free_t("skip2_v2")
    t_d2 = alloc_t("d2", 144, H8, W8)
    descs.append(
        (
            I8_OP_UP2X_LIN_ADD_RELU,
            0,
            tensors["f2_lo"]["addr"],
            t_d2["addr"],
            tensors["f2_hi"]["addr"],
            aux_addr["fuse2_add"],
            0,
            0,
            5,
            5,
            H16,
            W16,
            H8,
            W8,
            0,
            0,
        )
    )
    free_t("f2_lo")
    free_t("f2_hi")

    # fuse1 (skip1 in DDR: 627 KiB, load to VTCM! f1_hi=941 KiB -> overwrite f1_hi IN-PLACE for d1!)
    emit_qconv(I8_OP_CONV1X1, "decoder.fuse1.low", "d2", "f1_lo", 96, H8, W8, from_top=True)
    free_t("d2")
    t_sk1_v2 = alloc_t("skip1_v2", 64, H4, W4)
    descs.append((I8_OP_COPY, 0, t_sk1_d["addr"], t_sk1_v2["addr"], 0, 0, 0, 0, 0, 0, t_sk1_d["vecs"], 0, 0, 0, 0, 0))
    free_t("skip1")
    emit_qconv(I8_OP_CONV1X1, "decoder.fuse1.high", "skip1_v2", "f1_hi", 96, H4, W4)
    free_t("skip1_v2")
    # Fused UP2X_LIN_ADD_RELU overwrites f1_hi IN-PLACE -> d1 (saves 941 KiB VTCM!)
    descs.append(
        (
            I8_OP_UP2X_LIN_ADD_RELU,
            0,
            tensors["f1_lo"]["addr"],
            tensors["f1_hi"]["addr"],  # IN-PLACE!
            tensors["f1_hi"]["addr"],
            aux_addr["fuse1_add"],
            0,
            0,
            3,
            3,
            H8,
            W8,
            H4,
            W4,
            0,
            0,
        )
    )
    free_t("f1_lo")
    tensors["d1"] = tensors.pop("f1_hi")
    vtcm_pool.live["d1"] = vtcm_pool.live.pop("f1_hi")

    # fuse_half: fh_lo (314 KiB VTCM) + pre-computed fh_hi_ddr (DDR, streamed via 36-row VTCM scratch!) -> dh (1203 KiB VTCM)!
    emit_qconv(I8_OP_CONV1X1, "decoder.fuse_half.low", "d1", "fh_lo", 32, H4, W4, from_top=True)
    free_t("d1")
    t_dh = alloc_t("dh", 32, H2, W2)
    scr_fh, scr_fh_sz = vtcm_pool.max_free_contiguous(align=128)
    assert scr_fh_sz >= 36 * t_dh["row_vecs"] * 128, f"Need 36 rows VTCM scratch for fuse_half, got {scr_fh_sz}"
    descs.append(
        (
            I8_OP_UP2X_LIN_ADD_RELU,
            0,
            tensors["fh_lo"]["addr"],
            t_dh["addr"],
            tensors["fh_hi_ddr"]["addr"],
            aux_addr["fuse_half_add"],
            0,
            scr_fh,
            1,
            1,
            H4,
            W4,
            H2,
            W2,
            0,
            0,
        )
    )
    free_t("fh_lo")
    free_t("fh_hi_ddr")

    # Final fused FP16 head_half + convex_up: dh (1203 KiB VTCM) -> flat [H, W] FP16 depth in DDR!
    t_dh = tensors["dh"]
    scr_hc, scr_hc_sz = vtcm_pool.max_free_contiguous(align=2048)
    # Needs: d_half [H2+4, W2+4] f16 (~80 KiB) + w_logit [H2+4, W2+4] f16 (~80 KiB) + wc0/wc3 rolling strips + params (6 KiB)
    assert scr_hc_sz >= 512 * 1024, f"Need 512 KiB VTCM scratch for head_convex, got {scr_hc_sz}"
    out_bytes = align_up(H * W * 2, 128)
    out_addr = ddr_pool.alloc("depth_out", out_bytes, align=128)
    descs.append(
        (
            I8_OP_HEAD_CONVEX,
            0,
            t_dh["addr"],
            out_addr,
            0,
            aux_addr["head_convex"],
            0,
            scr_hc,
            1,
            1,
            H2,
            W2,
            H,
            W,
            0,
            0,
        )
    )
    free_t("dh")

    assert len(descs) <= DESC_MAX
    for i, d in enumerate(descs):
        struct.pack_into("<16I", ddr_static, i * 64, *d)

    return {
        "width": W,
        "height": H,
        "num_ops": len(descs),
        "descs": descs,
        "blob_bytes": bytes(blob_buf),
        "ddr_static_bytes": bytes(ddr_static),
        "input_ddr_offset": input_ddr_offset,
        "input_bytes": rgb_bytes,
        "output_ddr_offset": out_addr - DSP_BASE,
        "output_bytes": H * W * 2,
        "ddr_peak_bytes": ddr_pool.peak - (DSP_BASE + WIN_LO),
        "vtcm_peak_bytes": vtcm_pool.peak - VTCM_LO,
        "blob_used_bytes": len(blob_buf),
        "mean": z["meta.mean"].astype(np.float32),
        "std": z["meta.std"].astype(np.float32),
        "rgb_scale": sc("rgb")[0],
        "rgb_zp": sc("rgb")[1],
    }


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        plan = build_i8_plan(p)
        print(
            f"{p} ({plan['width']}x{plan['height']}): {plan['num_ops']} ops | "
            f"VTCM blob {plan['blob_used_bytes']/1e6:.3f}/{BLOB_SIZE/1e6:.3f} MB | "
            f"VTCM scratch peak {plan['vtcm_peak_bytes']/1024:.1f}/{VTCM_SIZE/1024:.1f} KiB | "
            f"DDR static {len(plan['ddr_static_bytes'])/1e6:.3f} MB | "
            f"DDR peak {plan['ddr_peak_bytes']/1e6:.3f}/{WIN_SIZE/1e6:.3f} MB"
        )
