"""Memory planner and descriptor compiler for ZipDepth on Hexagon v75 (FrameNPU).

Produces a static execution plan for a .zdnpu model:
  - Packs largest INT8 HMX weights into the 5.06 MiB VTCM resident blob
    (0x311e0800..0x316eea80), uploaded once at startup via ZD_OP_COPY_BLOB.
  - Packs remaining INT8 weights, FP16 scales/biases, aux weights, and the
    descriptor table into the DDR shared window (0x1a40000..0x1ff0000).
  - Allocates every intermediate tensor into scratch VTCM (0x31002000..0x311e0000)
    whenever input+output+scratch fit, or DDR window with lifetime reuse for
    large-spatial tensors (so both 384x224 and 512x288 run with zero host
    roundtrips and zero strip-tiling).
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# Hardware memory map constants (SM8650 Steam Frame CDSP ABI 9)
# ---------------------------------------------------------------------------

DSP_BASE = 0xF0000000
CACHED_DELTA = 0x69000000
DSP_CACHED_BASE = DSP_BASE - CACHED_DELTA  # 0x87000000 (L2-cached DDR alias)

# DDR shared window (offset from DSP_BASE)
# Inside framenpu's canary-soaked verified arena [0x1A22000..0x2000000], keeping
# [0x1A22000..0x1A28000] untouched for CONTROL/STATE/refusal record.
WIN_LO = 0x1A28000
WIN_HI = 0x1FF0000  # 6,062,080 bytes (5.781 MiB)
WIN_SIZE = WIN_HI - WIN_LO

# Scratch VTCM (0x31002000 .. 0x311e0000)
VTCM_LO = 0x31002000
VTCM_HI = 0x311E0000
VTCM_SIZE = VTCM_HI - VTCM_LO  # 1,957,888 bytes (~1.87 MiB)

# Resident VTCM blob (FeatureNN model-blob region, 0x311e0000 .. 0x316eea80)
# First 2 KiB (0x311e0000..0x311e0800) holds the residency tag vector.
BLOB_TAG = 0x311E0000
BLOB_LO = 0x311E0800
BLOB_HI = 0x316EEA80
BLOB_SIZE = BLOB_HI - BLOB_LO  # 5,300,864 bytes (~5.055 MiB)

# Op kinds (must match zipdepth_kernel.c)
ZD_OP_CONV3X3_S1 = 1
ZD_OP_CONV3X3_S2 = 2
ZD_OP_CONV1X1 = 3
ZD_OP_COPY = 4
ZD_OP_DW3X3_D12 = 5
ZD_OP_COORD_ATTN = 6
ZD_OP_SE_CTX = 7
ZD_OP_SPP_POOL = 8
ZD_OP_AVGPOOL2X2 = 9
ZD_OP_UP2X_NEAR = 10
ZD_OP_UP2X_LIN = 11
ZD_OP_DW5X5 = 12
ZD_OP_CONVEX_UP = 13
ZD_OP_COPY_BLOB = 14

FLAG_RELU = 1
FLAG_HAS_RES = 2
FLAG_ROW_CACHE = 4

ZD_MAGIC = 0x5A444E50  # 'ZDNP'
ZD_OPCODE = 111


def align_up(n: int, a: int) -> int:
    return (n + a - 1) & ~(a - 1)


# ---------------------------------------------------------------------------
# Row-aligned halo tensor layout (matches zipdepth_kernel.c)
# ---------------------------------------------------------------------------
# Each channel-pair plane has:
#   w_blocks = ceil(W / 32)
#   row_vecs = w_blocks + 1   (vec 0 of each row is 32 zero halo words)
#   plane_vecs = (H + 4) * row_vecs + 1
# Pixel (y, x) in pair p lives at vector:
#   p * plane_vecs + (y + 2) * row_vecs + 1 + (x // 32), word (x % 32).
# ---------------------------------------------------------------------------


def tensor_layout(c: int, h: int, w: int) -> dict:
    cp = (c + 1) // 2
    w_blocks = math.ceil(w / 32)
    row_pad = 1 if (w % 32 in (0, 31)) else 0
    row_vecs = w_blocks + row_pad
    plane_vecs = (h + 4) * row_vecs + 1
    total_vecs = cp * plane_vecs
    return {
        "c": c,
        "c_even": cp * 2,
        "cp": cp,
        "h": h,
        "w": w,
        "w_blocks": w_blocks,
        "row_pad": row_pad,
        "row_vecs": row_vecs,
        "plane_vecs": plane_vecs,
        "vecs": total_vecs,
        "bytes": total_vecs * 128,
    }


def pack_tensor_row_aligned(arr: np.ndarray) -> bytes:
    """[C, H, W] float32 -> row-aligned FP16 pair-plane bytes."""
    c, h, w = arr.shape
    lay = tensor_layout(c, h, w)
    cp = lay["cp"]
    if c % 2:
        arr = np.concatenate([arr, np.zeros((1, h, w), arr.dtype)], axis=0)
    f16 = np.asarray(arr, dtype="<f2").reshape(cp, 2, h, w).transpose(0, 2, 3, 1).copy()
    words = f16.view("<u4")[..., 0]  # [cp, h, w]
    out = np.zeros((cp, lay["plane_vecs"] * 32), dtype="<u4")
    stride = lay["row_vecs"] * 32
    for y in range(h):
        base = (y + 2) * stride + 32
        out[:, base : base + w] = words[:, y, :]
    return out.tobytes()


def unpack_tensor_row_aligned(raw: bytes, c: int, h: int, w: int) -> np.ndarray:
    """Row-aligned FP16 pair-plane bytes -> [C, H, W] float32."""
    lay = tensor_layout(c, h, w)
    cp = lay["cp"]
    out = np.frombuffer(raw, dtype="<u4", count=cp * lay["plane_vecs"] * 32).reshape(cp, lay["plane_vecs"] * 32)
    stride = lay["row_vecs"] * 32
    words = np.empty((cp, h, w), dtype="<u4")
    for y in range(h):
        base = (y + 2) * stride + 32
        words[:, y, :] = out[:, base : base + w]
    f16 = words.view("<f2").reshape(cp, h, w, 2).transpose(0, 3, 1, 2).reshape(cp * 2, h, w)
    return f16[:c].astype(np.float32)


def pack_scale_bias(scale_fp16: np.ndarray, bias_fp16: np.ndarray) -> bytes:
    """Pack [no*32] fp16 scale_adj and bias into [no, 16] pairs:
    first no*16 u32 words = (scale[2p], scale[2p+1]),
    next  no*16 u32 words = (bias[2p],  bias[2p+1]),
    padded to 128-byte boundary."""
    n = len(scale_fp16)
    assert n == len(bias_fp16) and n % 32 == 0
    s = np.asarray(scale_fp16, dtype="<f2").tobytes()
    b = np.asarray(bias_fp16, dtype="<f2").tobytes()
    raw = s + b
    pad = align_up(len(raw), 128) - len(raw)
    return raw + bytes(pad)


def pack_dw3_d12(w_d1: np.ndarray, w_d2: np.ndarray, bias: np.ndarray) -> bytes:
    """Pack stage2.2 DW3x3 d=1 + d=2 + bias for [96] channels (48 pairs).
    Layout: 9 taps of d1 (each 48 u32 pair words), 9 taps of d2 (each 48 u32 pair words),
    then 48 u32 pair words of bias. Each tap has 48 u32 = 192 bytes, total 19*192 = 3648 bytes."""
    c = w_d1.shape[0]
    assert c % 2 == 0
    cp = c // 2
    buf = bytearray()
    for w in (w_d1, w_d2):
        # [C, 1, 3, 3] -> [9, cp, 2] fp16
        arr = np.asarray(w, dtype="<f2").reshape(cp, 2, 9).transpose(2, 0, 1).copy()
        buf.extend(arr.tobytes())
    b = np.asarray(bias, dtype="<f2").reshape(cp, 2).copy()
    buf.extend(b.tobytes())
    pad = align_up(len(buf), 128) - len(buf)
    return bytes(buf) + bytes(pad)


def pack_dw5(w: np.ndarray, b: np.ndarray) -> bytes:
    """Pack 5x5 DW conv [16, 5, 5] + bias [16] (8 pairs):
    25 taps of 8 u32 pair words, then 8 u32 pair words of bias."""
    c = w.shape[0]
    assert c % 2 == 0
    cp = c // 2
    arr = np.asarray(w, dtype="<f2").reshape(cp, 2, 25).transpose(2, 0, 1).copy()
    buf = bytearray(arr.tobytes())
    buf.extend(np.asarray(b, dtype="<f2").reshape(cp, 2).copy().tobytes())
    pad = align_up(len(buf), 128) - len(buf)
    return bytes(buf) + bytes(pad)


def pack_coord_attn(w: np.ndarray, b: np.ndarray) -> bytes:
    """Pack stage2.3 CoordAttn [96] w, b as [48] pair words of w, [48] pair words of b."""
    raw = np.asarray(w, dtype="<f2").tobytes() + np.asarray(b, dtype="<f2").tobytes()
    pad = align_up(len(raw), 128) - len(raw)
    return raw + bytes(pad)


def pack_se_ctx(z) -> bytes:
    """Pack stage3.6 SE + stage3.7 Context FP32 matrices contiguously."""
    parts = [
        np.asarray(z["stage3_se_ctx.se_w0"], dtype="<f4").tobytes(),  # 24x192
        np.asarray(z["stage3_se_ctx.se_b0"], dtype="<f4").tobytes(),  # 24
        np.asarray(z["stage3_se_ctx.se_w2"], dtype="<f4").tobytes(),  # 192x24
        np.asarray(z["stage3_se_ctx.se_b2"], dtype="<f4").tobytes(),  # 192
        np.asarray(z["stage3_se_ctx.ct_w0"], dtype="<f4").tobytes(),  # 48x192
        np.asarray(z["stage3_se_ctx.ct_b0"], dtype="<f4").tobytes(),  # 48
        np.asarray(z["stage3_se_ctx.ct_w3"], dtype="<f4").tobytes(),  # 192x48
        np.asarray(z["stage3_se_ctx.ct_b3"], dtype="<f4").tobytes(),  # 192
    ]
    raw = b"".join(parts)
    pad = align_up(len(raw), 128) - len(raw)
    return raw + bytes(pad)


# ---------------------------------------------------------------------------
# Simple lifetime-aware interval allocator (128-byte aligned)
# ---------------------------------------------------------------------------


class PoolAllocator:
    def __init__(self, base: int, limit: int, align: int = 128):
        self.base = base
        self.limit = limit
        self.align = align
        self.live: dict[str, tuple[int, int]] = {}  # name -> (start, end)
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
        """Return (addr, size) of the largest free contiguous region."""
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


# ---------------------------------------------------------------------------
# Full ZipDepth Execution Plan Builder
# ---------------------------------------------------------------------------


def build_plan(zdnpu_path: str | Path) -> dict:
    z = np.load(str(zdnpu_path))
    W = int(z["meta.width"])
    H = int(z["meta.height"])

    # 1. Partition INT8 weights between VTCM Resident Blob (5.05 MiB) and DDR window
    # Put all heavy 3x3 layers (including stage3.5!) into the 5.30 MB VTCM resident blob!
    vtcm_weight_order = [
        "stage4.0",
        "stage4.1",
        "down4",
        "stage3.0",
        "stage3.1",
        "stage3.2",
        "stage3.3",
        "stage3.4",
        "stage3.5",
    ]
    all_conv_names = sorted({k.rsplit(".", 1)[0] for k in z.files if k.endswith(".tiles_i8")})

    blob_buf = bytearray()
    weight_addr: dict[str, int] = {}
    weight_in_blob: set[str] = set()

    for name in vtcm_weight_order:
        if name not in all_conv_names:
            continue
        raw = z[f"{name}.tiles_i8"].tobytes()
        raw_aligned = raw + bytes(align_up(len(raw), 128) - len(raw))
        if len(blob_buf) + len(raw_aligned) <= BLOB_SIZE:
            weight_addr[name] = BLOB_LO + len(blob_buf)
            blob_buf.extend(raw_aligned)
            weight_in_blob.add(name)

    # Also pack as many remaining convs as fit in VTCM blob
    for name in all_conv_names:
        if name in weight_in_blob:
            continue
        raw = z[f"{name}.tiles_i8"].tobytes()
        raw_aligned = raw + bytes(align_up(len(raw), 128) - len(raw))
        if len(blob_buf) + len(raw_aligned) <= BLOB_SIZE:
            weight_addr[name] = BLOB_LO + len(blob_buf)
            blob_buf.extend(raw_aligned)
            weight_in_blob.add(name)

    # 2. Pack DDR-resident static data: descriptor table placeholder + remaining weights + scales/biases + aux params
    DESC_MAX = 96
    DESC_BYTES = DESC_MAX * 64  # 6 KiB at WIN_LO
    ddr_static = bytearray(DESC_BYTES)  # descriptors filled at end

    def add_ddr_static(data: bytes) -> int:
        pos = align_up(len(ddr_static), 128)
        if pos > len(ddr_static):
            ddr_static.extend(bytes(pos - len(ddr_static)))
        addr = DSP_BASE + WIN_LO + pos
        ddr_static.extend(data)
        return addr

    for name in all_conv_names:
        if name not in weight_in_blob:
            raw = z[f"{name}.tiles_i8"].tobytes()
            raw_aligned = raw + bytes(align_up(len(raw), 128) - len(raw))
            weight_addr[name] = add_ddr_static(raw_aligned)

    sb_addr: dict[str, int] = {}
    for name in all_conv_names:
        sb_addr[name] = add_ddr_static(pack_scale_bias(z[f"{name}.scale_fp16"], z[f"{name}.bias_fp16"]))

    aux_addr = {
        "stage2.2_dw": add_ddr_static(
            pack_dw3_d12(z["stage2.2_dw.w_d1"], z["stage2.2_dw.w_d2"], z["stage2.2_dw.bias"])
        ),
        "stage2.3_ca": add_ddr_static(pack_coord_attn(z["stage2.3_ca.w"], z["stage2.3_ca.b"])),
        "stage3_se_ctx": add_ddr_static(pack_se_ctx(z)),
        "convex.wc3_dw5": add_ddr_static(pack_dw5(z["convex.wc3_dw5.w"], z["convex.wc3_dw5.b"])),
    }

    ddr_static_end = align_up(WIN_LO + len(ddr_static), 128)

    # 3. Dynamic tensor pools:
    #    - DDR dynamic pool: [ddr_static_end .. WIN_HI]
    #    - VTCM scratch pool: [VTCM_LO .. VTCM_HI]
    ddr_pool = PoolAllocator(DSP_BASE + ddr_static_end, DSP_BASE + WIN_HI, align=128)
    vtcm_pool = PoolAllocator(VTCM_LO, VTCM_HI, align=128)

    tensors: dict[str, dict] = {}
    descs: list[tuple] = []

    def alloc_tensor(name: str, c: int, h: int, w: int, in_ddr: bool = False, from_top: bool = False) -> dict:
        lay = tensor_layout(c, h, w)
        pool = ddr_pool if in_ddr else vtcm_pool
        addr = pool.alloc(name, lay["bytes"], align=128, from_top=from_top)
        info = {"name": name, "addr": addr, "in_ddr": in_ddr, **lay}
        tensors[name] = info
        return info

    def free_tensor(name: str):
        info = tensors.pop(name)
        (ddr_pool if info["in_ddr"] else vtcm_pool).free(name)

    def choose_hmx_chunks(no: int, nk: int, h_out: int, w_out: int, extra_bytes: int = 0) -> tuple[int, int, int, bool]:
        """Pick (scr_addr, o_chunk, j_chunk, fits_extra) inside largest free VTCM block (2 KiB aligned).
        Scratch needed = (o_chunk * nk + j_chunk * nk + j_chunk * o_chunk) * 2048 + extra_bytes."""
        scr_addr, free_bytes = vtcm_pool.max_free_contiguous(align=2048)
        w_blocks = math.ceil(w_out / 32)
        nj = h_out * w_blocks
        # Try with extra_bytes (3-row DDR cache) first if requested, then without
        for use_extra in ([True, False] if extra_bytes > 0 else [False]):
            avail_b = free_bytes - (extra_bytes if use_extra else 0)
            if avail_b < 2048:
                continue
            tiles_avail = avail_b // 2048
            for jc in (min(16, nj), min(8, nj), min(4, nj), min(2, nj), 1):
                if jc < 1:
                    continue
                need = no * nk + jc * nk + jc * no
                if need <= tiles_avail:
                    return scr_addr, no, jc, use_extra
            for jc in (min(nj, 12), min(nj, 8), min(nj, 4), min(nj, 2), 1):
                if jc < 1:
                    continue
                for oc in range(no, 0, -1):
                    need = oc * nk + jc * nk + jc * oc
                    if need <= tiles_avail:
                        return scr_addr, oc, jc, use_extra
        raise MemoryError(
            f"Not enough VTCM scratch for HMX conv (no={no}, nk={nk}, avail={free_bytes/1024:.1f} KiB)"
        )

    def emit_conv(
        kind: int,
        layer_name: str,
        in_name: str,
        out_name: str,
        out_c: int,
        out_h: int,
        out_w: int,
        *,
        relu: bool = True,
        res_name: str | None = None,
        out_ddr: bool = False,
        from_top: bool = False,
    ):
        tin = tensors[in_name]
        tout = alloc_tensor(out_name, out_c, out_h, out_w, in_ddr=out_ddr, from_top=from_top)
        dims = z[f"{layer_name}.dims"]
        cout, cin, cin_even, no, nk, K = [int(x) for x in dims]
        rc_bytes = 3 * tin["cp"] * (tin["row_vecs"] + 2) * 128 if (kind in (ZD_OP_CONV3X3_S1, ZD_OP_CONV3X3_S2) and tin["in_ddr"]) else 0
        scr_addr, oc, jc, use_rc = choose_hmx_chunks(no, nk, out_h, out_w, extra_bytes=rc_bytes)
        flags = (FLAG_RELU if relu else 0) | (FLAG_HAS_RES if res_name else 0) | (FLAG_ROW_CACHE if use_rc else 0)
        res_addr = tensors[res_name]["addr"] if res_name else 0
        descs.append(
            (
                kind,
                flags,
                tin["addr"],
                tout["addr"],
                res_addr,
                weight_addr[layer_name],
                sb_addr[layer_name],
                scr_addr,
                cin_even,
                tout["c_even"],
                tin["h"],
                tin["w"],
                out_h,
                out_w,
                oc,
                jc,
            )
        )

    def emit_conv_inplace(
        kind: int,
        layer_name: str,
        in_name: str,
        res_out_name: str,
        new_name: str,
        *,
        relu: bool = True,
    ):
        """1x1 conv with residual add overwriting res_out_name in-place (zero extra tensor memory!)."""
        tin = tensors[in_name]
        tres = tensors[res_out_name]
        dims = [int(x) for x in z[f"{layer_name}.dims"]]
        cout, cin, cin_even, no, nk, K = dims
        scr_addr, oc, jc, _ = choose_hmx_chunks(no, nk, tres["h"], tres["w"])
        flags = (FLAG_RELU if relu else 0) | FLAG_HAS_RES
        descs.append(
            (
                kind,
                flags,
                tin["addr"],
                tres["addr"],
                tres["addr"],
                weight_addr[layer_name],
                sb_addr[layer_name],
                scr_addr,
                cin_even,
                tres["c_even"],
                tin["h"],
                tin["w"],
                tres["h"],
                tres["w"],
                oc,
                jc,
            )
        )
        tensors[new_name] = tensors.pop(res_out_name)
        pool = ddr_pool if tensors[new_name]["in_ddr"] else vtcm_pool
        pool.live[new_name] = pool.live.pop(res_out_name)

    def emit_up2x_lin(in_name: str, out_name: str, c: int, hi: int, wi: int, ho: int, wo: int, out_ddr: bool = False):
        tin = tensors[in_name]
        tout = alloc_tensor(out_name, c, ho, wo, in_ddr=out_ddr)
        scr_u, scr_u_sz = vtcm_pool.max_free_contiguous(align=128)
        need = 3 * 2 * (tin["row_vecs"] + 2) * 128
        if tin["in_ddr"] and scr_u_sz < need:
            raise MemoryError(f"Need {need} B VTCM scratch for 3-worker UP2X_LIN, got {scr_u_sz}")
        descs.append(
            (ZD_OP_UP2X_LIN, 0, tin["addr"], tout["addr"], 0, 0, 0, scr_u if tin["in_ddr"] else 0, c, c, hi, wi, ho, wo, 0, 0)
        )
        return tout
    H2, W2 = H // 2, W // 2
    H4, W4 = H // 4, W // 4
    H8, W8 = H // 8, W // 8
    H16, W16 = H // 16, W // 16
    H32, W32 = H // 32, W // 32

    # Decide which large-spatial tensors live in DDR (always safe for both 384x224 & 512x288)
    # Input RGB lives at the TOP of DDR (freed right after stem_half so skip_half sits at bottom!)
    t_rgb = alloc_tensor("rgb", 4, H, W, in_ddr=True, from_top=True)
    input_ddr_offset = t_rgb["addr"] - DSP_BASE
    input_bytes = t_rgb["bytes"]

    # stem_half -> stem_quarter -> stage1 -> down2
    if W <= 320:
        # 320x192 (and smaller): EVERYTHING stays 100% in VTCM (skip_half 900 KiB + x1a 468 KiB = 1368 KiB)!
        emit_conv(ZD_OP_CONV3X3_S2, "stem_half", "rgb", "skip_half_v", 24, H2, W2, relu=True, out_ddr=False)
        free_tensor("rgb")
        t_sh_v = tensors["skip_half_v"]
        t_sh_d = alloc_tensor("skip_half", 24, H2, W2, in_ddr=True)
        descs.append((ZD_OP_COPY, 0, t_sh_v["addr"], t_sh_d["addr"], 0, 0, 0, 0, 0, 0, t_sh_v["vecs"], 0, 0, 0, 0, 0))
        emit_conv(ZD_OP_CONV3X3_S2, "stem_quarter", "skip_half_v", "x1a", 48, H4, W4, relu=True, out_ddr=False)
        free_tensor("skip_half_v")
        emit_conv(ZD_OP_CONV3X3_S1, "stage1.0", "x1a", "x1b", 48, H4, W4, relu=True, out_ddr=False)
        free_tensor("x1a")
        emit_conv(ZD_OP_CONV3X3_S1, "stage1.1", "x1b", "skip1_v", 48, H4, W4, relu=True, out_ddr=False)
        free_tensor("x1b")
        t_sk1_v = tensors["skip1_v"]
        t_sk1_d = alloc_tensor("skip1", 48, H4, W4, in_ddr=True)
        descs.append((ZD_OP_COPY, 0, t_sk1_v["addr"], t_sk1_d["addr"], 0, 0, 0, 0, 0, 0, t_sk1_v["vecs"], 0, 0, 0, 0, 0))
        emit_conv(ZD_OP_CONV3X3_S2, "down2", "skip1_v", "x2a", 96, H8, W8, relu=True, out_ddr=False)
        free_tensor("skip1_v")
    elif W < 512:
        # 384x224: keep stem_half (1220 KiB) in VTCM, save skip_half copy to DDR, then stem_quarter VTCM->DDR!
        emit_conv(ZD_OP_CONV3X3_S2, "stem_half", "rgb", "skip_half_v", 24, H2, W2, relu=True, out_ddr=False)
        free_tensor("rgb")
        t_sh_v = tensors["skip_half_v"]
        t_sh_d = alloc_tensor("skip_half", 24, H2, W2, in_ddr=True)
        descs.append((ZD_OP_COPY, 0, t_sh_v["addr"], t_sh_d["addr"], 0, 0, 0, 0, 0, 0, t_sh_v["vecs"], 0, 0, 0, 0, 0))
        # stem_quarter: skip_half_v (1220 KiB VTCM) -> x1a (723 KiB DDR, then moved or kept) -> wait: 1220+723=1943>1912
        # Write x1a to DDR (723 KiB), free skip_half_v, copy x1a -> VTCM (0.4ms), run stage1.0->stage1.1->down2 in VTCM!
        emit_conv(ZD_OP_CONV3X3_S2, "stem_quarter", "skip_half_v", "x1a_d", 48, H4, W4, relu=True, out_ddr=True)
        free_tensor("skip_half_v")
        t_x1a_d = tensors["x1a_d"]
        t_x1a = alloc_tensor("x1a", 48, H4, W4, in_ddr=False)
        descs.append((ZD_OP_COPY, 0, t_x1a_d["addr"], t_x1a["addr"], 0, 0, 0, 0, 0, 0, t_x1a_d["vecs"], 0, 0, 0, 0, 0))
        free_tensor("x1a_d")
        emit_conv(ZD_OP_CONV3X3_S1, "stage1.0", "x1a", "x1b", 48, H4, W4, relu=True, out_ddr=False)
        free_tensor("x1a")
        emit_conv(ZD_OP_CONV3X3_S1, "stage1.1", "x1b", "skip1_v", 48, H4, W4, relu=True, out_ddr=False)
        free_tensor("x1b")
        t_sk1_v = tensors["skip1_v"]
        t_sk1_d = alloc_tensor("skip1", 48, H4, W4, in_ddr=True)
        descs.append((ZD_OP_COPY, 0, t_sk1_v["addr"], t_sk1_d["addr"], 0, 0, 0, 0, 0, 0, t_sk1_v["vecs"], 0, 0, 0, 0, 0))
        emit_conv(ZD_OP_CONV3X3_S2, "down2", "skip1_v", "x2a", 96, H8, W8, relu=True, out_ddr=False)
        free_tensor("skip1_v")
    else:
        # 512x288: stem_half/stage1 in DDR (with 3-row VTCM input caching on CONV3X3_S1!)
        emit_conv(ZD_OP_CONV3X3_S2, "stem_half", "rgb", "skip_half", 24, H2, W2, relu=True, out_ddr=True)
        free_tensor("rgb")
        emit_conv(ZD_OP_CONV3X3_S2, "stem_quarter", "skip_half", "x1a", 48, H4, W4, relu=True, out_ddr=True)
        emit_conv(ZD_OP_CONV3X3_S1, "stage1.0", "x1a", "x1b", 48, H4, W4, relu=True, out_ddr=True)
        free_tensor("x1a")
        emit_conv(ZD_OP_CONV3X3_S1, "stage1.1", "x1b", "skip1", 48, H4, W4, relu=True, out_ddr=True)
        free_tensor("x1b")
        emit_conv(ZD_OP_CONV3X3_S2, "down2", "skip1", "x2a", 96, H8, W8, relu=True, out_ddr=False)
    emit_conv(ZD_OP_CONV3X3_S1, "stage2.0", "x2a", "x2b", 96, H8, W8, relu=True, out_ddr=False)
    free_tensor("x2a")
    emit_conv(ZD_OP_CONV3X3_S1, "stage2.1", "x2b", "s2_base", 96, H8, W8, relu=True, out_ddr=False)
    free_tensor("x2b")

    # stage2.2 DW3x3 d=1 + d=2 + res (VTCM -> VTCM; 3-worker scratch for pre-splatted 18 weights)
    t_s2_base = tensors["s2_base"]
    t_s2_dw = alloc_tensor("s2_dw", 96, H8, W8, in_ddr=False)
    scr_dw3, scr_dw3_sz = vtcm_pool.max_free_contiguous(align=128)
    assert scr_dw3_sz >= 8192, f"Need 8 KiB VTCM scratch for 3-worker DW3, got {scr_dw3_sz}"
    descs.append(
        (
            ZD_OP_DW3X3_D12,
            0,
            t_s2_base["addr"],
            t_s2_dw["addr"],
            0,
            aux_addr["stage2.2_dw"],
            0,
            scr_dw3,
            96,
            96,
            H8,
            W8,
            H8,
            W8,
            0,
            0,
        )
    )
    free_tensor("s2_base")

    # stage2.3 CoordAttn -> skip2 (VTCM, also copied to DDR for fuse2)
    t_skip2_v = alloc_tensor("skip2_v", 96, H8, W8, in_ddr=False)
    scr_ca, _ = vtcm_pool.max_free_contiguous(align=128)
    descs.append(
        (
            ZD_OP_COORD_ATTN,
            0,
            t_s2_dw["addr"],
            t_skip2_v["addr"],
            0,
            aux_addr["stage2.3_ca"],
            0,
            scr_ca,
            96,
            96,
            H8,
            W8,
            H8,
            W8,
            0,
            0,
        )
    )
    free_tensor("s2_dw")

    # Save skip2 to DDR
    t_skip2_d = alloc_tensor("skip2", 96, H8, W8, in_ddr=True)
    descs.append(
        (ZD_OP_COPY, 0, t_skip2_v["addr"], t_skip2_d["addr"], 0, 0, 0, 0, 0, 0, t_skip2_v["vecs"], 0, 0, 0, 0, 0)
    )

    # down3: skip2_v (VTCM) -> x3_0 (VTCM)
    emit_conv(ZD_OP_CONV3X3_S2, "down3", "skip2_v", "x3_0", 192, H16, W16, relu=True, out_ddr=False)
    free_tensor("skip2_v")

    # stage3.0..5 (ping-pong in VTCM!)
    cur = "x3_0"
    for i in range(6):
        nxt = f"x3_{i+1}"
        emit_conv(ZD_OP_CONV3X3_S1, f"stage3.{i}", cur, nxt, 192, H16, W16, relu=True, out_ddr=False)
        free_tensor(cur)
        cur = nxt

    # stage3.6 SE + stage3.7 Context (VTCM -> VTCM; pass VTCM scratch for 112 KiB MLP weights)
    t_x3 = tensors[cur]
    t_s3_out = alloc_tensor("s3_out", 192, H16, W16, in_ddr=False)
    scr_se, scr_se_sz = vtcm_pool.max_free_contiguous(align=128)
    assert scr_se_sz >= 128 * 1024, f"Need 128 KiB VTCM scratch for SE_CTX, got {scr_se_sz}"
    descs.append(
        (
            ZD_OP_SE_CTX,
            0,
            t_x3["addr"],
            t_s3_out["addr"],
            0,
            aux_addr["stage3_se_ctx"],
            0,
            scr_se,
            192,
            192,
            H16,
            W16,
            H16,
            W16,
            0,
            0,
        )
    )
    free_tensor(cur)

    # Save s3_out to DDR (needed by cross_scale!)
    t_s3_d = alloc_tensor("s3_d", 192, H16, W16, in_ddr=True)
    descs.append((ZD_OP_COPY, 0, t_s3_out["addr"], t_s3_d["addr"], 0, 0, 0, 0, 0, 0, t_s3_out["vecs"], 0, 0, 0, 0, 0))

    # down4: s3_out (VTCM) -> x4_0 (VTCM)
    emit_conv(ZD_OP_CONV3X3_S2, "down4", "s3_out", "x4_0", 384, H32, W32, relu=True, out_ddr=False)
    free_tensor("s3_out")

    # stage4.0 -> stage4.1 (VTCM)
    emit_conv(ZD_OP_CONV3X3_S1, "stage4.0", "x4_0", "x4_1", 384, H32, W32, relu=True, out_ddr=False)
    free_tensor("x4_0")
    emit_conv(ZD_OP_CONV3X3_S1, "stage4.1", "x4_1", "x4_2", 384, H32, W32, relu=True, out_ddr=False)
    free_tensor("x4_1")

    # SPP: cv1 -> 3x 5x5 maxpool + concat -> cv2
    emit_conv(ZD_OP_CONV1X1, "spp.cv1", "x4_2", "spp_p0", 96, H32, W32, relu=True, out_ddr=False)
    free_tensor("x4_2")
    t_p0 = tensors["spp_p0"]
    t_spp_cat = alloc_tensor("spp_cat", 384, H32, W32, in_ddr=False)
    descs.append(
        (ZD_OP_SPP_POOL, 0, t_p0["addr"], t_spp_cat["addr"], 0, 0, 0, 0, 96, 384, H32, W32, H32, W32, 0, 0)
    )
    free_tensor("spp_p0")
    emit_conv(ZD_OP_CONV1X1, "spp.cv2", "spp_cat", "s4_spp", 384, H32, W32, relu=True, out_ddr=False)
    free_tensor("spp_cat")

    # Cross-scale:
    # 1) low_to_high: s4_spp [384, H32, W32] -> l2h [192, H32, W32]
    emit_conv(ZD_OP_CONV1X1, "cs.low_to_high", "s4_spp", "l2h", 192, H32, W32, relu=False, out_ddr=False)
    # Load s3_d -> s3_v in VTCM
    t_s3_v = alloc_tensor("s3_v", 192, H16, W16, in_ddr=False)
    descs.append((ZD_OP_COPY, 0, t_s3_d["addr"], t_s3_v["addr"], 0, 0, 0, 0, 0, 0, t_s3_d["vecs"], 0, 0, 0, 0, 0))
    free_tensor("s3_d")

    # 2) skip3 = s3_v + nearest2x(l2h) -> store to DDR as skip3
    t_l2h = tensors["l2h"]
    t_skip3_d = alloc_tensor("skip3", 192, H16, W16, in_ddr=True)
    descs.append(
        (
            ZD_OP_UP2X_NEAR,
            FLAG_HAS_RES,
            t_l2h["addr"],
            t_skip3_d["addr"],
            t_s3_v["addr"],
            0,
            0,
            0,
            192,
            192,
            H32,
            W32,
            H16,
            W16,
            0,
            0,
        )
    )
    free_tensor("l2h")

    # 3) s3_avg = avgpool2x2(s3_v) [192, H32, W32], then s4_cs = high_to_low(s3_avg) + s4_spp
    t_s3_avg = alloc_tensor("s3_avg", 192, H32, W32, in_ddr=False)
    descs.append(
        (ZD_OP_AVGPOOL2X2, 0, t_s3_v["addr"], t_s3_avg["addr"], 0, 0, 0, 0, 192, 192, H16, W16, H32, W32, 0, 0)
    )
    free_tensor("s3_v")
    emit_conv_inplace(ZD_OP_CONV1X1, "cs.high_to_low", "s3_avg", "s4_spp", "s4_cs", relu=False)
    free_tensor("s3_avg")

    # Decoder proj4: s4_cs [384, H32, W32] -> d4 [288, H32, W32]
    emit_conv(ZD_OP_CONV1X1, "decoder.proj4", "s4_cs", "d4", 288, H32, W32, relu=True, out_ddr=False)
    free_tensor("s4_cs")

    # Decoder fuse3 (commuted): proj_low at [H32, W32] -> up2x_lin [H16, W16] + proj_high(skip3) IN-PLACE
    emit_conv(ZD_OP_CONV1X1, "decoder.fuse3.low", "d4", "f3_lo", 192, H32, W32, relu=False, out_ddr=False)
    free_tensor("d4")
    emit_up2x_lin("f3_lo", "f3_up", 192, H32, W32, H16, W16, out_ddr=False)
    free_tensor("f3_lo")
    emit_conv_inplace(ZD_OP_CONV1X1, "decoder.fuse3.high", "skip3", "f3_up", "d3", relu=True)
    free_tensor("skip3")

    # Decoder fuse2 (commuted): proj_low at [H16, W16] -> up2x_lin [H8, W8] + proj_high(skip2) IN-PLACE
    emit_conv(ZD_OP_CONV1X1, "decoder.fuse2.low", "d3", "f2_lo", 144, H16, W16, relu=False, out_ddr=False)
    free_tensor("d3")
    emit_up2x_lin("f2_lo", "f2_up", 144, H16, W16, H8, W8, out_ddr=False)
    free_tensor("f2_lo")
    emit_conv_inplace(ZD_OP_CONV1X1, "decoder.fuse2.high", "skip2", "f2_up", "d2", relu=True)
    free_tensor("skip2")

    # Decoder fuse1 (commuted): proj_low at [H8, W8] -> up2x_lin [H4, W4] + proj_high(skip1) IN-PLACE
    # At 384x224: f1_lo is ONLY 388 KiB (compact row_pad=0!), fits right in VTCM alongside d2 AND f1_up (1446 KiB)!
    emit_conv(ZD_OP_CONV1X1, "decoder.fuse1.low", "d2", "f1_lo", 96, H8, W8, relu=False, out_ddr=(W >= 512), from_top=(W < 512))
    free_tensor("d2")
    if W >= 512:
        t_f1_lo_d = tensors["f1_lo"]
        t_f1_lo_v = alloc_tensor("f1_lo_v", 96, H8, W8, in_ddr=False)
        descs.append(
            (ZD_OP_COPY, 0, t_f1_lo_d["addr"], t_f1_lo_v["addr"], 0, 0, 0, 0, 0, 0, t_f1_lo_d["vecs"], 0, 0, 0, 0, 0)
        )
        free_tensor("f1_lo")
        t_sk1_d = tensors["skip1"]
        t_sk1_v = alloc_tensor("skip1_v", 48, H4, W4, in_ddr=False)
        descs.append(
            (ZD_OP_COPY, 0, t_sk1_d["addr"], t_sk1_v["addr"], 0, 0, 0, 0, 0, 0, t_sk1_d["vecs"], 0, 0, 0, 0, 0)
        )
        free_tensor("skip1")
        f1_lo_name, skip1_name = "f1_lo_v", "skip1_v"
    else:
        f1_lo_name, skip1_name = "f1_lo", "skip1"
    emit_up2x_lin(f1_lo_name, "f1_up", 96, H8, W8, H4, W4, out_ddr=(W >= 512))
    free_tensor(f1_lo_name)
    emit_conv_inplace(ZD_OP_CONV1X1, "decoder.fuse1.high", skip1_name, "f1_up", "d1", relu=True)
    free_tensor(skip1_name)

    # Decoder fuse_half (commuted): proj_low at [H4, W4] -> [32, H4, W4] -> up2x_lin [32, H2, W2]
    # At 320x192: d1 (936 KiB) + fh_lo (312 KiB) + fh_up (1200 KiB) ALL fit in VTCM (from_top avoids fragmentation)!
    emit_conv(
        ZD_OP_CONV1X1,
        "decoder.fuse_half.low",
        "d1",
        "fh_lo",
        32,
        H4,
        W4,
        relu=False,
        out_ddr=(320 < W < 512),
        from_top=(W <= 320),
    )
    free_tensor("d1")
    emit_up2x_lin("fh_lo", "fh_up", 32, H4, W4, H2, W2, out_ddr=(W >= 512))
    free_tensor("fh_lo")
    emit_conv_inplace(ZD_OP_CONV1X1, "decoder.fuse_half.high", "skip_half", "fh_up", "dh", relu=True)
    free_tensor("skip_half")

    # head_half: dh [32, H2, W2] -> d_half [2, H2, W2] (VTCM!)
    emit_conv(ZD_OP_CONV3X3_S1, "head_half", "dh", "d_half", 2, H2, W2, relu=False, out_ddr=False)

    # convex_up: where_conv.0 (32->16) -> where_conv.3 DW5x5 (16->16, VTCM!) -> where_conv.6 (16->2, VTCM!)
    if W < 512:
        # At 384x224: overwrite the first 8 pairs of dh IN-PLACE in VTCM (dh is 16 pairs, 1x1 conv reads
        # block j only for block j!) -> ZERO DDR writes, ZERO copy op 48!
        t_dh = tensors["dh"]
        dims_wc0 = [int(x) for x in z["convex.wc0.dims"]]
        scr_wc0, oc_wc0, jc_wc0, _ = choose_hmx_chunks(dims_wc0[3], dims_wc0[4], H2, W2)
        descs.append(
            (
                ZD_OP_CONV1X1,
                FLAG_RELU,
                t_dh["addr"],
                t_dh["addr"],  # IN-PLACE overwrite first 8 pairs of dh!
                0,
                weight_addr["convex.wc0"],
                sb_addr["convex.wc0"],
                scr_wc0,
                dims_wc0[2],
                16,
                H2,
                W2,
                H2,
                W2,
                oc_wc0,
                jc_wc0,
            )
        )
        # Shrink dh's VTCM allocation in-place to 16ch (813 KiB), freeing the upper 813 KiB for wc3!
        lay_wc0 = tensor_layout(16, H2, W2)
        dh_start = t_dh["addr"]
        free_tensor("dh")
        vtcm_pool.live["wc0_v"] = (dh_start, dh_start + align_up(lay_wc0["bytes"], 128))
        tensors["wc0_v"] = {"name": "wc0_v", "addr": dh_start, "in_ddr": False, **lay_wc0}
        wc0_name = "wc0_v"
    else:
        emit_conv(ZD_OP_CONV1X1, "convex.wc0", "dh", "wc0", 16, H2, W2, relu=True, out_ddr=True)
        free_tensor("dh")
        wc0_name = "wc0"
    t_wc0 = tensors[wc0_name]
    t_wc3 = alloc_tensor("wc3", 16, H2, W2, in_ddr=False)
    scr_dw5, scr_dw5_sz = vtcm_pool.max_free_contiguous(align=128)
    # 3 workers x (25 wvec + 5*(rv+1) rcache) <= 3 * (25 + 50) * 128 = 28800 B
    assert scr_dw5_sz >= 32768, f"Need 32 KiB VTCM scratch for 3-worker DW5X5, got {scr_dw5_sz}"
    descs.append(
        (
            ZD_OP_DW5X5,
            FLAG_RELU,
            t_wc0["addr"],
            t_wc3["addr"],
            0,
            aux_addr["convex.wc3_dw5"],
            0,
            scr_dw5,
            16,
            16,
            H2,
            W2,
            H2,
            W2,
            0,
            0,
        )
    )
    free_tensor(wc0_name)

    emit_conv(ZD_OP_CONV1X1, "convex.wc6", "wc3", "w_logit", 2, H2, W2, relu=False, out_ddr=False)
    free_tensor("wc3")

    # Final convex upsample blend: d_half [2, H2, W2] + w_logit [2, H2, W2] -> depth_out [H, W] FP16 flat in DDR!
    t_dhalf = tensors["d_half"]
    t_wlog = tensors["w_logit"]
    out_bytes = align_up(H * W * 2, 128)
    out_addr = ddr_pool.alloc("depth_out", out_bytes, align=128)
    descs.append(
        (
            ZD_OP_CONVEX_UP,
            0,
            t_dhalf["addr"],
            out_addr,
            t_wlog["addr"],
            0,
            0,
            0,
            2,
            1,
            H2,
            W2,
            H,
            W,
            0,
            0,
        )
    )
    free_tensor("d_half")
    free_tensor("w_logit")

    # Write descriptors into start of ddr_static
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
        "ddr_static_offset": WIN_LO,
        "input_ddr_offset": input_ddr_offset,
        "input_bytes": input_bytes,
        "output_ddr_offset": out_addr - DSP_BASE,
        "output_bytes": H * W * 2,
        "ddr_peak_bytes": ddr_pool.peak - (DSP_BASE + WIN_LO),
        "vtcm_peak_bytes": vtcm_pool.peak - VTCM_LO,
        "blob_used_bytes": len(blob_buf),
        "input_norm_mean": z["input_norm.mean"].astype(np.float32),
        "input_norm_std": z["input_norm.std"].astype(np.float32),
    }


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        plan = build_plan(p)
        print(
            f"{p} ({plan['width']}x{plan['height']}): {plan['num_ops']} ops | "
            f"VTCM blob {plan['blob_used_bytes']/1e6:.3f}/{BLOB_SIZE/1e6:.3f} MB | "
            f"VTCM scratch peak {plan['vtcm_peak_bytes']/1024:.1f}/{VTCM_SIZE/1024:.1f} KiB | "
            f"DDR static {len(plan['ddr_static_bytes'])/1e6:.3f} MB | "
            f"DDR peak {plan['ddr_peak_bytes']/1e6:.3f}/{WIN_SIZE/1e6:.3f} MB"
        )
