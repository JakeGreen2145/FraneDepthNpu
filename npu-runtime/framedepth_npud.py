"""framedepth_npud.py — Hexagon v75 NPU ZipDepth runner and IPC daemon for Steam Frame.

Uses FrameNPU's CDSP ABI 9 direct-dispatch firmware bypass, HMX power hold,
cached 20 KiB linked code reservation (0x1ff0000..0x1ff4f80), and the 5.06 MiB
VTCM resident blob (0x311e0800..0x316eea80) cooperating with SteamVR's
dsp_service and FeatureNN flag (0xf0b12014).

Modes:
  --bench N        Run self-test + N timed frames on the live NPU and exit
                   (restoring the full DDR arena byte-for-byte).
  --serve          Serve depth inference over a Unix socket + memfd shm to
                   framedepth-companion until SIGTERM/SIGINT.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import mmap
import os
import secrets
import signal
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zipdepth_plan as ZP
import zipdepth_i8_plan as ZPI8

# IPC protocol constants (shared with framedepth/companion/npu_depth.cpp)
IPC_MAGIC = 0x5A444950  # 'ZDIP'
IPC_VERSION = 1
IPC_HDR = struct.Struct("<6I2fQ24x")  # 64 bytes

# FrameNPU linked loader constants (20 KiB reservation matching ft-npud's teacher_link_loader.fjob)
CODE = 0x1FF0000
CODE_BYTES = 0x5000
SEAL_AT = CODE + CODE_BYTES - 128
SEAL = 0x544C4E4B
ADMIN_OPCODE = 112
ADMIN_MAGIC = 0x544C4144
SLOT_UNCACHED = 0xF0A92000
IMAGE_CACHED = 0x87000000 + CODE

ZD_STATUS_OK = 0x5A444F4B      # 'ZDOK'
ZD_STATUS_RELOAD = 0x52454C44  # 'RELD'
ZD_STATUS_BAD = 0x42414421     # 'BAD!'
TICKS_PER_MS = 19200.0


def add_framenpu_paths(framenpu_root: Path):
    for sub in ("src", "tests", "tools"):
        p = str(framenpu_root / sub)
        if p not in sys.path:
            sys.path.insert(0, p)


def _load_stage_lib():
    so = HERE / "stage_host.so"
    if not so.is_file():
        return None
    lib = ctypes.CDLL(str(so))
    lib.zd_stage_rgb_fp16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.zd_stage_rgb_u8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.zd_fp16_to_fp32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.zd_memeq.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.zd_memeq.restype = ctypes.c_int
    return lib


_STAGE_LIB = _load_stage_lib()


def stage_rgb_nhwc_to_grid(
    rgb_nhwc: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    out_buf: np.ndarray,
    h: int,
    w: int,
    row_vecs: int,
    plane_vecs: int,
):
    """Normalize [H, W, 3] float32 RGB in [0, 1] and pack directly into
    row-aligned FP16 channel-pair Grid [2 pairs, plane_vecs * 32] uint32."""
    if _STAGE_LIB is not None:
        rgb_c = np.ascontiguousarray(rgb_nhwc, dtype=np.float32)
        mean_c = np.ascontiguousarray(mean, dtype=np.float32)
        inv_std_c = np.ascontiguousarray(1.0 / std, dtype=np.float32)
        _STAGE_LIB.zd_stage_rgb_fp16(
            rgb_c.ctypes.data,
            mean_c.ctypes.data,
            inv_std_c.ctypes.data,
            out_buf.ctypes.data,
            h,
            w,
            row_vecs,
            plane_vecs,
        )
        return
    # Pure-NumPy fallback
    norm = ((rgb_nhwc - mean[None, None, :]) / std[None, None, :]).astype("<f2")
    stride = row_vecs * 32
    rg = np.ascontiguousarray(norm[:, :, 0:2]).view("<u4")[..., 0]
    b0 = np.zeros((h, w, 2), dtype="<f2")
    b0[:, :, 0] = norm[:, :, 2]
    b0_u32 = b0.view("<u4")[..., 0]
    p0 = out_buf[0, : (h + 4) * stride].reshape(h + 4, stride)
    p1 = out_buf[1, : (h + 4) * stride].reshape(h + 4, stride)
    p0[2 : 2 + h, 32 : 32 + w] = rg
    p1[2 : 2 + h, 32 : 32 + w] = b0_u32


class ZipDepthRunner:
    """Manages sealed zipdepth_link.bin image, VTCM resident weights, and DDR plan."""

    def __init__(self, dev, mem, loader, image: bytes, plan: dict, hl_mod, *, is_i8: bool = False):
        self.dev = dev
        self.mem = mem
        self.loader = loader
        self.image = image
        self.plan = plan
        self.HL = hl_mod
        self.is_i8 = is_i8
        self.magic = ZPI8.I8_MAGIC if is_i8 else ZP.ZD_MAGIC
        self.reservation = image + bytes(CODE_BYTES - len(image))
        self.reservation_sealed = bytearray(self.reservation)
        struct.pack_into("<I", self.reservation_sealed, SEAL_AT - CODE, SEAL)
        self.res_unsealed_np = np.frombuffer(self.reservation, dtype=np.uint8)
        self.res_sealed_np = np.frombuffer(bytes(self.reservation_sealed), dtype=np.uint8)
        self.sealed = False
        self.held_power = None
        self._fast_active = False
        self._saved_slots: list[tuple[int, bytes]] = []
        self._zero_192 = bytes(192)
        self._last_dsp_s = 0.0
        self.tag = (0, 0, 0, 0)
        while not self.tag[0]:
            self.tag = struct.unpack("<4I", secrets.token_bytes(16))

        self.out_depth = np.empty((plan["height"], plan["width"]), dtype=np.float32)
        if is_i8:
            self.mean_c = np.ascontiguousarray(plan["mean"], dtype=np.float32)
            self.inv_std_scaled_c = np.ascontiguousarray(1.0 / (plan["std"] * plan["rgb_scale"]), dtype=np.float32)
            self.rgb_zp = float(plan["rgb_zp"])
        else:
            lay_in = ZP.tensor_layout(4, plan["height"], plan["width"])
            self.in_lay = lay_in
            self.stage_buf = np.zeros((2, lay_in["plane_vecs"] * 32), dtype="<u4")
            self.mean_c = np.ascontiguousarray(plan["input_norm_mean"], dtype=np.float32)
            self.inv_std_c = np.ascontiguousarray(1.0 / plan["input_norm_std"], dtype=np.float32)
        self._input_halo_zeroed = False

    def _check_reservation(self, sealed: bool):
        from framenpu import RecoveryRequired

        if _STAGE_LIB is not None:
            exp = self.res_sealed_np if sealed else self.res_unsealed_np
            if not _STAGE_LIB.zd_memeq(self.dev._transport.base + CODE, exp.ctypes.data, CODE_BYTES):
                raise RecoveryRequired("linked zipdepth reservation/seal differs")
            return
        mem = self.mem
        if bytes(mem[CODE : CODE + len(self.image)]) != self.image:
            raise RecoveryRequired("linked zipdepth image changed")
        seal = struct.unpack_from("<I", mem, SEAL_AT)[0]
        rest = bytes(mem[CODE + len(self.image) : CODE + CODE_BYTES])
        pad_len = SEAL_AT - CODE - len(self.image)
        if seal != (SEAL if sealed else 0) or any(rest[:pad_len]) or any(rest[pad_len + 4 :]):
            raise RecoveryRequired("linked zipdepth reservation padding/seal differs")

    def admin(self, command: int) -> float:
        from framenpu import RecoveryRequired

        def validate(result):
            self.HL.linked_completion(result, len(self.image), output_bytes=256, admin=True)

        before = self.sealed
        data = struct.pack("<4I", ADMIN_MAGIC, command, CODE, CODE_BYTES).ljust(128, b"\0")
        res = self.dev._submit(
            self.loader,
            data,
            opcode=ADMIN_OPCODE,
            params=(0,),
            output_size=256,
            use_direct=True,
            _completion_validator=validate,
            _prepare=lambda t: self._check_reservation(before),
            _held_power=self.held_power,
        )
        m = struct.unpack_from("<64I", res.output)
        after = command == 7
        if (
            m[0] != ADMIN_MAGIC
            or not SLOT_UNCACHED <= m[1] < SLOT_UNCACHED + len(self.loader.code)
            or m[2] != (SEAL if after else 0)
            or any(m[3:])
        ):
            raise RecoveryRequired(f"admin metadata differs: {[hex(w) for w in m[:4]]}")
        self.sealed = after
        self._check_reservation(after)
        return res.kernel_reference_ticks / TICKS_PER_MS

    def seal(self) -> float:
        from framenpu import RecoveryRequired

        self.mem[CODE : CODE + CODE_BYTES] = self.reservation
        if bytes(self.mem[CODE : CODE + CODE_BYTES]) != self.reservation:
            raise RecoveryRequired("linked zipdepth image readback differs")
        return self.admin(7)

    def enter_fast_mode(self):
        """Pin teacher_link_loader.fjob in p.code and skip per-frame 13.6 KiB uncached backup/restore.
        Always paired with exit_fast_mode() in finally so the arena is restored byte-for-byte."""
        if self._fast_active:
            return
        from framenpu.device import PROFILE as P

        t = self.dev._transport
        spans = [(P.code, P.code_size), (P.header, 256), (P.status, 192), (P.arena, 1152), (P.backup, 8192)]
        self._saved_slots = [(off, bytes(t.memory[off : off + length])) for off, length in spans]
        t.memory[P.code : P.code + P.code_size] = self.loader.code.ljust(P.code_size, b"\0")
        t.memory[P.header : P.header + 256] = bytes(256)
        t.memory[P.arena : P.arena + 128] = bytes(128)
        self._fast_active = True

    def exit_fast_mode(self):
        """Restore p.code / p.header / p.status / p.arena / p.backup byte-for-byte."""
        if not self._fast_active:
            return
        self._fast_active = False
        t = self.dev._transport
        if not t.poisoned:
            for off, saved in self._saved_slots:
                t.memory[off : off + len(saved)] = saved
        self._saved_slots = []

    def _submit_zd(self, payload_words: tuple[int, ...], *, read_profile: bool = False) -> tuple[list[int], float]:
        if self._fast_active:
            from framenpu import JobFailed, RecoveryRequired
            from framenpu.device import DIRECT, HMX, JOB_ABI, JOB_MAGIC, PROFILE as P

            t = self.dev._transport
            t.claim(self.dev.claim_timeout)
            published = False
            returned = False
            try:
                self.dev._sequence = (self.dev._sequence + 1) & 0xFFFFFFFF or 1
                seq = self.dev._sequence
                struct.pack_into(
                    "<16I",
                    t.memory,
                    P.header,
                    seq,
                    JOB_MAGIC,
                    JOB_ABI,
                    HMX | DIRECT,
                    1152,
                    0,
                    128,
                    128,
                    1024,
                    ZP.ZD_OPCODE,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
                t.memory[P.status : P.status + 192] = self._zero_192
                struct.pack_into(f"<{len(payload_words)}I", t.memory, P.arena, *payload_words)
                published = True
                t.publish(direct=True)
                if self._last_dsp_s > 0.002:
                    time.sleep(self._last_dsp_s - 0.0012)
                # Tight completion poll (<15 us wake latency!)
                end_t = time.monotonic() + self.dev.timeout
                while True:
                    if (
                        t.get(P.status) == seq
                        and t.get(P.status + 64) == seq
                        and t.get(P.status + 128) == seq
                        and t.get(P.control) == 3
                    ):
                        break
                    if time.monotonic() >= end_t:
                        t.poisoned = True
                        raise RecoveryRequired("fast direct DSP job timed out")
                returned = True
                failed = []
                for i in range(3):
                    err = t.get(P.status + i * 64 + 8)
                    if err:
                        failed.append((i, err, t.get(P.status + i * 64 + 12)))
                if read_profile:
                    meta = list(struct.unpack_from("<256I", t.memory, P.arena + 128))
                else:
                    meta = list(struct.unpack_from("<6I", t.memory, P.arena + 128))
                t.put(P.callback, 0)
                t.acknowledge(self.dev.timeout)
                if failed:
                    raise JobFailed(f"DSP kernel failed: {failed!r}")
                if not IMAGE_CACHED <= meta[1] < IMAGE_CACHED + len(self.image):
                    raise RuntimeError(f"zipdepth executed outside cached alias: pc={meta[1]:#x}")
                dsp_ms = meta[3] / TICKS_PER_MS
                self._last_dsp_s = dsp_ms * 1e-3
                return meta, dsp_ms
            except BaseException as exc:
                if published and not returned:
                    t.poisoned = True
                    raise RecoveryRequired("fast direct DSP job interrupted") from exc
                if not published:
                    t.release_unsubmitted()
                raise

        def validate(result):
            self.HL.linked_completion(result, len(self.image), output_bytes=1024)

        data = struct.pack(f"<{len(payload_words)}I", *payload_words).ljust(128, b"\0")
        res = self.dev._submit(
            self.loader,
            data,
            opcode=ZP.ZD_OPCODE,
            params=(1, 0, 0, 0, 0, 0),
            output_size=1024,
            use_direct=True,
            _completion_validator=validate,
            _held_power=self.held_power,
        )
        meta = list(struct.unpack_from("<256I", res.output))
        if not IMAGE_CACHED <= meta[1] < IMAGE_CACHED + len(self.image):
            raise RuntimeError(f"zipdepth executed outside cached alias: pc={meta[1]:#x}")
        return meta, res.kernel_reference_ticks / TICKS_PER_MS

    def cache_maint(self, clean: int = 1) -> float:
        """Invalidate (clean=0) or clean+invalidate (clean=1) the entire cached DDR window."""
        payload = (
            ZP.ZD_MAGIC,
            ZP.DSP_CACHED_BASE + ZP.WIN_LO,
            ZP.WIN_SIZE,
            clean,
            *self.tag,
            2,  # mode 2: cache maintenance
            0,
        )
        meta, ms = self._submit_zd(payload)
        if meta[0] != ZD_STATUS_OK:
            raise RuntimeError(f"cache_maint(clean={clean}) failed: status={meta[0]:#x}")
        return ms

    def upload_weights(self) -> float:
        """Upload the 5.29 MB VTCM resident blob in chunks via DDR window,
        then install DDR static weights + descriptor table."""
        blob = self.plan["blob_bytes"]
        chunk_max = 2 * 1024 * 1024  # 2 MiB per chunk (16384 vectors, < 1 ms each)
        total_ms = 0.0
        off = 0
        while off < len(blob):
            chunk = blob[off : off + chunk_max]
            assert len(chunk) % 128 == 0
            vecs = len(chunk) // 128
            is_last = 1 if (off + len(chunk) == len(blob)) else 0
            # Stage chunk at WIN_LO temporarily
            self.mem[ZP.WIN_LO : ZP.WIN_LO + len(chunk)] = chunk
            payload = (
                self.magic,
                ZP.DSP_BASE + ZP.WIN_LO,
                ZP.BLOB_LO + off,
                vecs,
                *self.tag,
                1,  # mode 1: copy to VTCM blob
                is_last,
            )
            meta, ms = self._submit_zd(payload)
            if meta[0] != ZD_STATUS_OK:
                raise RuntimeError(f"VTCM blob upload failed at off={off}: status={meta[0]:#x}")
            total_ms += ms
            off += len(chunk)

        # Now write DDR static region (descriptors + remaining DDR weights + scales/biases + aux)
        ddr_static = self.plan["ddr_static_bytes"]
        self.mem[ZP.WIN_LO : ZP.WIN_LO + len(ddr_static)] = ddr_static
        in_off = self.plan["input_ddr_offset"]
        in_bytes = self.plan["input_bytes"]
        self.mem[in_off : in_off + in_bytes] = bytes(in_bytes)
        self._input_halo_zeroed = True
        return total_ms

    def _stage_input(self, rgb_nhwc: np.ndarray):
        p = self.plan
        in_off = p["input_ddr_offset"]
        in_bytes = p["input_bytes"]
        if self.is_i8:
            if _STAGE_LIB is not None:
                rgb_c = (
                    rgb_nhwc
                    if (rgb_nhwc.dtype == np.float32 and rgb_nhwc.flags.c_contiguous)
                    else np.ascontiguousarray(rgb_nhwc, dtype=np.float32)
                )
                _STAGE_LIB.zd_stage_rgb_u8(
                    rgb_c.ctypes.data,
                    self.mean_c.ctypes.data,
                    self.inv_std_scaled_c.ctypes.data,
                    self.rgb_zp,
                    self.dev._transport.base + in_off,
                    p["height"],
                    p["width"],
                )
            else:
                q = np.round((rgb_nhwc - self.mean_c) * self.inv_std_scaled_c + self.rgb_zp).clip(0, 255).astype(np.uint8)
                H, W = p["height"], p["width"]
                ev = np.zeros((H, W // 8, 4, 4), dtype=np.uint8)
                od = np.zeros((H, W // 8, 4, 4), dtype=np.uint8)
                ev[:, :, :3, :] = q[:, 0::2, :].reshape(H, W // 8, 4, 3).transpose(0, 1, 3, 2)
                od[:, :, :3, :] = q[:, 1::2, :].reshape(H, W // 8, 4, 3).transpose(0, 1, 3, 2)
                packed = np.concatenate([ev.reshape(H, -1), od.reshape(H, -1)], axis=1)
                self.mem[in_off : in_off + packed.nbytes] = packed.tobytes()
            return
        if _STAGE_LIB is not None:
            if not self._input_halo_zeroed:
                self.mem[in_off : in_off + in_bytes] = bytes(in_bytes)
                self._input_halo_zeroed = True
            rgb_c = np.ascontiguousarray(rgb_nhwc, dtype=np.float32)
            _STAGE_LIB.zd_stage_rgb_fp16(
                rgb_c.ctypes.data,
                self.mean_c.ctypes.data,
                self.inv_std_c.ctypes.data,
                self.dev._transport.base + in_off,
                p["height"],
                p["width"],
                self.in_lay["row_vecs"],
                self.in_lay["plane_vecs"],
            )
        else:
            stage_rgb_nhwc_to_grid(
                rgb_nhwc,
                p["input_norm_mean"],
                p["input_norm_std"],
                self.stage_buf,
                p["height"],
                p["width"],
                self.in_lay["row_vecs"],
                self.in_lay["plane_vecs"],
            )
            self.mem[in_off : in_off + in_bytes] = self.stage_buf.tobytes()

    def infer_rgb_nhwc(
        self, rgb_nhwc: np.ndarray, *, profile: bool = False, out_dst: np.ndarray | None = None
    ) -> tuple[np.ndarray, float, list[int]]:
        """Run full ZipDepth inference on [H, W, 3] float32 RGB in [0, 1].
        Returns (depth [H, W] float32, total_dsp_ms, per_op_ticks)."""
        p = self.plan
        self._stage_input(rgb_nhwc)

        table_addr = ZP.DSP_BASE + ZP.WIN_LO
        num_ops = p["num_ops"]
        op = 0
        dsp_ms = 0.0
        op_ticks = [0] * num_ops
        reloaded = False

        while op < num_ops:
            payload = (self.magic, table_addr, op, num_ops, *self.tag, 0, 0, 0, 0, 0, 0)
            meta, ms = self._submit_zd(payload, read_profile=profile)
            if meta[0] == ZD_STATUS_RELOAD:
                if reloaded:
                    raise RuntimeError("VTCM blob invalidated twice during one frame")
                was_fast = self._fast_active
                if was_fast:
                    self.exit_fast_mode()
                self.upload_weights()
                if was_fast:
                    self.enter_fast_mode()
                self._stage_input(rgb_nhwc)
                op = 0
                reloaded = True
                continue
            if meta[0] != ZD_STATUS_OK:
                raise RuntimeError(
                    f"zipdepth DSP op failed: status={meta[0]:#x} op={meta[4]} kind={meta[5]}"
                )
            dsp_ms += ms
            next_op = meta[2]
            if profile:
                prev_t = 0
                for k in range(op, next_op):
                    cur_t = meta[16 + k]
                    op_ticks[k] = cur_t - prev_t
                    prev_t = cur_t
            if next_op <= op:
                raise RuntimeError(f"zipdepth made no progress at op={op}")
            op = next_op

        out_off = p["output_ddr_offset"]
        out_bytes = p["output_bytes"]
        n_pix = p["height"] * p["width"]
        dst = self.out_depth if out_dst is None else out_dst
        if _STAGE_LIB is not None:
            _STAGE_LIB.zd_fp16_to_fp32(
                self.dev._transport.base + out_off,
                dst.ctypes.data,
                n_pix,
            )
            return dst, dsp_ms, op_ticks
        depth_f16 = np.frombuffer(bytes(self.mem[out_off : out_off + out_bytes]), dtype="<f2")
        depth = depth_f16.reshape(p["height"], p["width"]).astype(np.float32)
        if out_dst is not None:
            out_dst[...] = depth
            return out_dst, dsp_ms, op_ticks
        return depth, dsp_ms, op_ticks


# ---------------------------------------------------------------------------
# Unix Socket + memfd Shared-Memory Server
# ---------------------------------------------------------------------------


def create_memfd_shm(width: int, height: int):
    rgb_off = 128
    rgb_bytes = width * height * 3 * 4
    depth_off = (rgb_off + rgb_bytes + 127) & ~127
    depth_bytes = width * height * 4
    total_size = (depth_off + depth_bytes + 4095) & ~4095

    fd = os.memfd_create("framedepth-npud", os.MFD_CLOEXEC)
    os.ftruncate(fd, total_size)
    mm = mmap.mmap(fd, total_size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    IPC_HDR.pack_into(mm, 0, IPC_MAGIC, IPC_VERSION, width, height, rgb_off, depth_off, 0.0, 0.0, 0)
    return fd, mm, rgb_off, depth_off


class ServeMetrics:
    """Low-overhead, read-only snapshots for framedepth-npu-top.

    The memory figures are the offline plan's high-water marks and fixed
    reservations, not a claim about free memory elsewhere in the chip. DSP
    seconds are the sum of the model's measured per-op times. The top tool
    differences these cumulative counters; it never opens an inference client.
    """

    def __init__(self, runner: ZipDepthRunner, directory: Path, log):
        self.path = directory / "stats.json"
        self.tmp = directory / ".stats.json.tmp"
        self.log = log
        self.frames = 0
        self.connected = False
        self.total_dsp_s = 0.0
        self.total_wall_s = 0.0
        self.last_dsp_ms = 0.0
        self.last_wall_ms = 0.0
        self.last_write = 0.0
        self.write_failed = False
        module = ZPI8 if runner.is_i8 else ZP
        p = runner.plan
        self.static = {
            "version": 1,
            "pid": os.getpid(),
            "started_at": time.time(),
            "width": p["width"],
            "height": p["height"],
            "memory": {
                "vtcm_scratch_peak_bytes": p["vtcm_peak_bytes"],
                "vtcm_scratch_capacity_bytes": module.VTCM_SIZE,
                "vtcm_resident_bytes": p["blob_used_bytes"],
                "vtcm_resident_capacity_bytes": module.BLOB_SIZE,
                "ddr_peak_bytes": p["ddr_peak_bytes"],
                "ddr_capacity_bytes": module.WIN_SIZE,
                "ddr_static_bytes": len(p["ddr_static_bytes"]),
            },
        }

    def record(self, frames: int, dsp_ms: float, wall_ms: float):
        self.frames = frames
        self.last_dsp_ms = dsp_ms
        self.last_wall_ms = wall_ms
        self.total_dsp_s += dsp_ms / 1000.0
        self.total_wall_s += wall_ms / 1000.0
        self.write()

    def write(self, force: bool = False):
        now = time.monotonic()
        if not force and now - self.last_write < 0.25:
            return
        self.last_write = now
        data = {
            **self.static,
            "updated_at": time.time(),
            "monotonic": now,
            "frames": self.frames,
            "client_connected": self.connected,
            "total_dsp_s": self.total_dsp_s,
            "total_wall_s": self.total_wall_s,
            "last_dsp_ms": self.last_dsp_ms,
            "last_wall_ms": self.last_wall_ms,
        }
        try:
            with self.tmp.open("w", encoding="utf-8") as stream:
                json.dump(data, stream, separators=(",", ":"))
            os.chmod(self.tmp, 0o644)
            os.replace(self.tmp, self.path)
        except OSError as exc:
            if not self.write_failed:
                self.log(f"metrics snapshot unavailable: {exc}")
                self.write_failed = True

    def close(self):
        try:
            self.path.unlink()
            self.tmp.unlink(missing_ok=True)
        except OSError:
            pass


def serve_loop(runner: ZipDepthRunner, sock_path: Path, uid: int, log):
    p = runner.plan
    W, H = p["width"], p["height"]
    memfd, shm, rgb_off, depth_off = create_memfd_shm(W, H)
    rgb_view = np.frombuffer(shm, dtype=np.float32, count=H * W * 3, offset=rgb_off).reshape(H, W, 3)
    depth_view = np.frombuffer(shm, dtype=np.float32, count=H * W, offset=depth_off).reshape(H, W)

    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists():
        sock_path.unlink()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    os.chown(sock_path, uid, -1)
    os.chmod(sock_path, 0o660)
    srv.listen(2)
    srv.settimeout(0.5)

    stopping = False

    def on_sig(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    frames = 0
    metrics = ServeMetrics(runner, sock_path.parent, log)
    metrics.write(force=True)
    log(f"serving {W}x{H} ZipDepth on {sock_path} (uid={uid})")
    try:
        while not stopping:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            log("client connected")
            metrics.connected = True
            metrics.write(force=True)
            try:
                # Send 64-byte header + memfd via SCM_RIGHTS
                hdr = bytes(shm[:64])
                conn.sendmsg([hdr], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("i", memfd))])
                conn.settimeout(1.0)
                while not stopping:
                    try:
                        req = conn.recv(1)
                    except socket.timeout:
                        continue
                    if not req:
                        break
                    t0 = time.perf_counter()
                    try:
                        _, dsp_ms, _ = runner.infer_rgb_nhwc(rgb_view, out_dst=depth_view)
                        frames += 1
                        wall_ms = (time.perf_counter() - t0) * 1e3
                        IPC_HDR.pack_into(
                            shm, 0, IPC_MAGIC, IPC_VERSION, W, H, rgb_off, depth_off, dsp_ms, wall_ms, frames
                        )
                        metrics.record(frames, dsp_ms, wall_ms)
                        conn.sendall(b"\x00")
                    except Exception as exc:
                        log(f"inference error: {exc}")
                        conn.sendall(b"\x01")
                        raise
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                conn.close()
                metrics.connected = False
                metrics.write(force=True)
                log(f"client disconnected (total frames={frames})")
    finally:
        metrics.close()
        srv.close()
        if sock_path.exists():
            sock_path.unlink()
        del rgb_view, depth_view
        gc.collect()
        try:
            shm.close()
        except BufferError:
            # An exception traceback can briefly keep a NumPy view alive. Do
            # not let that hide the real inference/recovery exception.
            log("shared memory still exported at shutdown")
        os.close(memfd)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True, help="Path to .zdnpu model archive")
    ap.add_argument("--image", type=Path, required=True, help="Path to zipdepth_link.bin")
    ap.add_argument("--loader", type=Path, required=True, help="Path to teacher_link_loader.fjob")
    ap.add_argument(
        "--framenpu",
        type=Path,
        default=(HERE / "framenpu" if (HERE / "framenpu/src/framenpu").is_dir()
                 else HERE.parent / "build-deps" / "framenpu"),
        help="Path to the bundled framenpu checkout",
    )
    ap.add_argument("--bench", type=int, default=0, help="Run self-test + N benchmark frames and exit")
    ap.add_argument("--ref-rgb", type=Path, default=None, help="Optional .npy [H,W,3] f32 input for accuracy test")
    ap.add_argument("--ref-depth", type=Path, default=None, help="Optional .npy [H,W] f32 expected depth for accuracy test")
    ap.add_argument("--save-depth", type=Path, default=None, help="Save NPU output depth .npy")
    ap.add_argument("--serve", action="store_true", help="Run IPC daemon")
    ap.add_argument("--sock", type=Path, default=Path("/run/framedepth-npud/depth.sock"))
    ap.add_argument("--uid", type=int, default=1000)
    ap.add_argument("--cpus", default="4-7", help="CPU core list/range for low-jitter serving (big cores)")
    ap.add_argument("--profile-ops", action="store_true", help="Print per-op DSP timings")
    args = ap.parse_args()

    if os.geteuid() != 0:
        ap.error("root required (HMX power control via /dev/mem)")

    # Low-jitter timer slack (1 us) and big-core affinity (matches ft-npud)
    try:
        ctypes.CDLL(None, use_errno=True).prctl(29, 1000, 0, 0, 0)
        if args.cpus:
            avail = os.sched_getaffinity(0)
            want = set()
            for part in args.cpus.split(","):
                if "-" in part:
                    lo, hi = part.split("-", 1)
                    want.update(range(int(lo), int(hi) + 1))
                else:
                    want.add(int(part))
            pinned = want & avail
            if pinned:
                os.sched_setaffinity(0, pinned)
    except OSError:
        pass

    log = lambda m: print(time.strftime("%T ") + m, file=sys.stderr, flush=True)

    add_framenpu_paths(args.framenpu)
    from framenpu import Device, Job, RecoveryRequired
    from framenpu.errors import DeviceBusy
    from framenpu.resident_gemm import _lease, RECORD
    from framenpu.resident_landmark import CONTROL, ARENA_START, ARENA_END
    from hardware_hmx import PowerSnapshot, audited_device
    from hardware_resident import settled_health
    import hardware_teacher_link as HL

    HL.CODE_BYTES = CODE_BYTES
    HL.SEAL_AT = SEAL_AT

    loader = Job.load(args.loader)
    image = args.image.read_bytes()
    is_i8 = args.model.suffix == ".zdi8"
    plan = ZPI8.build_i8_plan(args.model) if is_i8 else ZP.build_plan(args.model)
    log(
        f"planned {args.model.name} ({'INT8 HMX' if is_i8 else 'W8A16 FP16'} {plan['width']}x{plan['height']}): "
        f"{plan['num_ops']} ops, VTCM blob {plan['blob_used_bytes']/1e6:.2f} MB, "
        f"DDR static {len(plan['ddr_static_bytes'])/1e6:.2f} MB"
    )

    try:
        lease = _lease()
    except DeviceBusy:
        raise SystemExit("NPU lease busy (stop ft-npud.service first or use shared daemon)")

    try:
        with PowerSnapshot() as power:
            baseline = power.read()
            settled_health(power, baseline)
            with Device() as observer:
                mem = observer._transport.memory
                if bytes(mem[CONTROL : CONTROL + 8]) == RECORD:
                    raise SystemExit("resident refusal record present")
                before = bytes(mem[ARENA_START:ARENA_END])
            window = before[ZP.WIN_LO - ARENA_START : ZP.WIN_HI - ARENA_START]
            reservation = before[CODE - ARENA_START : CODE + CODE_BYTES - ARENA_START]

            unsafe = False
            retired = True
            try:
                with Device(dispatch="direct") as dev:
                    runner = ZipDepthRunner(dev, dev._transport.memory, loader, image, plan, HL, is_i8=is_i8)
                    runner.mem[ZP.WIN_LO : ZP.WIN_HI] = bytes(ZP.WIN_SIZE)
                    try:
                        seal_ms = runner.seal()
                        runner.held_power = dev._hold_power()
                        up_ms = runner.upload_weights()
                        log(f"sealed ({seal_ms:.2f} ms), HMX power held, VTCM weights uploaded ({up_ms:.2f} ms)")

                        # Fast low-latency wait (20 us polling instead of 100 us sleep)
                        def fast_wait(predicate, timeout):
                            end = time.monotonic() + timeout
                            while time.monotonic() < end:
                                if predicate():
                                    return True
                                time.sleep(0.00002)
                            return bool(predicate())

                        dev._transport.wait = fast_wait
                        runner.enter_fast_mode()

                        # Self-test / optional reference verification
                        H, W = plan["height"], plan["width"]
                        if args.ref_rgb is not None:
                            rgb = np.load(args.ref_rgb).astype(np.float32)
                        else:
                            rgb = np.random.default_rng(42).uniform(0.0, 1.0, (H, W, 3)).astype(np.float32)

                        t0 = time.perf_counter()
                        depth, dsp_ms, op_ticks = runner.infer_rgb_nhwc(rgb, profile=args.profile_ops)
                        wall_ms = (time.perf_counter() - t0) * 1e3
                        log(
                            f"self-test frame ok: dsp={dsp_ms:.2f} ms, wall={wall_ms:.2f} ms, "
                            f"depth min={depth.min():.4f} max={depth.max():.4f} mean={depth.mean():.4f}"
                        )
                        if args.save_depth is not None:
                            np.save(args.save_depth, depth)
                        if args.ref_depth is not None:
                            ref = np.load(args.ref_depth).astype(np.float32)
                            rng = float(np.percentile(ref, 95) - np.percentile(ref, 5))
                            err = float(np.mean(np.abs(ref - depth)) / (rng + 1e-8) * 100.0)
                            corr = float(np.corrcoef(ref.ravel(), depth.ravel())[0, 1])
                            max_diff = float(np.max(np.abs(ref - depth)))
                            log(f"vs reference: err={err:.3f}%, corr={corr:.6f}, max_abs={max_diff:.5f}")
                        if args.profile_ops:
                            for idx, (d, tk) in enumerate(zip(plan["descs"], op_ticks)):
                                log(
                                    f"  op {idx:2d} kind={d[0]:2d} {d[8]:3d}->{d[9]:3d} "
                                    f"{d[12]:3d}x{d[13]:3d} : {tk / TICKS_PER_MS:6.3f} ms"
                                )

                        if args.bench > 0:
                            dsp_times, wall_times = [], []
                            for _ in range(args.bench):
                                tb = time.perf_counter()
                                _, dms, _ = runner.infer_rgb_nhwc(rgb)
                                wall_times.append((time.perf_counter() - tb) * 1e3)
                                dsp_times.append(dms)
                            log(
                                f"bench ({args.bench} frames): "
                                f"DSP median={np.median(dsp_times):.2f} ms p95={np.percentile(dsp_times, 95):.2f} ms | "
                                f"wall median={np.median(wall_times):.2f} ms p95={np.percentile(wall_times, 95):.2f} ms "
                                f"({1000.0 / np.median(wall_times):.1f} fps)"
                            )

                        if args.serve:
                            serve_loop(runner, args.sock, args.uid, log)

                    except RecoveryRequired:
                        unsafe = True
                        raise
                    finally:
                        runner.exit_fast_mode()
                        if runner.held_power is not None:
                            held, runner.held_power = runner.held_power, None
                            if unsafe or dev._transport.poisoned:
                                held.abandon()
                            else:
                                dev._release_power(held)
                        if runner.sealed:
                            retired = False
                            if not unsafe and not dev._transport.poisoned:
                                runner.admin(8)
                                retired = True
            except RecoveryRequired:
                unsafe = True
                raise
            finally:
                after = None
                if not unsafe and retired:
                    with Device() as observer:
                        mem = observer._transport.memory
                        mem[ZP.WIN_LO : ZP.WIN_HI] = window
                        mem[CODE : CODE + CODE_BYTES] = reservation
                        after = bytes(mem[ARENA_START:ARENA_END])
                log(f"arena restored byte-for-byte: {after == before}")
            if after != before:
                raise SystemExit("arena differs after restoration")
            settled_health(power, baseline)
    finally:
        lease.close()


if __name__ == "__main__":
    main()
