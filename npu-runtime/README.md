# FrameDepthNpu Hexagon runtime

This directory contains the ZipDepth-specific part of the native Steam Frame
NPU backend: model export and planning, Hexagon v75 kernels, the host daemon,
and the zero-copy IPC protocol used by `companion/npu_depth.cpp`.

The generic CDSP implementation is a pinned source dependency on
[FrameNPU / framenpu-cdsp](https://github.com/NatTheDyke/framenpu-cdsp)
revision [`bf54e6fdd31eba8b327c58cb1e95ceabc735cdd2`](https://github.com/NatTheDyke/framenpu-cdsp/commit/bf54e6fdd31eba8b327c58cb1e95ceabc735cdd2).
`scripts/fetch-npu-deps.sh` fetches that revision and includes it in releases.
It matches the `framenpu` module and hardware-support API this runtime was
validated with. Newer releases use the `framenpu_cdsp` plugin API and are not
drop-in compatible.

**Releases are self-contained.** They include CPython 3.12.16, NumPy 2.5.5,
FrameNPU, the daemon, model, linked image, loader and native staging library.
Installing or running one needs no network, pip, QNN/ONNX Runtime, Frametop
installation, or Frametop's Python/FrameNPU files. The hardware still requires
the documented stock SteamOS firmware and `dsp_service`; the app retains its
ordinary SteamVR and Chromium requirements.

## Compatibility and safety

- SM8650 / Hexagon v75 Steam Frame, CDSP ABI 9.
- Validated on SteamOS 0.5.11 with `cdsp_sm8650.mbn` SHA-256
  `4f9fd567eb582c24f1f960a6525fafb0bd75733223ffa7ce8d6541cfd2a62b1c`.
- The bundled standalone CPython 3.12.16 and NumPy 2.5.5 runtime. No system
  Python packages or Frametop NPU research installation is used.
- Root is required for HMX power setup. Native linked jobs are trusted DSP
  code, not sandboxed model data.
- The daemon does not modify the firmware file on disk. On a clean exit it
  releases held HMX power, retires the linked image, restores the owned DDR
  window and code reservation byte-for-byte, and `run_on_frame.sh` restarts
  `ft-npud.service` if it stopped that service.
- A fault or interrupted DSP job can require explicit CDSP recovery. Do not
  keep submitting to a poisoned session.

This is experimental hardware-specific software. Review FrameNPU's own
compatibility and failure-contract documentation before device use.

## Run 512×288 depth on the NPU

From the repository root on the headset:

```bash
bash scripts/fetch-npu-deps.sh
sudo bash npu-runtime/run_on_frame.sh serve 512x288
```

The launcher stops `ft-npud.service` while the daemon owns the NPU and restores
it on exit. It selects only `build-deps/npu-python`, `build-deps/framenpu` and
the included, hash-checked `teacher_link_loader.fjob`. `FD_NPU_PYTHON`,
`FD_FRAMENPU`, and `FD_NPU_LOADER` are developer overrides; none is needed for
a normal install.

Build the companion normally, then pin its depth model to the daemon socket:

```bash
build/framedepth-companion --npu-model /run/framedepth-npud/depth.sock
```

For a standalone model benchmark through the same companion backend:

```bash
build/framedepth-companion --depthbench /run/framedepth-npud/depth.sock 10 0 0
```

The daemon and client exchange one byte per frame over a Unix stream socket.
RGB input and FP32 depth output live in a shared `memfd`; frames are not copied
through socket payloads. The client accepts either a `.sock` path or an
`npu://...` URL.

### Install the systemd service

After fetching the dependency, run the one-time installer:

```bash
sudo bash npu-runtime/install_on_frame.sh
```

It copies the standalone Python+NumPy runtime, the runtime and the pinned
FrameNPU source into the root-owned, read-only
`/home/.steamos/offload/var/lib/framedepth-npud` tree before starting anything
as root. `InaccessiblePaths` blocks `/home/steamos` and Frametop's NPU
installation from the service, enforcing the self-contained contract. The
service starts at boot and serves the app's NPU companion
on `/run/framedepth-npud/depth.sock`. If startup or its self-test fails, the
installer disables the depth service and restarts `ft-npud.service`.

The unit conflicts with `ft-npud.service`: **NPU hand tracking is stopped while
FrameDepth's NPU service owns the hardware**. Frametop's hands client falls
back to its CPU model when that service is absent, so NPU depth and CPU hand
tracking can run together. Two independent NPU daemons cannot safely share the
current exclusive lease, HMX power state, linked-code reservation and DDR/VTCM
reservations. Selecting CPU in the app changes the depth backend, but does not
by itself release the NPU. To return the NPU to NPU hand tracking, select CPU
and run:

```bash
sudo systemctl disable --now framedepth-npud.service
sudo systemctl start ft-npud.service
```

Run `sudo systemctl enable --now framedepth-npud.service` to enable NPU depth
again. The daemon runs on CPU 7 and restores its owned DSP memory and power
state on a clean stop.

### Recovery after a DSP fault

The unit uses `Restart=no`: a recovery fault stops the daemon instead of
repeatedly submitting to a poisoned session. If its log reports
`RecoveryRequired`, first stop clients and reset the stock DSP. This interrupts
DSP/camera tracking briefly. Then restore the validated inactive HMX baseline
and start depth again:

```bash
sudo systemctl stop framedepth-npud.service ft-npud.service
sudo systemctl restart dsp_service.service
sudo ~/.local/share/framedepth/npu-runtime/recover_on_frame.py
sudo systemctl start framedepth-npud.service
```

The recovery script refuses to run while either NPU daemon is active, the stock
operation gate is busy, or the HMX sequencer is busy. It uses the same
`HmxPower.close()` restoration and verification as a clean session teardown.
Do not use it to interrupt an active model or bypass a firmware incompatibility.

## Measured 512×288 results

Measured on the supported headset with the included INT8 HMX model and linked
image:

| Measurement | Result |
| --- | ---: |
| DSP graph time, 20 frames | 15.10 ms median, 15.14 ms p95 |
| Daemon wall time, 20 frames | 16.41 ms median, 16.65 ms p95 (60.9 fps) |
| C++ `NpuDepth` IPC, 240 frames | 60.75 fps sustained |
| IPC frame interval | 16.40 ms median, 16.91 ms p95, 17.97 ms max |
| IPC intervals over 16.67 ms | 31 / 240 |
| Accuracy vs the 512×288 FP32 ONNX reference | 0.995210 correlation, 4.376% normalized MAE |
| Kernel image | 19,596 / 20,352 bytes; no HVX stack spills |

These numbers cover **depth inference and its IPC client**, not an end-to-end
4K60 browser/decode/stereo-presentation guarantee. Depth inference does not use
the Adreno GPU; guided upsampling and stereo rendering still do. The accuracy
figure is for the included Sintel evaluation frame, not a multi-video quality
study; see [TESTDATA.md](TESTDATA.md) for provenance.

A 2026-12-09 live Chromium test with a 3840×2160 60 fps clip reached about
**43–45 paired depth maps/drawings per second**, with 17–18 ms model time and
about 33 ms capture preparation. Matched-frame mode intentionally presents the
picture that belongs to the completed depth map, so its output rate is limited
by the same pipeline rather than reaching 60 fps merely because Chromium
decodes 60 fps. Exact pairing keeps measured depth/picture skew at 0 ms in this
test, but does not eliminate the visible effect of a lower, uneven frame rate.
Further inference/capture optimization is needed before claiming full 4K60.

Run the daemon's own benchmark and per-op profile with:

```bash
sudo bash npu-runtime/run_on_frame.sh bench 512x288
```

## Live NPU monitor

With the system service running, no root or second inference client is needed:

```bash
~/.local/share/framedepth/npu-runtime/framedepth-npu-top
# one JSON sample for scripts:
~/.local/share/framedepth/npu-runtime/framedepth-npu-top --json
```

The monitor reports maps/s, the last DSP and whole-job times, measured DSP op
busy %, whole-job wall busy %, and the model's VTCM/DDR figures. It samples the
daemon's atomic `stats.json` snapshot once per second and adds no inference or
hardware-profiling work. DSP busy is the sum of measured model operator times,
not a Qualcomm global counter. CDSP powered time is not used: the daemon holds
HMX power even when no client is connected, so powered time would overstate
compute utilization.

Memory figures are the offline plan's high-water marks and fixed reservations
within this runtime's assigned windows, not a whole-chip free-memory report.
For the current 512×288 INT8 model these are 1,957,888 / 1,957,888 bytes of
scratch VTCM high-water, 5,299,200 / 5,300,864 bytes of resident VTCM, and a
6,062,080-byte DDR high-water window (1,386,112 bytes static). Thus this model
already fills its configured peak windows; that does not describe regions the
runtime is not permitted to use.

## What belongs where

Keep in **FrameDepthNpu**:

- `companion/npu_depth.*`: the small C++ IPC client.
- `framedepth_npud.py`: model-independent IPC serving plus the ZipDepth session
  lifecycle and current steady-state submit path.
- `zipdepth_*`: ZipDepth graph export, quantization, memory planning, and
  reference simulation.
- `hexagon/zipdepth_*`: ZipDepth's HMX/HVX kernels and linked-image builder.
- `stage_host.*`: ARM64 input/output staging.
- The calibrated `.zdi8`, linked image, and ABI-matched loader needed to
  reproduce the validated configuration.

Good **FrameNPU upstream candidates** are the generic pieces this daemon currently
has to reach into private or hardware-test APIs for:

1. A public sealed linked-image/session API covering image upload, power hold,
   job publication, completion, acknowledgement, and byte-exact teardown.
2. A supported steady-state direct-submit API that avoids repeatedly copying
   an unchanged loader while retaining the normal audited path for setup and
   recovery.
3. Public ownership/lease and completion validation interfaces, replacing
   imports from `tests/hardware_*.py`.
4. Generic model-format/layout validation and CPU-reference conformance tests.

Once those land upstream, the daemon can use them and keep only ZipDepth graph
and IPC policy here. Do not bundle a second full FrameNPU fork: that would make
security fixes, firmware checks, and recovery behavior diverge. A release can
still ship this repository's runtime plus the pinned FrameNPU revision as one
installer while their sources remain separate.

## Rebuild or export

`stage_host.so` is an ARM64 build of `stage_host.c`:

```bash
clang -O3 -march=armv8.2-a+fp16 -shared -fPIC \
  npu-runtime/stage_host.c -o npu-runtime/stage_host.so
```

Rebuild the INT8 linked image on a host with Hexagon-capable LLVM:

```bash
python3 npu-runtime/hexagon/build_zipdepth_link.py \
  --src npu-runtime/hexagon/zipdepth_i8_kernel.c \
  --ld npu-runtime/hexagon/zipdepth_link.ld \
  --sdk-include build-deps/framenpu/src/framenpu/sdk/include \
  --out npu-runtime/zipdepth_i8_link.bin
```

`zipdepth_i8_export.py` converts a simplified ZipDepth ONNX export and a
calibration set into the packed `.zdi8` model. `zipdepth_export.py` retains the
older W8A16 `.zdnpu` path. The large source ONNX files, calibration videos,
older experimental models, and local SDKs are intentionally not committed.

The optional QNN/HTP investigation tools are also included:
`prepare_zipdepth_qdq.py`, `compile_zipdepth_htp.py`, and
`bench_zipdepth.py`. They are independent of the direct CDSP runtime and use
ONNX Runtime/QNN when available.
