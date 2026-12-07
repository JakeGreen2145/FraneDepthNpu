# FraneDepthNpu Hexagon runtime

This directory contains the ZipDepth-specific part of the native Steam Frame
NPU backend: model export and planning, Hexagon v75 kernels, the host daemon,
and the zero-copy IPC protocol used by `companion/npu_depth.cpp`.

The generic CDSP implementation is **not vendored here**. It is a pinned source
dependency on [FrameNPU / framenpu-cdsp](https://github.com/NatTheDyke/framenpu-cdsp)
revision [`bf54e6fdd31eba8b327c58cb1e95ceabc735cdd2`](https://github.com/NatTheDyke/framenpu-cdsp/commit/bf54e6fdd31eba8b327c58cb1e95ceabc735cdd2).
That revision matches the `framenpu` module and hardware-support API this
runtime was validated with. Newer releases use the `framenpu_cdsp` plugin API
and are not drop-in compatible.

## Compatibility and safety

- SM8650 / Hexagon v75 Steam Frame, CDSP ABI 9.
- Validated on SteamOS 0.5.11 with `cdsp_sm8650.mbn` SHA-256
  `4f9fd567eb582c24f1f960a6525fafb0bd75733223ffa7ce8d6541cfd2a62b1c`.
- Python 3.11+ and NumPy. The launcher defaults to the Python environment
  shipped with the headset's Frametop NPU research installation.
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
it on exit. It selects `build-deps/framenpu` and the included, hash-checked
`teacher_link_loader.fjob`. `FD_NPU_PYTHON`, `FD_FRAMENPU`, and
`FD_NPU_LOADER` can override those paths.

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

### Optional systemd service

The included unit assumes the repository is cloned at
`/home/steamos/FraneDepthNpu`. After fetching the dependency:

```bash
sudo cp npu-runtime/framedepth-npud.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now framedepth-npud.service
```

The unit conflicts with `ft-npud.service` and runs the daemon on CPU 7. Stop
it with `sudo systemctl stop framedepth-npud.service`, then restart
`ft-npud.service` if hand tracking is needed.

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

Run the daemon's own benchmark and per-op profile with:

```bash
sudo bash npu-runtime/run_on_frame.sh bench 512x288
```

## What belongs where

Keep in **FraneDepthNpu**:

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
