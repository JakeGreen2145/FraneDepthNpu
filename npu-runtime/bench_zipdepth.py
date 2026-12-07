"""Measure ZipDepth inference independently of browser capture and rendering."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def open_model(model: Path, htp_library: Path | None, use_qnn: bool, threads: int):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    if use_qnn:
        import onnxruntime_qnn as qnn

        name = qnn.get_ep_name()
        ort.register_execution_provider_library(name, qnn.get_library_path())
        devices = [device for device in ort.get_ep_devices() if device.ep_name == name]
        if not devices:
            raise RuntimeError("The QNN plugin exposed no device for HTP inference.")
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        options.add_provider_for_devices(devices, {
            "backend_type": "htp",
            "offload_graph_io_quantization": "0",
            "qnn_context_priority": "low",
        })
        session = ort.InferenceSession(str(model), sess_options=options, enable_fallback=False)
        if name not in session.get_providers():
            raise RuntimeError("ONNX Runtime failed to create a QNN HTP inference session.")
        return session, f"{name}/HTP"

    providers = ["CPUExecutionProvider"]
    if htp_library is not None:
        qnn = "QNNExecutionProvider"
        if qnn not in ort.get_available_providers():
            raise RuntimeError("This ONNX Runtime build lacks the QNN execution provider.")
        if htp_library.name not in {"libQnnHtp.so", "QnnHtp.dll"} or not htp_library.is_file():
            raise RuntimeError("Provide the installed libQnnHtp.so or QnnHtp.dll.")
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        providers = [(qnn, {"backend_path": str(htp_library.resolve())})]

    session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
    session.disable_fallback()
    provider = session.get_providers()[0]
    if htp_library is not None and provider != qnn:
        raise RuntimeError(f"QNN HTP session creation failed. ONNX Runtime selected {provider}.")
    return session, provider


def measure(args):
    session, provider = open_model(args.model, args.htp_library, args.qnn, args.threads)
    (image,) = session.get_inputs()
    (depth,) = session.get_outputs()
    batch, channels, height, width = image.shape
    if (batch, channels) != (1, 3) or not all(
        isinstance(size, int) and size > 0 for size in (height, width)
    ):
        raise ValueError(f"Expected a fixed 1×3×H×W input, got {image.shape}.")
    if image.type != "tensor(float)" or depth.type != "tensor(float)":
        raise ValueError("Expected float32 RGB input and float32 depth output.")

    # Prepare distinct inputs up front so decode and random generation stay out
    # of the timings. Replay this batch if the benchmark needs more samples.
    inputs = np.random.default_rng(617).random((16, *image.shape), dtype=np.float32)
    durations_ms = []
    outputs = []
    for index in range(args.warmup + args.frames):
        frame = inputs[index % len(inputs)]
        start = time.perf_counter()
        (result,) = session.run([depth.name], {image.name: frame})
        elapsed_ms = (time.perf_counter() - start) * 1_000
        if result.shape != (1, 1, height, width) or not np.isfinite(result).all():
            raise RuntimeError(f"Invalid depth tensor on input {index}.")
        if index >= args.warmup:
            durations_ms.append(elapsed_ms)
            if len(outputs) < 2:
                outputs.append(result.copy())

    if np.array_equal(*outputs):
        raise RuntimeError("The first two distinct benchmark inputs returned identical depth.")

    deadline_ms = 1_000 / args.fps
    return {
        "provider": provider,
        "model": args.model.name,
        "input_shape": image.shape,
        "frames": args.frames,
        "target_fps": args.fps,
        "inference_only_budget_ms": round(deadline_ms, 2),
        "inference_only_fps": round(1_000 / np.mean(durations_ms), 2),
        "p50_ms": round(float(np.median(durations_ms)), 2),
        "p95_ms": round(float(np.percentile(durations_ms, 95)), 2),
        "max_ms": round(max(durations_ms), 2),
        "over_budget": sum(duration > deadline_ms for duration in durations_ms),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--qnn", action="store_true", help="Require the QNN plugin and HTP.")
    backend.add_argument("--htp-library", type=Path, help="Require HTP via the built-in QNN provider.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--fps", type=float, default=24.0)
    args = parser.parse_args()
    if min(args.threads, args.frames - 1, args.warmup + 1) < 1:
        parser.error("Provide at least one thread, two frames, and zero or more warmup runs.")
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("Frame rate must be finite and positive.")
    try:
        print(json.dumps(measure(args), indent=2))
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
