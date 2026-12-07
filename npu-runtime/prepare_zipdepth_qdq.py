"""Calibrate a QNN ZipDepth export and compare its output to the float model."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import (
    get_qnn_qdq_config,
    qnn_preprocess_model,
)
from PIL import Image


def source_images(folder):
    images = sorted(p for p in folder.glob("*.png") if p.is_file())
    if not images:
        raise ValueError(f"No PNG frames found in {folder}")
    return images


def input_spec(model_input):
    shape = model_input.shape
    if (
        model_input.type != "tensor(float)" or len(shape) != 4 or shape[:2] != [1, 3]
        or not all(isinstance(dim, int) and dim > 0 for dim in shape[2:])
    ):
        raise ValueError(f"Expected static float32 RGB input, got {model_input.type} {shape}")
    height, width = shape[2:]
    return model_input.name, (width, height)


def read_frame(path, size):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != size:
            image = image.resize(size, Image.Resampling.BOX)
        rgb = np.asarray(image, dtype=np.float32) / 255
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])


class CalibrationFrames(CalibrationDataReader):
    def __init__(self, images, name, size):
        self.images = images
        self.name = name
        self.size = size
        self.rewind()

    def rewind(self):
        self.remaining = iter(self.images)

    def get_next(self):
        path = next(self.remaining, None)
        if path is None:
            return None
        return {self.name: read_frame(path, self.size)}


def cpu_session(model):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])


def preserve_resize_parameters(model_path, output):
    # A static Resize has integer output sizes. Leaving its floating scale
    # inputs in the graph lets the quantizer round a scale of exactly 1 away
    # from 1, which can change the operator or make it invalid.
    model = onnx.shape_inference.infer_shapes(onnx.load(model_path), strict_mode=True)
    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in [*model.graph.input, *model.graph.value_info]
    }
    constants = {tensor.name: tensor for tensor in model.graph.initializer}
    constants.update({
        node.output[0]: attr.t for node in model.graph.node if node.op_type == "Constant"
        for attr in node.attribute if attr.name == "value"
    })
    for node in model.graph.node:
        if node.op_type != "Resize" or len(node.input) < 3 or not node.input[2]:
            continue
        scales = numpy_helper.to_array(constants[node.input[2]])
        shape = shapes[node.input[0]]
        sizes = np.array(shape, dtype=np.float64) * scales
        if np.any(sizes <= 0) or np.any(sizes != np.floor(sizes)):
            raise ValueError(f"{node.name} has no exact integer output size.")
        name = node.output[0] + "_resize_sizes"
        model.graph.initializer.append(numpy_helper.from_array(sizes.astype(np.int64), name))
        if len(node.input) == 3:
            node.input.append("")
        node.input[2] = ""
        node.input[3] = name
    onnx.save(model, output)


def calibrate(model, output, calibration_dir, activation_bits):
    if output.exists():
        raise FileExistsError(output)
    images = source_images(calibration_dir)
    name, size = input_spec(cpu_session(model).get_inputs()[0])
    activations = QuantType.QUInt16 if activation_bits == 16 else QuantType.QUInt8
    with TemporaryDirectory(dir=output.parent) as stage:
        fixed = Path(stage) / "static_resize.onnx"
        preserve_resize_parameters(model, fixed)
        prepared = Path(stage) / "prepared.onnx"
        if not qnn_preprocess_model(fixed, prepared):
            prepared = fixed
        config = get_qnn_qdq_config(
            prepared, CalibrationFrames(images, name, size),
            activation_type=activations, weight_type=QuantType.QInt8,
            per_channel=True, calibration_providers=["CPUExecutionProvider"],
        )
        candidate = Path(stage) / output.name
        quantize(prepared, candidate, config)
        onnx.checker.check_model(candidate, full_check=True)
        candidate.rename(output)
    print(f"Wrote {output} with {len(images)} calibration frames")


def compare(reference, candidate, scenes):
    float_session, quant_session = cpu_session(reference), cpu_session(candidate)
    name, size = input_spec(float_session.get_inputs()[0])
    if input_spec(quant_session.get_inputs()[0]) != (name, size):
        raise ValueError("The candidate has a different RGB input contract.")
    correlations, pixel_errors, gradient_errors, temporal_errors = [], [], [], []
    previous = None
    for path in source_images(scenes):
        frame = {name: read_frame(path, size)}
        (ref,) = float_session.run(None, frame)
        (out,) = quant_session.run(None, frame)
        if ref.shape != out.shape or not np.isfinite(out).all():
            raise ValueError(f"Invalid candidate depth for {path.name}")
        spread = np.quantile(ref, 0.95) - np.quantile(ref, 0.05)
        if spread < 1e-6:
            raise ValueError(f"No measurable depth range in {path.name}")
        error = (out - ref) / spread
        correlations.append(float(np.corrcoef(ref.ravel(), out.ravel())[0, 1]))
        pixel_errors.append(float(np.abs(error).mean()))
        gradient_errors.append(float(np.abs(np.diff(error, axis=-1)).mean()))
        shot, _, index = path.stem.rpartition("-")
        frame_index = int(index) if index.isdecimal() else None
        if previous and frame_index is not None and previous[:2] == (shot, frame_index - 1):
            temporal_errors.append(float(np.abs(error - previous[2]).mean()))
        previous = (shot, frame_index, error)

    if not np.isfinite(correlations).all():
        raise ValueError("A candidate output had no measurable depth variation.")
    report = {
        "model": candidate.name,
        "frames": len(correlations),
        "adjacent_frame_pairs": len(temporal_errors),
        "median_correlation": float(np.median(correlations)),
        "min_correlation": min(correlations),
        "median_normalized_pixel_mae": float(np.median(pixel_errors)),
        "p95_normalized_pixel_mae": float(np.quantile(pixel_errors, 0.95)),
        "median_normalized_horizontal_gradient_mae": float(np.median(gradient_errors)),
        "median_normalized_temporal_error_change": (
            float(np.median(temporal_errors)) if temporal_errors else None
        ),
    }
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("calibrate")
    build.add_argument("model", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("calibration_frames", type=Path)
    build.add_argument("--activation-bits", type=int, choices=(8, 16), default=16)
    evaluate = commands.add_parser("compare")
    evaluate.add_argument("model", type=Path)
    evaluate.add_argument("candidate", type=Path)
    evaluate.add_argument("held_out_frames", type=Path)
    args = parser.parse_args()
    if args.command == "calibrate":
        calibrate(args.model, args.output, args.calibration_frames, args.activation_bits)
    else:
        compare(args.model, args.candidate, args.held_out_frames)


if __name__ == "__main__":
    main()
