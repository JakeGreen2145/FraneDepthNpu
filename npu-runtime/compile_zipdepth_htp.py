"""Compile the complete ZipDepth graph for Snapdragon 8 Gen 3 without inference."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import onnxruntime as ort
import onnxruntime_qnn as qnn


def compile_context(input_model: Path, output_model: Path):
    if output_model.exists():
        raise FileExistsError(output_model)
    name = qnn.get_ep_name()
    ort.register_execution_provider_library(name, qnn.get_library_path())
    try:
        devices = [device for device in ort.get_ep_devices() if device.ep_name == name]
        if not devices:
            raise RuntimeError("The QNN plugin exposed no device for offline compilation.")
        with TemporaryDirectory(dir=output_model.parent) as directory:
            candidate = Path(directory).resolve() / output_model.name
            opts = ort.SessionOptions()
            opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            opts.add_session_config_entry("ep.context_enable", "1")
            opts.add_session_config_entry("ep.context_embed_mode", "1")
            opts.add_session_config_entry("ep.context_file_path", str(candidate))
            opts.add_provider_for_devices(devices, {
                "backend_type": "htp",
                "soc_model": "SM8650",
                "htp_arch": "75",
                "disable_file_mapped_weights": "1",
                "enable_htp_prepare_only": "1",
                "offload_graph_io_quantization": "0",
            })
            session = ort.InferenceSession(
                str(input_model), sess_options=opts, enable_fallback=False,
            )
            del session, opts
            model = onnx.load(candidate)
            (node,) = model.graph.node
            if (node.domain, node.op_type) != ("com.microsoft", "EPContext"):
                raise RuntimeError("Expected a single compiled context covering the full model.")
            context = next((attr.s for attr in node.attribute if attr.name == "ep_cache_context"), b"")
            if not context or not any(attr.name == "embed_mode" and attr.i == 1 for attr in node.attribute):
                raise RuntimeError("The model has no embedded HTP context.")
            candidate.rename(output_model.resolve())
        print(f"Wrote {output_model} with an embedded {len(context):,}-byte HTP context")
    finally:
        ort.unregister_execution_provider_library(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_model", type=Path)
    parser.add_argument("output_model", type=Path)
    args = parser.parse_args()
    compile_context(args.input_model, args.output_model)


if __name__ == "__main__":
    main()
