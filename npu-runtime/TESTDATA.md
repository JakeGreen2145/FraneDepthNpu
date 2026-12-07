# Evaluation data provenance

`ref_rgb_512x288.npy` is the first evaluation frame at 19 seconds (`sintel-19-001`)
from the [Sintel trailer](https://durian.blender.org/download/), resized to
512×288 and stored as float32 RGB in `[0, 1]`.

`ref_onnx_512x288.npy` is the corresponding float32 inverse-depth reference
computed by the 512×288 ZipDepth ONNX model.

Sintel is copyright the Blender Foundation and licensed under
[Creative Commons Attribution 3.0](https://creativecommons.org/licenses/by/3.0/).
The model reference output is distributed under the same attribution terms.
