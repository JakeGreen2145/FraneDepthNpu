// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 FrameDepth contributors
#include "htp_depth.hpp"

#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
constexpr char kProvider[] = "QNNExecutionProvider";

Ort::Env& qnnEnvironment() {
    // Register the plugin once, including when the depth engine is restarted
    // after the browser disconnects. The environment outlives its sessions.
    static Ort::Env env = [] {
        const char* plugin = std::getenv("FD_QNN_PLUGIN");
        if (!plugin || !*plugin)
            throw std::runtime_error("Set FD_QNN_PLUGIN to the QNN provider library");
        Ort::Env runtime(ORT_LOGGING_LEVEL_WARNING, "FrameDepth HTP");
        runtime.RegisterExecutionProviderLibrary(kProvider, plugin);
        return runtime;
    }();
    return env;
}

Ort::Session openModel(const char* model) {
    Ort::Env& env = qnnEnvironment();
    std::vector<Ort::ConstEpDevice> npu;
    for (const auto& device : env.GetEpDevices()) {
        if (std::string(device.EpName()) == kProvider &&
            device.Device().Type() == OrtHardwareDeviceType_NPU)
            npu.push_back(device);
    }
    if (npu.empty()) throw std::runtime_error("QNN exposes no HTP inference device");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    options.AppendExecutionProvider_V2(env, {npu.front()}, {
        {"backend_type", "htp"},
        {"offload_graph_io_quantization", "0"},
        {"qnn_context_priority", "low"},
    });
    return Ort::Session(env, model, options);
}
}

HtpDepth::HtpDepth(const char* model) : session_(openModel(model)) {
    if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1)
        throw std::runtime_error("Expected one RGB input and one depth output");
    const auto inputType = session_.GetInputTypeInfo(0);
    const auto outputType = session_.GetOutputTypeInfo(0);
    const auto input = inputType.GetTensorTypeAndShapeInfo();
    const auto output = outputType.GetTensorTypeAndShapeInfo();
    const auto inShape = input.GetShape();
    const auto outShape = output.GetShape();
    if (inShape.size() != 4 || inShape[0] != 1 || inShape[1] != 3 ||
        inShape[2] <= 0 || inShape[3] <= 0 ||
        inShape[2] > std::numeric_limits<int>::max() ||
        inShape[3] > std::numeric_limits<int>::max())
        throw std::runtime_error("Expected fixed ZipDepth RGB input [1,3,H,W]");
    if (outShape != std::vector<int64_t>{1, 1, inShape[2], inShape[3]} ||
        input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("Expected float32 RGB input and [1,1,H,W] float32 depth output");

    width_ = static_cast<int>(inShape[3]);
    height_ = static_cast<int>(inShape[2]);
    rgb_.resize(input.GetElementCount());
    planar_.resize(rgb_.size());
    depth_.resize(output.GetElementCount());
    Ort::AllocatorWithDefaultOptions allocator;
    inputName_ = session_.GetInputNameAllocated(0, allocator).get();
    outputName_ = session_.GetOutputNameAllocated(0, allocator).get();
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    input_ = Ort::Value::CreateTensor<float>(
        memory, planar_.data(), planar_.size(), inShape.data(), inShape.size());
    output_ = Ort::Value::CreateTensor<float>(
        memory, depth_.data(), depth_.size(), outShape.data(), outShape.size());
}

void HtpDepth::run() {
    const size_t pixels = depth_.size();
    float* red = planar_.data();
    float* green = red + pixels;
    float* blue = green + pixels;
    for (size_t i = 0; i < pixels; ++i) {
        red[i] = rgb_[i * 3];
        green[i] = rgb_[i * 3 + 1];
        blue[i] = rgb_[i * 3 + 2];
    }
    const char* inputName = inputName_.c_str();
    const char* outputName = outputName_.c_str();
    session_.Run(Ort::RunOptions{nullptr}, &inputName, &input_, 1, &outputName, &output_, 1);
}
