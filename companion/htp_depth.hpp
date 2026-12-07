// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 FrameDepth contributors
#pragma once

#include <onnxruntime_cxx_api.h>

#include <string>
#include <vector>

class HtpDepth {
public:
    explicit HtpDepth(const char* model);

    int width() const { return width_; }
    int height() const { return height_; }
    float* input() { return rgb_.data(); }
    const float* output() const { return depth_.data(); }
    void run();

private:
    Ort::Session session_{nullptr};
    std::string inputName_, outputName_;
    int width_ = 0, height_ = 0;
    std::vector<float> rgb_, planar_, depth_;
    Ort::Value input_{nullptr}, output_{nullptr};
};
