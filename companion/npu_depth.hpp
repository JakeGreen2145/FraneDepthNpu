// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 FrameDepth contributors
#pragma once

#include <cstddef>
#include <cstdint>

class NpuDepth {
public:
    explicit NpuDepth(const char* sockPath);
    ~NpuDepth();

    NpuDepth(const NpuDepth&) = delete;
    NpuDepth& operator=(const NpuDepth&) = delete;

    int width() const { return width_; }
    int height() const { return height_; }
    float* input() { return rgb_; }
    const float* output() const { return depth_; }
    void run();

private:
    int sock_ = -1;
    int memfd_ = -1;
    void* shm_ = nullptr;
    size_t shmSize_ = 0;
    int width_ = 0;
    int height_ = 0;
    float* rgb_ = nullptr;
    const float* depth_ = nullptr;
};
