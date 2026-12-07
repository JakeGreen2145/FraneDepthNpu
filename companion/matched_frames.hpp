// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 FrameDepth contributors
#pragma once

#include "frametop_panel.hpp"
#include "gpu_warp.hpp"

#include <array>
#include <cstdint>

// Each occupied slot owns the corresponding GL snapshot. A slot can hold a
// capture waiting for inference, a submitted job, or the last matched picture.
class MatchedFrames {
public:
    struct Capture { int64_t at = 0; Rect rect; uint64_t job = 0; };
    Capture& operator[](int slot) { return slots_[slot]; }
    const Capture& operator[](int slot) const { return slots_[slot]; }

    int freeSlot() const {
        for (int i = 0; i < GpuWarp::kSnapshots; ++i)
            if (!slots_[i].at) return i;
        return -1;
    }
    int pending() const {
        int oldest = -1;
        for (int i = 0; i < GpuWarp::kSnapshots; ++i) {
            const auto& frame = slots_[i];
            if (frame.at && !frame.job && (oldest < 0 || frame.at < slots_[oldest].at))
                oldest = i;
        }
        return oldest;
    }
    int accept(uint64_t job, int64_t captureNs) {
        if (current_ >= 0 && captureNs <= slots_[current_].at) return -1;
        for (int i = 0; i < GpuWarp::kSnapshots; ++i) {
            if (i == current_ || !job || slots_[i].job != job || slots_[i].at != captureNs)
                continue;
            if (current_ >= 0) slots_[current_] = {};
            current_ = i;
            return i;
        }
        return -1;
    }
    bool abandon(uint64_t job) {
        for (int i = 0; i < GpuWarp::kSnapshots; ++i) {
            if (i != current_ && job && slots_[i].job == job) {
                slots_[i] = {};
                return true;
            }
        }
        return false;
    }
    int current() const { return current_; }
    bool empty() const {
        for (const auto& frame : slots_) if (frame.at) return false;
        return true;
    }
    void clear() { slots_ = {}; current_ = -1; }

private:
    std::array<Capture, GpuWarp::kSnapshots> slots_{};
    int current_ = -1;
};
