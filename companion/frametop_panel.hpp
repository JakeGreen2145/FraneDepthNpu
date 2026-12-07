// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 FrameDepth contributors
#pragma once

#include <X11/Xlib.h>
#include <vector>

struct Rect { int x = 0, y = 0, w = 0, h = 0; bool visible = false; };

struct FrametopPanel {
    int number = 0;
    Rect window;  // Browser origin relative to the panel, with the panel size.

    bool operator==(const FrametopPanel& other) const;
};

// Use the launcher-provided display identity, since unrelated nested KWin
// sessions can also have an output named WL-0.
bool isFrametopDisplay(const char* display);

class FrametopDesktop {
public:
    bool attach(Display* display, Window browser);
    bool attached() const { return display_ != nullptr; }
    FrametopPanel panelFor(const Rect& video);

private:
    void readMonitors();
    void readWindow();
    void readFocus();

    Display* display_ = nullptr;
    Window root_ = 0, browser_ = 0, focused_ = 0;
    Atom activeWindow_ = None;
    int randrEvent_ = 0;
    Rect browserRect_;
    std::vector<FrametopPanel> monitors_;
};
