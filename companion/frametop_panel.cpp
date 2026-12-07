// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 FrameDepth contributors
#include "frametop_panel.hpp"

#include <X11/Xatom.h>
#include <X11/extensions/Xrandr.h>
#include <charconv>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <string_view>

namespace {
bool endsWith(std::string_view value, std::string_view suffix) {
    return value.size() >= suffix.size() && value.substr(value.size() - suffix.size()) == suffix;
}

std::string_view server(std::string_view display) {
    const auto colon = display.rfind(':');
    return colon == std::string_view::npos ? display : display.substr(0, display.find('.', colon));
}

int panelNumber(std::string_view output) {
    if (output.substr(0, 3) != "WL-") return 0;
    int index = -1;
    const char* end = output.data() + output.size();
    const auto parsed = std::from_chars(output.data() + 3, end, index);
    return parsed.ec == std::errc{} && parsed.ptr == end && index >= 0 &&
           index < std::numeric_limits<int>::max() ? index + 1 : 0;
}
}

bool isFrametopDisplay(const char* display) {
    const char* configured = std::getenv("FD_FRAMETOP_DISPLAY");
    if (!configured || !*configured) {
        const char* runtime = std::getenv("XDG_RUNTIME_DIR");
        const char* auth = std::getenv("XAUTHORITY");
        const std::string_view authPath = auth ? auth : "";
        const auto slash = authPath.rfind('/');
        if (!(runtime && endsWith(runtime, "/frametop")) &&
            !(slash != std::string_view::npos && endsWith(authPath.substr(0, slash), "/frametop")))
            return false;
        configured = std::getenv("DISPLAY");
    }
    return display && configured && *configured && server(display) == server(configured);
}

bool FrametopPanel::operator==(const FrametopPanel& other) const {
    return number == other.number && window.x == other.window.x && window.y == other.window.y &&
           window.w == other.window.w && window.h == other.window.h;
}

bool FrametopDesktop::attach(Display* display, Window browser) {
    int error, major, minor;
    if (!XRRQueryExtension(display, &randrEvent_, &error) ||
        !XRRQueryVersion(display, &major, &minor) || (major == 1 && minor < 5))
        return false;
    XWindowAttributes attrs{};
    if (!XGetWindowAttributes(display, browser, &attrs)) return false;
    display_ = display;
    root_ = attrs.root;
    browser_ = browser;
    activeWindow_ = XInternAtom(display_, "_NET_ACTIVE_WINDOW", False);
    XSelectInput(display_, root_, PropertyChangeMask);
    XSelectInput(display_, browser_, StructureNotifyMask);
    XRRSelectInput(display_, root_, RRScreenChangeNotifyMask | RROutputChangeNotifyMask | RRCrtcChangeNotifyMask);
    readMonitors();
    readWindow();
    readFocus();
    return true;
}

void FrametopDesktop::readMonitors() {
    monitors_.clear();
    int count = 0;
    XRRMonitorInfo* monitors = XRRGetMonitors(display_, root_, True, &count);
    for (int i = 0; monitors && i < count; ++i) {
        const XRRMonitorInfo& monitor = monitors[i];
        char* name = XGetAtomName(display_, monitor.name);
        const int number = name ? panelNumber(name) : 0;
        if (name) XFree(name);
        if (number && monitor.width > 0 && monitor.height > 0)
            monitors_.push_back({number, {monitor.x, monitor.y, monitor.width, monitor.height}});
    }
    if (monitors) XRRFreeMonitors(monitors);
}

void FrametopDesktop::readWindow() {
    XWindowAttributes attrs{};
    int x, y;
    Window child;
    if (XGetWindowAttributes(display_, browser_, &attrs) && attrs.map_state == IsViewable &&
        XTranslateCoordinates(display_, browser_, root_, 0, 0, &x, &y, &child))
        browserRect_ = {x, y, attrs.width, attrs.height, true};
    else browserRect_ = {};
}

void FrametopDesktop::readFocus() {
    Atom type;
    int format;
    unsigned long count, remaining;
    unsigned char* property = nullptr;
    focused_ = 0;
    if (XGetWindowProperty(display_, root_, activeWindow_, 0, 1, False, XA_WINDOW,
                           &type, &format, &count, &remaining, &property) == Success &&
        type == XA_WINDOW && format == 32 && count == 1 && property)
        focused_ = *reinterpret_cast<Window*>(property);
    if (property) XFree(property);
}

FrametopPanel FrametopDesktop::panelFor(const Rect& video) {
    if (!display_) return {};
    bool newMonitors = false, newWindow = false, newFocus = false;
    while (XPending(display_)) {
        XEvent event{};
        XNextEvent(display_, &event);
        if (event.type == randrEvent_ + RRScreenChangeNotify || event.type == randrEvent_ + RRNotify)
            newMonitors = newWindow = true;
        else if (event.type == PropertyNotify && event.xproperty.atom == activeWindow_)
            newFocus = true;
        else if (event.type == ConfigureNotify || event.type == ReparentNotify ||
                 event.type == MapNotify || event.type == UnmapNotify || event.type == DestroyNotify)
            newWindow = true;
    }
    if (newMonitors) readMonitors();
    if (newWindow) readWindow();
    if (newFocus) readFocus();
    if (focused_ != browser_ || !browserRect_.visible || !video.visible ||
        video.x < 0 || video.y < 0 || video.w <= 0 || video.h <= 0 ||
        int64_t(video.x) + video.w > browserRect_.w ||
        int64_t(video.y) + video.h > browserRect_.h)
        return {};

    for (const auto& monitor : monitors_) {
        const auto& bounds = monitor.window;
        const int x = browserRect_.x - bounds.x, y = browserRect_.y - bounds.y;
        if (int64_t(x) + video.x >= 0 && int64_t(y) + video.y >= 0 &&
            int64_t(x) + video.x + video.w <= bounds.w &&
            int64_t(y) + video.y + video.h <= bounds.h)
            return {monitor.number, {x, y, bounds.w, bounds.h}};
    }
    return {};
}
