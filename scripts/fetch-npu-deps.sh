#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: 2026 FrameDepth contributors
# Fetch the exact FrameNPU source revision used by the ZipDepth NPU daemon.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

FRAMENPU_URL=https://github.com/NatTheDyke/framenpu-cdsp.git
FRAMENPU_REV=bf54e6fdd31eba8b327c58cb1e95ceabc735cdd2
LOADER_SHA256=ea590301e5532176efd8d1bcc6b831a37a02a850658e2b5607805f4d56246586

# This runtime predates the framenpu_cdsp plugin rename and imports both the
# library and its hardware-support modules. Keep the full source checkout,
# rather than installing the newer, incompatible plugin API from PyPI.
np=build-deps/framenpu
if [[ ! -d $np/.git ]]; then
  { git -c core.hooksPath=/dev/null init -q "$np" &&
    git -C "$np" -c core.hooksPath=/dev/null fetch -q --depth 1 "$FRAMENPU_URL" "$FRAMENPU_REV" &&
    git -C "$np" -c core.hooksPath=/dev/null checkout -q --detach FETCH_HEAD; } || { rm -rf -- "$np"; exit 1; }
fi
[[ $(git -C "$np" rev-parse HEAD) == "$FRAMENPU_REV" ]] || { echo "framenpu: not at $FRAMENPU_REV" >&2; exit 1; }
printf '%s  %s\n' "$LOADER_SHA256" npu-runtime/teacher_link_loader.fjob | sha256sum --check --quiet

echo "Fetched: FrameNPU $FRAMENPU_REV; verified the pinned linked-image loader"
