#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: 2026 FrameDepth contributors
# Fetch the exact FrameNPU source and standalone Python+NumPy runtime used by
# the ZipDepth NPU daemon. Releases include the resulting files; installing or
# running a release needs no network, pip, or Frametop NPU installation.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || {
    echo 'The NPU runtime is built for the ARM64 Steam Frame; fetch it on the headset.' >&2
    exit 1
}

FRAMENPU_URL=https://github.com/NatTheDyke/framenpu-cdsp.git
FRAMENPU_REV=bf54e6fdd31eba8b327c58cb1e95ceabc735cdd2
LOADER_SHA256=ea590301e5532176efd8d1bcc6b831a37a02a850658e2b5607805f4d56246586

PYTHON_ARCHIVE=cpython-3.12.16+20261208-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz
PYTHON_URL="https://github.com/astral-sh/python-build-standalone/releases/download/20261208/cpython-3.12.16%2B20261208-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz"
PYTHON_SHA256=ea457787dd6b1e2eb9eb942b7a81a61a2e55c69b61cc0e7f66a36402235ba720
NUMPY_WHEEL=numpy-2.5.5-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl
NUMPY_URL="https://files.pythonhosted.org/packages/c2/22/82184e9a5b50a4a298e9f8fe0bd8cfc483672dbfea8a3b57c78e2376b139/$NUMPY_WHEEL"
NUMPY_SHA256=a0750f2156d53446caca85663d0b65d67214e1664b9050454a731ea1418d176a

fetch() { # url file sha256
    local dest="build-deps/downloads/$2"
    if [[ ! -f $dest ]]; then
        curl --fail --location --silent --show-error --output "$dest.part" "$1" || {
            rm -f -- "$dest.part"
            exit 1
        }
        mv "$dest.part" "$dest"
    fi
    printf '%s  %s\n' "$3" "$dest" | sha256sum --check --quiet || {
        echo "$dest: wrong checksum, removed" >&2
        rm -f -- "$dest"
        exit 1
    }
}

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

mkdir -p build-deps/downloads
fetch "$PYTHON_URL" "$PYTHON_ARCHIVE" "$PYTHON_SHA256"
fetch "$NUMPY_URL" "$NUMPY_WHEEL" "$NUMPY_SHA256"

runtime=build-deps/npu-python
tmp=build-deps/.npu-python.tmp
trap 'rm -rf -- "$tmp"' EXIT
rm -rf -- "$tmp"
mkdir -p "$tmp"
tar -xzf "build-deps/downloads/$PYTHON_ARCHIVE" -C "$tmp"
unzip -q "build-deps/downloads/$NUMPY_WHEEL" -d "$tmp/python/lib/python3.12/site-packages"
printf '%s\n' 'CPython 3.12.16+20261208; NumPy 2.5.5; fetched and verified by scripts/fetch-npu-deps.sh' \
    > "$tmp/python/.framedepth-npu-runtime"
rm -rf -- "$runtime"
mv "$tmp/python" "$runtime"
"$runtime/bin/python3" -I -B -c 'import sys, numpy; assert sys.version_info[:2] == (3, 12); assert numpy.__version__ == "2.5.5"; import ctypes; print("Standalone runtime:", sys.version.split()[0], "NumPy", numpy.__version__)'

echo "Fetched: FrameNPU $FRAMENPU_REV; CPython 3.12.16; NumPy 2.5.5; verified the pinned linked-image loader"
