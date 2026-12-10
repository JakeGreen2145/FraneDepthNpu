#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: 2026 FrameDepth contributors
# One-time privileged install of the native NPU daemon on a supported Steam
# Frame. The ordinary FrameDepth app remains a per-user installation.
set -euo pipefail

(( EUID == 0 )) || { echo 'Run with sudo: sudo bash npu-runtime/install_on_frame.sh' >&2; exit 1; }
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/.." && pwd)
dest=/home/.steamos/offload/var/lib/framedepth-npud
unit=/etc/systemd/system/framedepth-npud.service
python_root="$root/build-deps/npu-python"
python="$python_root/bin/python3"
framenpu="$root/build-deps/framenpu"
loader_sha256=ea590301e5532176efd8d1bcc6b831a37a02a850658e2b5607805f4d56246586
files=(framedepth_npud.py zipdepth_plan.py zipdepth_i8_plan.py stage_host.so
       zipdepth_512x288.zdi8 zipdepth_i8_link.bin teacher_link_loader.fjob
       framedepth-npud.service)

for file in "${files[@]}"; do
    [[ -f $src/$file ]] || { echo "Missing NPU runtime file: $src/$file" >&2; exit 1; }
done
[[ -x $python ]] || {
    echo "Missing the bundled Python runtime: $python_root" >&2
    echo 'Run bash scripts/fetch-npu-deps.sh, or install a release containing the NPU dependencies.' >&2
    exit 1
}
[[ -d $framenpu/src/framenpu && -d $framenpu/tests && -d $framenpu/tools ]] || {
    echo 'Missing the bundled FrameNPU checkout; run bash scripts/fetch-npu-deps.sh first.' >&2; exit 1;
}
printf '%s  %s\n' "$loader_sha256" "$src/teacher_link_loader.fjob" | sha256sum --check --quiet
if [[ -e $dest && ! -f $dest/.framedepth-npu-install ]]; then
    echo "$dest exists but was not installed by this script; refusing to replace it." >&2
    exit 1
fi

# The service runs as root. Never execute the user's source checkout in place:
# copy everything it loads and make the installed tree root-owned/read-only.
# Stop an earlier copy before replacing its mapped stage_host.so or sources.
systemctl stop framedepth-npud.service 2>/dev/null || true
install -d -o root -g root -m 755 "$(dirname "$dest")" "$dest"
for file in "${files[@]}"; do
    install -o root -g root -m 644 "$src/$file" "$dest/$file"
done
install -d -o root -g root -m 755 "$dest/framenpu"
rm -rf -- "$dest/framenpu/src" "$dest/framenpu/tests" "$dest/framenpu/tools"
cp -r -- "$framenpu/src" "$framenpu/tests" "$framenpu/tools" "$dest/framenpu/"
find "$dest/framenpu" -type d -name __pycache__ -prune -exec rm -rf -- {} +
chown -R root:root "$dest/framenpu"
chmod -R u=rwX,go=rX "$dest/framenpu"
# Dereference the standalone build's internal symlinks too: the installed tree
# must not be able to escape to a user or OS installation through a link.
rm -rf -- "$dest/python"
cp -rL -- "$python_root" "$dest/python"
find "$dest/python" -type d -name __pycache__ -prune -exec rm -rf -- {} +
chown -R root:root "$dest/python"
chmod -R u=rwX,go=rX "$dest/python"
"$dest/python/bin/python3" -I -B -c 'import sys, numpy, ctypes; assert sys.version_info[:2] == (3, 12); assert numpy.__version__ == "2.5.5"'
printf '%s\n' framedepth-npu-install-v2 > "$dest/.framedepth-npu-install"
chown root:root "$dest/.framedepth-npu-install"
chmod 644 "$dest/.framedepth-npu-install"
if find "$dest" -xdev \( ! -user root -o -perm /022 -o -type l \) -print -quit | grep -q .; then
    echo 'Refusing to start: the installed NPU tree is not root-owned/read-only.' >&2
    exit 1
fi
install -o root -g root -m 644 "$src/framedepth-npud.service" "$unit"
systemctl daemon-reload
systemctl enable framedepth-npud.service
rm -f -- /run/framedepth-npud/depth.sock
if ! systemctl restart framedepth-npud.service; then
    systemctl disable --now framedepth-npud.service 2>/dev/null || true
    systemctl start ft-npud.service 2>/dev/null || true
    journalctl -u framedepth-npud.service -n 30 --no-pager >&2 || true
    exit 1
fi

ready=0
for ((i = 0; i < 60; i++)); do
    if systemctl is-active --quiet framedepth-npud.service && [[ -S /run/framedepth-npud/depth.sock ]]; then
        ready=1
        break
    fi
    systemctl is-active --quiet framedepth-npud.service || break
    sleep 0.5
done
if (( ! ready )); then
    echo 'The NPU daemon did not create its depth socket; restoring NPU hand tracking.' >&2
    systemctl disable --now framedepth-npud.service 2>/dev/null || true
    systemctl start ft-npud.service 2>/dev/null || true
    journalctl -u framedepth-npud.service -n 40 --no-pager >&2 || true
    exit 1
fi

echo 'FrameDepth NPU depth is enabled and will start at boot.'
echo 'NPU hand tracking is stopped while this service owns the NPU.'
systemctl --no-pager --full status framedepth-npud.service | sed -n '1,12p'
