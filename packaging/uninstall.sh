#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: 2026 FrameDepth contributors
# Remove framedepth-companion and the extension files. Remove the extension
# from Chrome yourself in chrome://extensions (its settings live in Chrome).
set -euo pipefail
dest="$HOME/.local/share/framedepth"
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
ext="$HOME/Downloads/framedepth-extension"
systemctl --user disable --now framedepth-companion.service framedepth-companion-npu.service 2>/dev/null || true
rm -f -- "$unit_dir/framedepth-companion.service" "$unit_dir/framedepth-companion-npu.service"
rm -f -- "${XDG_DATA_HOME:-$HOME/.local/share}/applications/org.framedepth.Video3D.desktop"
systemctl --user daemon-reload 2>/dev/null || true
for d in "$dest" "$ext"; do
  if [[ -e $d ]]; then
    [[ -f $d/.framedepth-install ]] || { echo "$d was not installed by install.sh; leaving it." >&2; continue; }
    rm -rf -- "$d"
  fi
done
echo 'Removed FrameDepth. Remove "FrameDepth" in chrome://extensions as well.'
if systemctl list-unit-files framedepth-npud.service --no-legend 2>/dev/null | grep -q '^framedepth-npud.service'; then
  echo 'The privileged NPU service is separate. To remove its boot registration and restore NPU hand tracking, run:'
  echo '  sudo systemctl disable --now framedepth-npud.service && sudo systemctl start ft-npud.service'
fi
# A Steam shortcut that starts Chrome through the launcher removed above no
# longer starts at all
if grep -qsF "$dest/steam-chrome/" "$HOME"/.local/share/Steam/userdata/*/config/shortcuts.vdf; then
  echo 'Chrome in your Steam library still starts through the FrameDepth launcher, which is gone now:'
  echo 'in its Properties -> Shortcut, set the target back to "/usr/bin/flatpak" and take'
  echo '"/usr/bin/flatpak" out of the start of the launch options (README: Chrome from Steam'"'"'s library).'
fi
