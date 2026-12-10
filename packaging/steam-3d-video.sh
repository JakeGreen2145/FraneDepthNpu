#!/usr/bin/env bash
set -euo pipefail

extension="$HOME/Downloads/framedepth-extension"
app=org.chromium.Chromium
url=chrome-extension://$(python3 - "$extension/manifest.json" <<'PY'
import base64
import hashlib
import json
import sys

with open(sys.argv[1], encoding='utf-8') as manifest:
    key = base64.b64decode(json.load(manifest)['key'])
print(hashlib.sha256(key).hexdigest()[:32].translate(str.maketrans('0123456789abcdef', 'abcdefghijklmnop')))
PY
)/control.html?first-run

systemctl --user start framedepth-companion.service framedepth-companion-npu.service
browser=(flatpak run --filesystem="$extension:ro" "$app"
    --no-first-run --no-default-browser-check --disable-background-mode
    --load-extension="$extension")
if flatpak ps --columns=application | grep -Fxq "$app"; then
    exec "${browser[@]}" --new-window "$url"
fi
# Chromium can navigate to a command-line URL before the unpacked extension
# registers on a cold start. Open a browser window and give registration time
# before opening settings (four seconds was not always enough on this headset).
"${browser[@]}" --new-window about:blank &
child=$!
trap 'kill "$child" 2>/dev/null || true' TERM INT
sleep 8
if ! kill -0 "$child" 2>/dev/null; then
    wait "$child"
    exec "${browser[@]}" --new-window "$url"
fi
"${browser[@]}" "$url"
wait "$child"
