#!/usr/bin/env bash
# Run ZipDepth on the Steam Frame Hexagon v75 NPU via FrameNPU direct dispatch.
# Usage on the headset (requires sudo for /dev/mem HMX power control):
#   sudo bash /tmp/zd-runtime/run_on_frame.sh bench 384x224
#   sudo bash /tmp/zd-runtime/run_on_frame.sh bench 512x288
#   sudo bash /tmp/zd-runtime/run_on_frame.sh serve 512x288
set -euo pipefail

MODE="${1:-bench}"
RES="${2:-512x288}"
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"
PY="${FD_NPU_PYTHON:-/home/.steamos/offload/var/lib/ft-npud/python/bin/python3}"
LOADER="${FD_NPU_LOADER:-$DIR/teacher_link_loader.fjob}"
FRAMENPU="${FD_FRAMENPU:-$ROOT/build-deps/framenpu}"
# Permit the existing Frametop research installation as a fallback, while
# normal source installs use scripts/fetch-npu-deps.sh and the pinned loader.
if [[ ! -d "$FRAMENPU/src/framenpu" ]]; then
    FRAMENPU="/home/.steamos/offload/var/lib/ft-npud/app/framenpu"
fi
if [[ ! -f "$LOADER" ]]; then
    LOADER="/home/.steamos/offload/var/lib/ft-npud/app/spikes/hmx/link/teacher_link_loader.fjob"
fi

if [[ -f "$DIR/zipdepth_${RES}.zdi8" && -f "$DIR/zipdepth_i8_link.bin" ]]; then
    MODEL="$DIR/zipdepth_${RES}.zdi8"
    IMAGE="$DIR/zipdepth_i8_link.bin"
else
    MODEL="$DIR/zipdepth_${RES}.zdnpu"
    IMAGE="$DIR/zipdepth_link.bin"
fi

FT_WAS_ACTIVE=0
if systemctl is-active --quiet ft-npud.service; then
    FT_WAS_ACTIVE=1
    echo "[run_on_frame] Stopping ft-npud.service to acquire NPU lease..."
    systemctl stop ft-npud.service
fi

cleanup() {
    if [[ "$FT_WAS_ACTIVE" == "1" ]]; then
        echo "[run_on_frame] Restoring ft-npud.service..."
        systemctl start ft-npud.service || true
    fi
}
trap cleanup EXIT

if [[ "$MODE" == "bench" ]]; then
    "$PY" -I -B "$DIR/framedepth_npud.py" \
        --model "$MODEL" \
        --image "$IMAGE" \
        --loader "$LOADER" \
        --framenpu "$FRAMENPU" \
        --ref-rgb "$DIR/ref_rgb_${RES}.npy" \
        --ref-depth "$DIR/ref_onnx_${RES}.npy" \
        --cpus 7 \
        --bench 20 \
        --profile-ops
elif [[ "$MODE" == "serve" ]]; then
    "$PY" -I -B "$DIR/framedepth_npud.py" \
        --model "$MODEL" \
        --image "$IMAGE" \
        --loader "$LOADER" \
        --framenpu "$FRAMENPU" \
        --cpus 7 \
        --serve \
        --sock /run/framedepth-npud/depth.sock \
        --uid 1000
else
    echo "Unknown mode: $MODE (expected bench or serve)" >&2
    exit 1
fi
