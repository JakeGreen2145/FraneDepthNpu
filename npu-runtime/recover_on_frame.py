#!/usr/bin/env python3
"""Restore abandoned HMX power state after an explicit DSP reset.

Run as root only after stopping both NPU daemons and restarting dsp_service.
The script refuses to touch power while either daemon is active, the stock DSP
operation gate is busy, or the HMX power sequencer is busy.
"""

import mmap
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
for candidate in (HERE / "framenpu", HERE.parent / "build-deps" / "framenpu"):
    if (candidate / "src/framenpu").is_dir():
        sys.path.insert(0, str(candidate / "src"))
        break
else:
    raise SystemExit("The bundled FrameNPU source is missing; reinstall the self-contained release.")

from framenpu import Device  # noqa: E402
from framenpu.power import HmxPower  # noqa: E402


def active(unit):
    return subprocess.run(["systemctl", "is-active", "--quiet", unit], check=False).returncode == 0


def main():
    if os.geteuid() != 0:
        raise SystemExit("Root is required. First stop framedepth-npud and restart dsp_service.")
    for unit in ("framedepth-npud.service", "ft-npud.service"):
        if active(unit):
            raise SystemExit(f"Refusing recovery while {unit} is active; stop it first.")
    if not active("dsp_service.service"):
        raise SystemExit("dsp_service must be running and freshly reset before HMX recovery.")

    with Device() as device:
        state = device.status()
    if state["control"] != [1, 0, 1] or state["callback"]:
        raise SystemExit(f"Refusing HMX recovery while the DSP is not idle: {state}")

    power = HmxPower()
    power.fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
    try:
        power.maps = [
            mmap.mmap(
                power.fd,
                4096,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
                offset=address,
            )
            for address in (0x32341000, 0x32348000, 0x323C0000)
        ]
        power.p, power.c, power.s = power.maps
        if power._r(power.s, 0x404) & 1:
            raise SystemExit("Refusing HMX recovery while the power sequencer is busy")

        # The exact inactive configuration HmxPower.start() requires and
        # close() restores after a normal session. The stock DSP is idle now.
        power.bp = {0: 0x100, 4: 0, 0x10: 0, 0x14: 0, 0x18: 1}
        power.bc = {0x180: 0x80000000, 0x184: 0, 0x1A0: 0x80000000, 0x200: 0x80000000}
        power.bs = {offset: 0 for offset in (0x464, 0x4BC, 0x4C0, *range(0x550, 0x680, 4))}
        power.changed = True
        power.triggered = True
        power.close()
    finally:
        # close() releases these on its normal path. On an exception, avoid
        # leaving writable host mappings open without masking the real error.
        if power.maps:
            power._unmap()
        elif power.fd is not None:
            os.close(power.fd)
            power.fd = None

    print("HMX power configuration restored to the validated inactive baseline")
    with Device() as device:
        print(device.status())


if __name__ == "__main__":
    main()
