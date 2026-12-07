"""Build zipdepth_link.bin for Hexagon v75 (20 KiB reservation at 0x1ff0000).

Run on the Steam Frame (or any host with Hexagon-capable clang + ld.lld).
Extracts the .payload section directly from the ELF (no llvm-objcopy needed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

BUILD_FLAGS = [
    "--target=hexagon",
    "-mcpu=hexagonv75",
    "-mhvx",
    "-mhvx-length=128b",
    "-Os",
    "-ffreestanding",
    "-fno-builtin",
    "-fno-stack-protector",
    "-fno-unwind-tables",
    "-fno-asynchronous-unwind-tables",
    "-ffp-contract=off",
    "-fno-jump-tables",
    "-fomit-frame-pointer",
    "-mllvm",
    "-spill-func-threshold=100",
    "-mllvm",
    "-spill-func-threshold-Os=100",
    "-G0",
    "-Wall",
    "-Wextra",
    "-Wno-unused-parameter",
]


def extract_section(elf_bytes: bytes, section_name: str) -> bytes:
    """Pure-Python ELF32 LE section extractor (replaces llvm-objcopy)."""
    if elf_bytes[:4] != b"\x7fELF" or elf_bytes[4] != 1 or elf_bytes[5] != 1:
        raise ValueError("Expected ELF32 little-endian Hexagon binary")
    e_shoff = struct.unpack_from("<I", elf_bytes, 32)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", elf_bytes, 46)
    shstr_off = struct.unpack_from("<I", elf_bytes, e_shoff + e_shstrndx * e_shentsize + 16)[0]
    shstr_sz = struct.unpack_from("<I", elf_bytes, e_shoff + e_shstrndx * e_shentsize + 20)[0]
    shstr = elf_bytes[shstr_off : shstr_off + shstr_sz]

    for i in range(e_shnum):
        hdr = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from("<6I", elf_bytes, hdr)
        end = shstr.index(b"\x00", sh_name)
        name = shstr[sh_name:end].decode("ascii", errors="replace")
        if name == section_name:
            return elf_bytes[sh_offset : sh_offset + sh_size]
    raise KeyError(f"Section {section_name!r} not found in ELF")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--ld", type=Path, required=True)
    ap.add_argument("--sdk-include", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    asm = args.out.with_suffix(".s")
    obj = args.out.with_suffix(".o")
    elf = args.out.with_suffix(".elf")

    subprocess.run(
        ["clang", *BUILD_FLAGS, "-I", str(args.sdk_include), "-S", str(args.src), "-o", str(asm)],
        check=True,
    )
    asm_text = asm.read_text()
    spills = [ln.strip() for ln in asm_text.splitlines() if "vmem" in ln and "r29" in ln]
    if spills:
        raise SystemExit(f"Unsafe HVX vector stack spill(s) detected ({len(spills)}): {spills[:5]}")
    subprocess.run(
        ["clang", *BUILD_FLAGS, "-I", str(args.sdk_include), "-c", str(args.src), "-o", str(obj)],
        check=True,
    )
    subprocess.run(
        ["ld.lld", "-T", str(args.ld), str(obj), "-o", str(elf)],
        check=True,
    )
    elf_bytes = elf.read_bytes()
    e_entry = struct.unpack_from("<I", elf_bytes, 24)[0]
    if e_entry != 0xF1FF0000:
        raise SystemExit(f"Entry point must be 0xf1ff0000, got {e_entry:#x}")
    payload = extract_section(elf_bytes, ".payload")
    if len(payload) > 0x4F80:
        raise SystemExit(f"Payload too large: {len(payload)} > {0x4F80} bytes")
    abs_hits = [
        i for i in range(0, len(payload) - 3, 4)
        if (struct.unpack_from("<I", payload, i)[0] & 0xFFFF0000) == 0xF1FF0000
    ]
    if abs_hits:
        raise SystemExit(f"Embedded absolute 0xf1ffxxxx addresses found at offsets {abs_hits[:8]}")
    args.out.write_bytes(payload)
    meta = {
        "format": "zipdepth-hexagon-v75-link-v1",
        "bytes": len(payload),
        "max_bytes": 0x4F80,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {args.out}: {len(payload)} / {0x4F80} bytes ({len(payload)*100/0x4F80:.1f}%), sha256={meta['sha256'][:16]}...")


if __name__ == "__main__":
    main()
