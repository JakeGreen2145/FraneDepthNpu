#!/usr/bin/env python3
"""Register 3D Video for a Steam account with an existing shortcuts.vdf."""

import argparse
import os
from pathlib import Path
import stat
import struct
import tempfile
import zlib


def read_object(data, start):
    fields = {}
    pos = start
    while pos < len(data):
        kind = data[pos]
        pos += 1
        if kind == 8:
            return fields, pos
        end = data.index(b'\0', pos)
        key = data[pos:end]
        pos = end + 1
        if kind == 0:
            value, pos = read_object(data, pos)
        elif kind == 1:
            end = data.index(b'\0', pos)
            value = data[pos:end]
            pos = end + 1
        elif kind == 2:
            value, = struct.unpack_from('<I', data, pos)
            pos += 4
        else:
            raise ValueError(f'Unsupported shortcut field type {kind}')
        fields[key] = value
    raise ValueError('Unterminated shortcut object')


def add_shortcut(path, launcher):
    data = path.read_bytes()
    header = b'\0shortcuts\0'
    if not data.startswith(header):
        raise ValueError('Expected a binary Steam shortcuts file')
    entries, end = read_object(data, len(header))
    if data[end:] != b'\x08':
        raise ValueError('Unexpected shortcut file footer')

    name = b'3D Video'
    target = os.fsencode(f'"{launcher}"')
    for entry in entries.values():
        if entry.get(b'Exe', b'').strip(b'"') == target.strip(b'"'):
            return entry[b'appid']
    app_id = zlib.crc32(target + name) | 0x80000000
    if any(entry.get(b'appid') == app_id for entry in entries.values()):
        raise ValueError('Steam shortcut ID already in use')
    index = str(max((int(key) for key in entries), default=-1) + 1).encode()
    record = bytearray(b'\0' + index + b'\0')
    record.extend(b'\x02appid\0' + struct.pack('<I', app_id))
    for key, value in (
        (b'AppName', name), (b'Exe', target),
        (b'StartDir', os.fsencode(f'"{launcher.parent}"')),
        (b'icon', b''), (b'ShortcutPath', b''), (b'LaunchOptions', b''),
    ):
        record.extend(b'\x01' + key + b'\0' + value + b'\0')
    for key, value in ((b'IsHidden', 0), (b'AllowDesktopConfig', 1), (b'AllowOverlay', 1)):
        record.extend(b'\x02' + key + b'\0' + struct.pack('<I', value))
    record.extend(b'\0tags\0\x08\x08')

    backup = path.with_name('shortcuts.vdf.before-3d-video')
    if not backup.exists():
        with backup.open('xb') as original:
            original.write(data)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write(data[:end - 1] + record + data[end - 1:])
            out.flush()
            os.fchmod(out.fileno(), stat.S_IMODE(path.stat().st_mode))
            if path.read_bytes() != data:
                raise RuntimeError('Steam updated shortcuts during registration. Try again.')
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return app_id


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shortcuts', type=Path)
    parser.add_argument('launcher', type=Path)
    args = parser.parse_args()
    print((add_shortcut(args.shortcuts, args.launcher.resolve(strict=True)) << 32) | 0x02000000)
