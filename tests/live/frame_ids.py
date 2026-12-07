# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: 2026 FrameDepth contributors
"""Generate a 4K clip with a unique frame ID encoded into its pixels."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess


WIDTH, HEIGHT = 3840, 2160
BITS, CELL = 16, 64
STRIP_WIDTH = (BITS + 2) * CELL
STRIP_LEFT = (WIDTH - STRIP_WIDTH) // 2
STRIP_TOP = CELL
STRIP_BOTTOM = HEIGHT - 2 * CELL


def ffmpeg(*args):
    return ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *args]


def make_clip(path, fps, frames):
    # Black and white guard cells bracket a little-endian frame counter.
    # Draw at both edges of the picture so a torn read can be detected.
    bit = f"if(eq(X,0),16,if(eq(X,{BITS + 1}),235,16+219*gt(bitand(N,pow(2,X-1)),0)))"
    graph = (
        f"[1:v]format=yuv444p,geq=lum='{bit}':cb=128:cr=128,"
        f"scale={STRIP_WIDTH}:{CELL}:flags=neighbor,split[top][bottom];"
        f"[0:v][top]overlay={STRIP_LEFT}:{STRIP_TOP}[base];"
        f"[base][bottom]overlay={STRIP_LEFT}:{STRIP_BOTTOM}[video]"
    )
    subprocess.run(
        ffmpeg(
            "-n", "-filter_complex_threads", "2",
            "-f", "lavfi", "-i", f"testsrc2=size={WIDTH}x{HEIGHT}:rate={fps}",
            "-f", "lavfi", "-i", f"nullsrc=size={BITS + 2}x2:rate={fps}",
            "-filter_complex", graph, "-map", "[video]", "-frames:v", str(frames),
            "-c:v", "libx264", "-threads:v", "4", "-preset", "ultrafast",
            "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ),
        check=True,
    )


def unpack_strip(cells):
    black, *data, white = cells
    if black > 60 or white < 195:
        return None
    threshold = (black + white) / 2
    if any(abs(value - threshold) < 40 for value in data):
        return None
    return sum((value > threshold) << index for index, value in enumerate(data))


def read_ids(path, decoder=None):
    """Read the two strips from a video or a FrameDepth RGB picture dump."""
    # Crop by normalized coordinates so the same reader handles a window-sized
    # copy of the full video rectangle. Average the middle half of each strip.
    def strip_at(y):
        return (
            f"crop=w=iw*{STRIP_WIDTH}/{WIDTH}:h=ih*{CELL // 2}/{HEIGHT}:"
            f"x=iw*{STRIP_LEFT}/{WIDTH}:y=ih*{y + CELL // 4}/{HEIGHT},"
            f"scale={BITS + 2}:1:flags=area,format=gray"
        )

    graph = (
        f"[0:v]split[a][b];[a]{strip_at(STRIP_TOP)}[top];"
        f"[b]{strip_at(STRIP_BOTTOM)}[bottom];"
        "[top][bottom]vstack[ids]"
    )
    decoder_args = ["-c:v", decoder] if decoder else []
    command = ffmpeg(
        "-filter_complex_threads", "1", *decoder_args, "-i", str(path), "-filter_complex", graph,
        "-map", "[ids]", "-an", "-c:v", "rawvideo", "-threads:v", "1",
        "-vsync", "0", "-f", "rawvideo", "pipe:1",
    )
    width = BITS + 2
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        while payload := process.stdout.read(2 * width):
            if len(payload) != 2 * width:
                raise RuntimeError(f"Incomplete marker output for {path}")
            yield unpack_strip(payload[:width]), unpack_strip(payload[width:])
        if process.wait() != 0:
            raise RuntimeError(f"FFmpeg could not decode {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("make", help="Generate an H.264 3840×2160 MP4.")
    make.add_argument("clip", type=Path)
    make.add_argument("--fps", type=Fraction, default=Fraction(24))
    make.add_argument("--frames", type=int, default=240)
    check = commands.add_parser("check", help="Verify every clip marker in order.")
    check.add_argument("clip", type=Path)
    check.add_argument("--frames", type=int, required=True)
    check.add_argument("--decoder", help="Require a particular FFmpeg decoder.")
    inspect = commands.add_parser("inspect", help="Recover frame IDs from picture dumps.")
    inspect.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "make":
        if not 0 < args.fps <= 120 or not 1 <= args.frames <= 2**BITS:
            parser.error("Use a frame rate in (0, 120] and 1 to 65536 frames.")
        make_clip(args.clip, args.fps, args.frames)
    elif args.command == "check":
        pairs = list(read_ids(args.clip, args.decoder))
        if len(pairs) != args.frames or any(pair != (i, i) for i, pair in enumerate(pairs)):
            parser.exit(1, f"Failed marker sequence check for {args.clip}\n")
        print(f"Verified {len(pairs)} frames in {args.clip}")
    else:
        files = sorted(args.folder.glob("*_src.ppm"))
        if not files:
            parser.error(f"No FrameDepth *_src.ppm dumps under {args.folder}")
        for path in files:
            (top, bottom), = read_ids(path)
            info_path = path.with_name(path.name.removesuffix("_src.ppm") + "_info.json")
            result = {"file": path.name, "top": top, "bottom": bottom}
            if info_path.is_file():
                info = json.loads(info_path.read_text(encoding="utf-8"))
                for key in ("captureNs", "depthCaptureNs", "matchedJob"):
                    if key in info:
                        result[key] = info[key]
            print(json.dumps(result))


if __name__ == "__main__":
    main()
