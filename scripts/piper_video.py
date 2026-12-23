"""Export a PiPER recording to a synchronized, three-camera MP4 without robot access."""

import argparse
import json
import re
import statistics
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=32)
def font(size, bold=False):
    return ImageFont.truetype(f"DejaVuSans{'-Bold' if bold else ''}.ttf", size)


def wrap(text, size):
    lines = []
    for word in text.split():
        if lines and font(size).getlength(lines[-1] + " " + word) <= 912:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def render(folder, rows, work):
    start = rows[0]["capture_time_ns"]
    times = [(row["capture_time_ns"] - start) / 1e9 for row in rows]
    intervals = [b - a for a, b in zip(times, times[1:])]
    if any(t <= 0 for t in intervals):
        raise ValueError("Recording has non-monotonic input timestamps")
    intervals.append(statistics.median(intervals) if intervals else 2)
    manifest = ["ffconcat version 1.0"]
    accent = "#65e6cc"
    panel = Image.new("RGB", (960, 240), "#192938")
    for i, (r, t, dt) in enumerate(zip(rows, times, intervals, strict=True)):
        im = Image.new("RGB", (1664, 936), "#0c1521")
        d = ImageDraw.Draw(im)
        d.text((24, 22), "ORA   /   PiPER", font=font(28, True), fill=accent)
        d.text((282, 24), r["prompt"], font=font(25), fill="white")
        d.text(
            (1640, 23),
            f"TURN  {r['turn']:03d}     {int(t // 60):02d}:{t % 60:04.1f}",
            font=font(25, True),
            fill="white",
            anchor="ra",
        )
        for key, label, x, y in [
            ("base_0_rgb", "HEAD", 24, 108),
            ("left_wrist_0_rgb", "LEFT WRIST", 1000, 108),
            ("right_wrist_0_rgb", "RIGHT WRIST", 1000, 528),
        ]:
            d.text((x, y - 32), label, font=font(19, True), fill="#b1c5d5")
            with Image.open(folder / r["images"][key]) as frame:
                im.paste(frame, (x, y))
        if r["reasoning"]:
            text = re.sub(r"`\{.*?\}`|</?think>", "", " ".join(r["reasoning"]))
            text = re.sub(r" +([.,])", r"\1", text)
            panel = Image.new("RGB", (960, 240), "#192938")
            p = ImageDraw.Draw(panel)
            p.text((22, 12), f"ORA TEXT    /    TURN {r['turn']:03d}", font=font(18, True), fill=accent)
            for size in range(25, 11, -1):
                lines = wrap(text, size)
                if (size + 6) * len(lines) <= 187:
                    break
            for j, line in enumerate(lines):
                p.text((22, 44 + j * (size + 6)), line, font=font(size), fill="#f1f6fa")
        im.paste(panel, (24, 648))
        d.rectangle((24, 909, 1640, 914), fill="#293b4c")
        d.rectangle((24, 909, 24 + int(1616 * (i + 1) / len(rows)), 914), fill=accent)
        name = f"{i:06d}.jpg"
        im.save(work / name, quality=96, subsampling=0)
        manifest.extend([f"file {name}", f"duration {dt:.9f}"])
    manifest.append(f"file {name}")
    (work / "frames.txt").write_text("\n".join(manifest) + "\n")


def export(folder):
    with (folder / (folder.name + ".jsonl")).open() as source:
        rows = [json.loads(line) for line in source if line.endswith("\n")]
    if not rows:
        raise ValueError("No completed turns")
    dest = folder / "replay.mp4"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        render(folder, rows, work)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "concat",
                "-i",
                str(work / "frames.txt"),
                "-vf",
                "fps=20,format=yuv420p",
                "-c:v",
                "libx264",
                "-threads",
                "6",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                str(work / "out.mp4"),
            ],
            check=True,
        )
        (work / "out.mp4").replace(dest)
    print(dest, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    export(parser.parse_args().folder.resolve())
