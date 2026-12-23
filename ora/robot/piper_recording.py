"""Continuous RGB video from the shared camera service, with a common time origin."""

import json
import struct
import threading
import time
from fractions import Fraction
from urllib.error import URLError
from urllib.request import urlopen


class CameraVideos:
    cameras = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")

    def __init__(self, root, serials, prompt):
        import av

        self.av = av
        self.root = root / "video"
        self.root.mkdir()
        self.stop = threading.Event()
        self.origin = time.monotonic()
        self.threads = []
        self.results = {}
        self.events = (self.root / "events.jsonl").open("a", encoding="utf-8", buffering=1)
        (self.root / "recording.json").write_text(
            json.dumps(
                dict(
                    prompt=prompt,
                    start_time_ns=time.time_ns(),
                    origin_monotonic=self.origin,
                    cameras=dict(zip(self.cameras, serials, strict=True)),
                    description="Native RGB camera video, timestamps relative to origin_monotonic. No audio.",
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        for name, serial in zip(self.cameras, serials, strict=True):
            thread = threading.Thread(target=self._capture, args=(name, serial), name=f"record-{name}")
            self.threads.append(thread)
            thread.start()
        print("Continuous camera video", self.root.resolve(), flush=True)

    def text(self, turn, fragment):
        self.events.write(
            json.dumps(
                dict(
                    time_s=time.monotonic() - self.origin,
                    time_ns=time.time_ns(),
                    turn=turn,
                    event="text_end" if fragment is None else "text_delta",
                    text=fragment,
                ),
                ensure_ascii=False,
            )
            + "\n"
        )

    def _capture(self, name, serial):
        import numpy as np

        container = None
        errors = 0
        frames = 0
        sequence = session = None
        result = dict(frames=0, errors=0)
        self.results[name] = result
        try:
            with (self.root / f"{name}.frames.jsonl").open("w", buffering=1) as log:
                stream = None
                last_pts = -1
                while not self.stop.is_set():
                    url = f"http://127.0.0.1:8766/frame?serial={serial}"
                    if sequence is not None:
                        url += f"&after={sequence}&session={session}"
                    try:
                        with urlopen(url, timeout=2) as response:
                            raw = response.read(16_000_000)
                    except (URLError, TimeoutError) as exc:
                        errors += 1
                        if errors == 1 or errors % 30 == 0:
                            print(f"[recording] {name}: {exc}", flush=True)
                        self.stop.wait(0.05)
                        continue
                    n = struct.unpack_from("!I", raw)[0]
                    meta = json.loads(raw[4 : 4 + n])
                    if meta["serial"] != serial or meta["rgb_encoding"] != "rgb8":
                        raise ValueError("Unexpected RGB packet")
                    if session == meta["session"] and sequence == meta["sequence"]:
                        continue
                    sequence, session = meta["sequence"], meta["session"]
                    timestamp = meta["captured_monotonic"] - self.origin
                    if timestamp < 0:
                        continue
                    w, h = meta["width"], meta["height"]
                    if container is None:
                        container = self.av.open(
                            str(self.root / f"{name}.mp4"),
                            "w",
                            options={"movflags": "+frag_keyframe+empty_moov+default_base_moof"},
                        )
                        stream = container.add_stream("libx264", rate=30)
                        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
                        stream.codec_context.time_base = Fraction(1, 90000)
                        stream.codec_context.thread_count = 2
                        stream.options = {"preset": "ultrafast", "crf": "18", "tune": "zerolatency", "g": "30"}
                    if (w, h) != (stream.width, stream.height):
                        raise ValueError("Camera resolution changed during recording")
                    rgb = np.frombuffer(raw, np.uint8, w * h * 3, 4 + n).reshape(h, w, 3)
                    frame = self.av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    frame.pts = max(last_pts + 1, round(timestamp * 90000))
                    frame.time_base = Fraction(1, 90000)
                    last_pts = frame.pts
                    for packet in stream.encode(frame):
                        container.mux(packet)
                    log.write(
                        json.dumps(
                            dict(frame=frames, pts=frame.pts, time_s=timestamp, sequence=sequence, session=session)
                        )
                        + "\n"
                    )
                    if frames == 0:
                        result["first_frame_time_s"] = timestamp
                    result["last_frame_time_s"] = timestamp
                    frames += 1
        except Exception as exc:
            result["error"] = repr(exc)
            print(f"[recording] {name} failed: {exc}", flush=True)
        finally:
            if container is not None:
                try:
                    for packet in stream.encode():
                        container.mux(packet)
                finally:
                    container.close()
            result.update(frames=frames, errors=errors)

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join()
        self.events.close()
        # Capture MP4 timebase shifts so editing can use the shared time origin.
        for name, result in self.results.items():
            if result["frames"]:
                with self.av.open(str(self.root / f"{name}.mp4")) as video:
                    frame = next(video.decode(video=0))
                    result["file_first_pts_s"] = float(frame.pts * frame.time_base)
                    result["timeline_offset_s"] = result["first_frame_time_s"] - result["file_first_pts_s"]
        self._subtitles()
        (self.root / "summary.json").write_text(json.dumps(self.results, indent=2))
        print("Saved continuous camera videos", self.root.resolve(), self.results, flush=True)

    def _subtitles(self):
        messages = []
        current = None
        for line in (self.root / "events.jsonl").read_text().splitlines():
            event = json.loads(line)
            if event["event"] == "text_delta":
                if current is None:
                    current = [event["time_s"], "", event["turn"]]
                current[1] += event["text"]
            elif current is not None:
                messages.append(current)
                current = None
        if current is not None:
            messages.append(current)

        def stamp(t):
            ms = round(t * 1000)
            return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

        with (self.root / "ora_text.srt").open("w", encoding="utf-8") as subtitles:
            for i, (start, text, turn) in enumerate(messages):
                end = messages[i + 1][0] if i + 1 < len(messages) else time.monotonic() - self.origin
                subtitles.write(f"{i + 1}\n{stamp(start)} --> {stamp(end)}\n[Ora {turn}] {text.strip()}\n\n")
