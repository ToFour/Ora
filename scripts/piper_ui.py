"""Local PiPER console. Serve via an SSH loopback forward on the same port."""

import asyncio
import io
import time
import uuid
from collections import deque
from pathlib import Path

import piper_infer as piper
from aiohttp import web

from ora.robot.client import Observation
from ora.robot.piper import read_camera


class Console:
    task = message = None
    status = "待命"
    executing = False
    index = 0
    revision = 0

    def __init__(self):
        self.events = deque(maxlen=300)
        self.session_id = uuid.uuid4().hex
        args = piper.parse_args(["--probe"])
        self.serials = piper.site_config(args.site, args.firmware)["serials"]

    def preview(self, index):
        captured, image = read_camera(self.serials[index])
        if time.monotonic() - captured > 0.5:
            raise ValueError("Stale camera frame")
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=76)
        return captured, buf.getvalue()

    def add(self, kind, text="", **fields):
        self.events.append(dict(kind=kind, text=text, **fields))
        self.revision += 1

    def attach(self, client):
        log = client.on_text

        def text(fragment):
            log(fragment)
            if fragment:
                if not self.writing:
                    self.add("THINK", obs=self.index)
                self.events[-1]["text"] += fragment
                self.revision += 1
            self.writing = bool(fragment)

        self.writing = False
        client.on_text = text

    def begin(self, index):
        self.index = index
        self.status = "真机运行" if self.executing else "只读推理"
        self.start = time.monotonic()

    def chunk(self):
        if self.events[-1]["kind"] != "ACT" or self.events[-1]["count"] >= 30:
            self.add("ACT", count=0, ms=[])
        event = self.events[-1]
        event["count"] += 1
        event["ms"].append(round(1000 * (time.monotonic() - self.start)))
        self.revision += 1

    async def chat(self, client, images, state, transcript):
        self.status = "处理追加指令"
        text, self.message = self.message, None
        self.add("YOU", text)
        with transcript.path.open("a", encoding="utf8") as stream:
            print("[YOU]", text, file=stream)
        await client.chat(text, observation=Observation(images, state))

    async def session(self, prompt):
        args = piper.parse_args(["--prompt=" + prompt] + (["--execute"] if self.executing else []))
        args.ui = self
        try:
            cfg = piper.site_config(args.site, args.firmware)
            pair = piper.PiperPair(cfg)
            with piper.station(cfg) as arms:
                await piper.run(args, cfg, pair, arms)
            self.status = "本轮结束"
        except asyncio.CancelledError:
            self.status = "已停止发送"
        except Exception as exc:
            self.status = "运行异常"
            self.add("ERR", str(exc))
        finally:
            if self.message:
                self.add("ERR", "未发送 · " + self.message)
            self.message = self.task = None
            self.executing = False

    async def handle(self, request):
        host = "127.0.0.1:18068"
        if request.host != host:
            raise web.HTTPForbidden()
        if request.method == "POST":
            if request.headers.get("Origin") != "http://" + host or request.content_type != "application/json":
                raise web.HTTPForbidden()
            data = await request.json()
            mode = data.get("mode")
            if data.get("session") != self.session_id:
                raise web.HTTPConflict(text="会话已更新，请重新确认")
            prompt = data.get("text", "").strip()
            if mode == "stop" and self.task:
                if not self.task.cancelling():
                    self.task.cancel()
            elif not prompt or len(prompt) > 2000:
                raise web.HTTPBadRequest(text="请输入 1–2000 字")
            elif mode == "chat" and self.task and self.executing and not self.message:
                self.message = prompt
            elif not self.task and mode in ("preview", "execute"):
                self.session_id = uuid.uuid4().hex
                self.executing = mode == "execute"
                self.events.clear()
                self.index = 0
                self.status = "连接 PiPER"
                self.add("YOU", prompt)
                self.task = asyncio.create_task(self.session(prompt))
            else:
                raise web.HTTPConflict(text="会话状态已变化，请重新确认")
        if request.path == "/":
            return web.Response(
                text=Path(__file__).with_suffix(".html").read_text(),
                content_type="text/html",
                headers={"X-Frame-Options": "DENY"},
            )
        if request.path.startswith("/camera/"):
            try:
                stamp, jpeg = await asyncio.to_thread(self.preview, int(request.match_info["id"]))
            except (OSError, ValueError, RuntimeError) as exc:
                raise web.HTTPServiceUnavailable(text=str(exc)) from exc
            return web.Response(
                body=jpeg, content_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Captured": str(stamp)}
            )
        return web.json_response(
            dict(
                session=self.session_id,
                status=self.status,
                active=bool(self.task),
                execute=self.executing,
                pending=bool(self.message),
                revision=self.revision,
                index=self.index,
                events=list(self.events) if str(self.revision) != request.query.get("rev") else None,
            ),
            headers={"Cache-Control": "no-store"},
        )


if __name__ == "__main__":
    console = Console()
    app = web.Application()
    app.router.add_get("/", console.handle)
    app.router.add_get("/camera/{id:[012]}", console.handle)
    app.router.add_get("/state", console.handle)
    app.router.add_post("/command", console.handle)
    web.run_app(app, host="127.0.0.1", port=18068)
