"""Loopback-only demo and signed Twilio boundary. No outbound telephony."""
import argparse
import asyncio
import audioop
import base64
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re

from aiohttp import web, WSMsgType
from twilio.request_validator import RequestValidator
from twilio.twiml.voice_response import VoiceResponse

from desk import Call, Desk, GRAMMAR
from speech import Speech, FRAME, SILENCE

ROOT = Path(__file__).resolve().parent
FORMAT = {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}
SAMPLES = (
    "I lost a black backpack.",
    "It has a star.",
    "Actually, a moon. At the library.",
    "Yes, that is correct.",
    "Repeat the number.",
    "Goodbye.",
)


class Endpoint:
    """20 ms frames, 60 ms speech onset, 160 ms lookback, 540 ms trailing quiet."""
    def __init__(self):
        self.lookback = collections.deque(maxlen=8)
        self.active = bytearray()
        self.loud = self.quiet = 0

    def feed(self, frame, *, after_mark=False):
        voiced = audioop.rms(audioop.ulaw2lin(frame, 2), 2) >= 380
        self.loud = self.loud + 1 if voiced else 0
        if not self.active:
            self.lookback.append((frame, voiced and not after_mark))
            if self.loud >= 3:
                # An acknowledgement can arrive while collecting the three
                # voiced frames needed for onset. Keep the audio for repairs,
                # but never authorize a yes that began before the mark.
                self.early = any(early for _, early in self.lookback)
                self.active.extend(b"".join(data for data, _ in self.lookback))
                self.lookback.clear()
                return "onset", None
        else:
            self.active.extend(frame)
            self.quiet = 0 if voiced else self.quiet + 1
            if self.quiet >= 27 or len(self.active) >= 8000 * 12:
                samples = bytes(self.active)
                self.__init__()
                return "turn", samples
        return None, None


class Stream:
    def __init__(self, ws, desk, infer, demo=False):
        self.ws = ws
        self.call = Call(desk)
        self.infer = infer
        self.demo = demo
        self.sid = None
        self.mark = None
        self.index = 0
        self.endpoint = Endpoint()
        self.tail = b""
        self.tail_before_mark = False
        self.playback = None
        self.confirmed_heard = False

    async def send(self, event, **data):
        await self.ws.send_json(dict(event=event, streamSid=self.sid, **data))

    async def audio(self, text, tag):
        try:
            samples = await self.infer("say", text)
            for start in range(0, len(samples), 3200):
                payload = base64.b64encode(samples[start:start+3200]).decode()
                await self.send("media", media={"payload": payload})
            await self.send("mark", mark={"name": tag})
        except (ConnectionError, RuntimeError):
            await self.ws.close(code=1011)

    async def speak(self, heard=None):
        self.index += 1
        self.mark = f"turn-{self.index}"
        if self.demo:
            await self.send("view", heard=heard, reply=self.call.last, facts=self.call.facts,
                            stage=self.call.stage, intent=self.call.intent, ref=self.call.ref)
        self.playback = asyncio.create_task(self.audio(self.call.last, self.mark))

    async def interrupt(self):
        if self.mark:
            self.mark = None
            self.playback.cancel()
            await asyncio.gather(self.playback, return_exceptions=True)
            await self.send("clear")

    async def respond(self, text):
        self.call.respond(text, played=self.confirmed_heard)
        self.confirmed_heard = False
        await self.speak(text)

    async def receive_audio(self, samples):
        samples = self.tail + samples
        end = len(samples) // FRAME * FRAME
        self.tail = samples[end:]
        for i in range(0, end, FRAME):
            signal, clip = self.endpoint.feed(
                samples[i:i+FRAME], after_mark=self.confirmed_heard and not self.tail_before_mark)
            self.tail_before_mark = False
            if signal == "onset":
                if self.endpoint.early:
                    self.confirmed_heard = False
                await self.interrupt()
            if signal == "turn":
                heard = await self.infer("hear", clip, GRAMMAR)
                await self.respond(heard)

    async def handle(self, data):
        event = data["event"]
        if event == "connected" and not self.sid:
            return
        if event == "start" and not self.sid:
            start = data["start"]
            if start["mediaFormat"] != FORMAT or start["streamSid"] != data["streamSid"]:
                raise ValueError("Unexpected format or stream")
            self.sid = start["streamSid"]
            if not isinstance(self.sid, str) or not self.sid:
                raise ValueError("Invalid stream")
            await self.speak()
            return
        if not self.sid or data.get("streamSid") != self.sid:
            raise ValueError("Stream mismatch")
        if event == "stop":
            await self.ws.close()
        elif event == "mark":
            if self.mark and data["mark"]["name"] == self.mark:
                self.mark = None
                self.confirmed_heard = self.call.stage == "review" and self.call.last == self.call.summary
                # A partial inbound frame can straddle the playback mark.
                self.tail_before_mark = bool(self.tail)
                if self.call.stage == "end":
                    await self.ws.close()
        elif event == "media":
            if data["media"]["track"] != "inbound":
                raise ValueError("Expected inbound audio")
            await self.receive_audio(base64.b64decode(data["media"]["payload"], validate=True))
        elif event == "dtmf":
            cmd = {"0": "staff", "1": "repeat", "2": "skip", "#": "goodbye"}.get(data["dtmf"]["digit"])
            if cmd:
                await self.interrupt()
                self.endpoint = Endpoint()
                self.tail = b""
                await self.respond(cmd)
        elif event == "type" and self.demo:
            await self.interrupt()
            self.endpoint = Endpoint()
            self.tail = b""
            await self.respond(data["text"][:180].lower())
        else:
            raise ValueError("Unknown event")

    async def run(self):
        try:
            async with asyncio.timeout(300):
                async for msg in self.ws:
                    if msg.type != WSMsgType.TEXT:
                        raise ValueError("Text frames only")
                    data = json.loads(msg.data)
                    if not isinstance(data, dict):
                        raise ValueError("Expected a message")
                    await self.handle(data)
        except (KeyError, TypeError, ValueError, AttributeError, TimeoutError):
            await self.ws.close(code=1008)
        finally:
            if self.playback:
                self.playback.cancel()
                await asyncio.gather(self.playback, return_exceptions=True)
        return self.ws


def create_app(*, demo=False, host="", token="", speech=None, desk=None):
    if not demo and (not token or not re.fullmatch(r"[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+", host)):
        raise ValueError("Configure a canonical hostname and Twilio auth token")
    validator = RequestValidator(token) if not demo else None
    app = web.Application(client_max_size=32768)
    pool = ThreadPoolExecutor(max_workers=1)
    speech = speech or Speech()
    desk = desk or Desk()  # In-memory for demo and replay.

    async def infer(method, *args):
        return await asyncio.get_running_loop().run_in_executor(pool, getattr(speech, method), *args)

    async def shutdown(_):
        pool.shutdown(wait=True, cancel_futures=True)
        desk.close()
    app.on_cleanup.append(shutdown)

    def valid(request, params):
        if request.query_string:
            return False
        signature = request.headers.get("X-Twilio-Signature", "")
        return bool(signature) and validator.validate(f"https://{host}{request.path}", params, signature)

    async def incoming(request):
        if request.content_type != "application/x-www-form-urlencoded" or not valid(request, await request.post()):
            raise web.HTTPForbidden()
        response = VoiceResponse()
        response.connect().stream(url=f"wss://{host}/stream")
        response.hangup()
        return web.Response(text=str(response), content_type="application/xml")

    def local(request):
        return (request.remote == "127.0.0.1" and
                re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::\d+)?", request.host)
                and request.headers.get("Origin", f"http://{request.host}") == f"http://{request.host}")

    async def stream(request):
        if not (local(request) if demo else valid(request, {})):
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=32768, receive_timeout=None if demo else 40)
        await ws.prepare(request)
        return await Stream(ws, desk, infer, demo).run()

    async def home(request):
        if not local(request):
            raise web.HTTPForbidden()
        return web.FileResponse(ROOT / "index.html")

    async def sample(request):
        if not local(request):
            raise web.HTTPForbidden()
        i = int(request.match_info["num"])
        if i >= len(SAMPLES):
            raise web.HTTPNotFound()
        samples = await infer("say", SAMPLES[i], True)
        return web.Response(body=SILENCE*8 + samples + SILENCE*32, content_type="application/octet-stream")

    if demo:
        app.router.add_get("/", home)
        app.router.add_get(r"/sample/{num:\d}", sample)
    else:
        app.router.add_post("/voice", incoming)
    app.router.add_get("/stream", stream)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("demo", "signed"))
    parser.add_argument("--port", type=int, default=8765)
    opts = parser.parse_args()
    os.umask(0o077)
    if opts.mode == "signed":
        app = create_app(host=os.environ["CLUEBELL_HOST"], token=os.environ["TWILIO_AUTH_TOKEN"],
                         desk=Desk(ROOT / "desk.sqlite"))
    else:
        app = create_app(demo=True)
    web.run_app(app, host="127.0.0.1", port=opts.port, access_log=None)
