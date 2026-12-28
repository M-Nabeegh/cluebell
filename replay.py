"""Self-contained signed, in-process loopback test of the actual WebSocket endpoint."""
import asyncio
import audioop
import base64
import json
from pathlib import Path
import resource
import time
import wave
from xml.etree import ElementTree as ET

from aiohttp.test_utils import TestClient, TestServer
from twilio.request_validator import RequestValidator

from desk import Desk
from server import FORMAT, SAMPLES, create_app
from speech import Speech, SILENCE

HOST = "cluebell.invalid"
KEY = "local-test-fixture-only"
SID = "MZ" + "0"*32
OUT = Path(__file__).resolve().parent / "artifacts"


def headers(path, params=None):
    sig = RequestValidator(KEY).compute_signature("https://" + HOST + path, params or {})
    return {"X-Twilio-Signature": sig}


async def replay():
    OUT.mkdir(exist_ok=True)
    desk = Desk()
    engine = Speech()
    clips = [SILENCE*8 + engine.say(text, True) + SILENCE*35 for text in SAMPLES]
    responses = []
    report = []
    # Observe what the real ASR recognized locally. No transcript is sent to the media client.
    recognize = engine.hear
    def capture(*args):
        text = recognize(*args)
        responses.append(text)
        return text
    engine.hear = capture
    app = create_app(host=HOST, token=KEY, speech=engine, desk=desk)
    async with TestClient(TestServer(app, host="127.0.0.1")) as client:
        form = {"CallSid": "CA" + "0"*32, "Direction": "inbound"}
        response = await client.post("/voice", data=form, headers=headers("/voice", form))
        assert response.status == 200
        xml = ET.fromstring(await response.text())
        assert xml.find("./Connect/Stream").get("url") == "wss://cluebell.invalid/stream"
        ws = await client.ws_connect("/stream", headers=headers("/stream"))
        await ws.send_json({"event":"connected","protocol":"Call","version":"1.0.0"})
        seq = 0
        chunk = 0
        async def send(event, **kwargs):
            nonlocal seq
            seq += 1
            await ws.send_json(dict(event=event, streamSid=SID, sequenceNumber=str(seq), **kwargs))

        async def listen():
            audio = bytearray()
            first = None
            while True:
                msg = await asyncio.wait_for(ws.receive_json(), 30)
                assert msg["streamSid"] == SID
                if msg["event"] == "mark":
                    assert len(audio) > 800 and not audio.startswith(b"RIFF")
                    assert audioop.rms(audioop.ulaw2lin(audio, 2), 2) > 300
                    return bytes(audio), msg["mark"], first
                assert msg["event"] == "media"
                first = first or time.monotonic()
                audio.extend(base64.b64decode(msg["media"]["payload"], validate=True))

        await send("start", start={"mediaFormat": FORMAT, "streamSid": SID, "tracks":["inbound"]})
        greeting, old_mark, _ = await listen()
        # Simulate the caller interrupting after one second while the greeting remains buffered.
        recording = greeting[:8000]
        for i, clip in enumerate(clips):
            for start in range(0, len(clip), 160):
                payload = base64.b64encode(clip[start:start+160].ljust(160, b"\xff")).decode()
                chunk += 1
                await send("media", media={"payload":payload, "chunk":str(chunk), "track":"inbound",
                                           "timestamp":str((chunk-1)*20)})
            sent = time.monotonic()
            if i == 0:
                assert await asyncio.wait_for(ws.receive_json(), 10) == {"event":"clear","streamSid": SID}
                await send("mark", mark=old_mark)  # Acknowledgement for discarded audio.
            audio, mark, first = await listen()
            assert mark["name"] == f"turn-{i+2}"
            await send("mark", mark=mark)
            recording += clip + audio + SILENCE*10
            assert len(responses) == i+1
            row = {"synthetic_input":SAMPLES[i], "recognized":responses[-1], "mark":mark["name"],
                   "output_seconds":round(len(audio)/8000, 2), "post_send_ms":round((first-sent)*1000)}
            print(row, flush=True)
            report.append(row)
        await asyncio.wait_for(ws.receive(), 10)
        assert ws.closed
        rows = desk.db.execute("SELECT ref FROM cases").fetchall()
        assert len(rows) == 1, rows
        result = desk.read(rows[0][0])
        assert result["possible"] == "A03", result
        assert result["reported"] == {"kind":"backpack", "color":"black", "mark":"moon", "place":"library"}
        assert report[4]["output_seconds"] == report[3]["output_seconds"]
        with wave.open(str(OUT / "loopback.wav"), "wb") as out:
            out.setparams((1,2,8000,0,"NONE",""))
            out.writeframes(audioop.ulaw2lin(recording, 2))
        result = {"transport":"signed loopback replay, no carrier", "turns":report,
                  "clears":1, "staff":result, "frames_in":chunk,
                  "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        (OUT / "replay.json").write_text(json.dumps(result, indent=2)+"\n")
        print("PASS", result["staff"], result["peak_rss_kib"], "KiB")


if __name__ == "__main__":
    asyncio.run(replay())
