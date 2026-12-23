"""Doubao Seed-Realtime Live backend: offline unit tests and a local
WebSocket server test (no Volcengine key or network needed)."""

from __future__ import annotations

import asyncio
import base64
import json
from io import BytesIO

import pytest
from PIL import Image, ImageDraw
from websockets.exceptions import ConnectionClosed
from websockets.frames import Close

from freefall.config import Config
from freefall.live import LIVE_VENDORS, TOOLS, make_backend
from freefall.live.base import PER_MINUTE, PRICES, LiveEvent, Usage
from freefall.live.doubao import (
    DEFAULT_MODEL,
    DEFAULT_VOICE,
    SESSION_MODEL,
    DoubaoRealtimeBackend,
    prepare_frame,
    usage_from,
)
from freefall.providers.base import ProviderError
from freefall.types import Frame


class FakeWS:
    """Stands in for the websockets client: records sent JSON, plays back
    queued incoming messages, then raises ConnectionClosed."""

    def __init__(self, incoming=()):
        self.incoming = list(incoming)
        self.sent: list[dict] = []

    async def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    async def recv(self) -> str:
        if not self.incoming:
            raise ConnectionClosed(Close(1000, "done"), None)
        item = self.incoming.pop(0)
        return item if isinstance(item, str) else json.dumps(item)


def screen_jpeg(size=(1920, 1080), quality=95) -> bytes:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    for i in range(12):
        draw.rectangle([40, 30 + i * 70, size[0] - 40, 54 + i * 70], outline=(180, 180, 180), fill=(248, 248, 252))
        draw.text((50, 36 + i * 70), "The quick brown fox 0123456789 " * 2, fill=(20, 20, 20))
    buf = BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def test_doubao_is_registered_and_configured(monkeypatch):
    assert LIVE_VENDORS["doubao"] == "doubao" and LIVE_VENDORS["seed-realtime"] == "doubao"
    monkeypatch.setenv("VOLC_API_KEY", "test-key")
    monkeypatch.delenv("DOUBAO_API_KEY", raising=False)
    cfg = Config(live_provider="doubao:Doubao-Seed-Realtime-1.0")
    backend = make_backend("doubao:Doubao-Seed-Realtime-1.0", cfg)
    assert isinstance(backend, DoubaoRealtimeBackend)
    assert backend.name == "doubao:Doubao-Seed-Realtime-1.0"
    assert backend.max_fps == 2 and backend.audio_rate == 16_000 and backend.prefers_crops is False
    assert backend.url() == "wss://openspeech.bytedance.com/api/v3/realtime"
    # Aliases and the default model when the spec names none.
    alias = make_backend("seed-realtime", cfg)
    assert isinstance(alias, DoubaoRealtimeBackend) and alias.model == DEFAULT_MODEL
    # The brain's LiveAgent factory always passes live_silence_ms.
    tuned = make_backend("doubao:Doubao-Seed-Realtime-1.0", cfg, silence_ms=500)
    assert isinstance(tuned, DoubaoRealtimeBackend) and tuned.mute_after_s == 0.5


def test_missing_key_is_a_provider_error(monkeypatch):
    monkeypatch.delenv("VOLC_API_KEY", raising=False)
    monkeypatch.delenv("DOUBAO_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="Doubao API key"):
        make_backend("doubao:Doubao-Seed-Realtime-1.0", Config())


def test_session_create_payload_matches_seed_realtime_1_0():
    backend = DoubaoRealtimeBackend(api_key="k")
    payload = backend.session_create("sys", TOOLS)
    assert payload["type"] == "session.create"
    session = payload["session"]
    assert session["model"] == SESSION_MODEL == "1.3.0.0"
    assert session["instructions"] == "sys"
    assert session["audio"]["input"]["format"] == {"type": "pcm", "rate": 16000}
    assert session["audio"]["output"]["format"] == {"type": "pcm_s16le", "rate": 24000}
    assert session["audio"]["output"]["voice"] == DEFAULT_VOICE
    assert {t["name"] for t in session["tools"]} == {"act", "find", "check", "say", "task", "draw"}
    assert all(t["type"] == "function" and "parameters" in t for t in session["tools"])
    assert payload["extension"]["video"] == {"frame_format": "JPEG", "frame_rate": 2}


def test_usage_from_reads_token_details_and_flat_counters():
    u = usage_from(
        {
            "input_token_details": {"text_tokens": 5, "audio_tokens": 100, "image_tokens": 7},
            "output_token_details": {"text_tokens": 3, "audio_tokens": 200},
        }
    )
    assert (u.in_text, u.in_audio, u.in_image, u.out_text, u.out_audio) == (5, 100, 7, 3, 200)
    flat = usage_from({"input_tokens": 9, "output_tokens": 4})
    assert (flat.in_text, flat.out_text) == (9, 4)
    assert usage_from(None) == Usage()
    # Billed per session minute, not per token.
    assert u.cost(DEFAULT_MODEL) == 0.0
    assert PRICES[DEFAULT_MODEL] and PER_MINUTE[DEFAULT_MODEL] > 0


def test_prepare_frame_keeps_short_side_720_and_under_100kb():
    out = prepare_frame(screen_jpeg((1920, 1080)))
    with Image.open(BytesIO(out)) as im:
        assert im.size == (1280, 720)
    assert len(out) <= 100 * 1024
    # Small frames keep their size.
    tiny = screen_jpeg((640, 360), quality=90)
    with Image.open(BytesIO(prepare_frame(tiny))) as im:
        assert im.size == (640, 360)


def test_audio_frames_are_640_bytes_with_remainder_carried():
    backend = DoubaoRealtimeBackend(api_key="k")
    assert backend._split_frames(b"\x00" * 700) == [b"\x00" * 640]
    assert backend._remainder == b"\x00" * 60
    frames = backend._split_frames(b"\x01" * 600)
    assert len(frames) == 1 and frames[0] == b"\x00" * 60 + b"\x01" * 580
    assert backend._remainder == b"\x01" * 20


def test_audio_is_paced_at_real_time_and_muted_when_quiet():
    async def run():
        backend = DoubaoRealtimeBackend(api_key="k", mute_after_s=0.05)
        ws = FakeWS()
        backend._ws = ws
        backend._pacer_task = asyncio.create_task(backend._pacer())
        try:
            # Quiet mic: one mute commit, not a stream of them.
            await asyncio.sleep(0.14)
            muted = [m for m in ws.sent if m["type"] == "input_audio_mute.commit"]
            assert len(muted) == 1
            # 5 frames of 24 kHz PCM -> 5 x 640 bytes at 16 kHz, one per 20 ms.
            started = asyncio.get_running_loop().time()
            await backend.send_audio(b"\x00\x01" * 480 * 5, 24_000)
            while backend.audio_frames_sent < 5:
                await asyncio.sleep(0.002)
            elapsed = asyncio.get_running_loop().time() - started
            types = [m["type"] for m in ws.sent]
            assert types[1] == "input_audio_unmute.commit"
            audio = [m for m in ws.sent if m["type"] == "input_audio_buffer.append"]
            assert len(audio) == 5 and all(len(base64.b64decode(m["audio"])) == 640 for m in audio)
            assert elapsed >= 4 * 0.02 * 0.8  # paced, not a burst
            assert elapsed < 0.5
        finally:
            backend._pacer_task.cancel()
            try:
                await backend._pacer_task
            except asyncio.CancelledError:
                pass
            backend._pacer_task = None

    asyncio.run(run())


def test_send_frame_scales_jpeg_and_enforces_two_fps():
    async def run():
        backend = DoubaoRealtimeBackend(api_key="k")
        ws = FakeWS()
        backend._ws = ws
        clock = [100.0]
        backend._clock = lambda: clock[0]
        frame = Frame(screen_jpeg((1920, 1080)), 1920, 1080, t=0.0, seq=1)
        assert await backend.send_frame(frame) is True
        assert await backend.send_frame(frame) is False  # over 2 FPS
        clock[0] += 0.5
        assert await backend.send_frame(frame) is True
        crop = Frame(frame.jpeg, 100, 100, t=0.0, seq=2, meta={"crop": [0, 0, 100, 100]})
        clock[0] += 1.0
        assert await backend.send_frame(crop) is False  # crops are not part of this protocol
        sent = ws.sent
        assert [m["type"] for m in sent] == ["input_image_buffer.append", "input_image_buffer.append"]
        image = base64.b64decode(sent[0]["image"])
        with Image.open(BytesIO(image)) as im:
            assert min(im.size) == 720
        assert len(image) <= 100 * 1024
        assert sent[0]["frame_id"] == "frame_1" and sent[1]["frame_id"] == "frame_2"
        assert backend.frames_sent == 2

    asyncio.run(run())


def test_events_map_text_audio_asr_and_turn_state():
    messages = [
        {"type": "session.created", "session": {"id": "dlg_1"}},
        {"type": "conversation.item.input_audio_transcription.delta", "delta": "打开"},
        {"type": "conversation.item.input_audio_transcription.completed", "transcript": "打开计算器"},
        {"type": "response.created"},
        {"type": "response.output_text.delta", "delta": "好的"},
        {"type": "response.output_audio.delta", "delta": base64.b64encode(b"\x01\x02").decode()},
        {"type": "response.output_text.done", "text": "好的"},
        {
            "type": "response.done",
            "response": {
                "status": "completed",
                "usage": {
                    "input_token_details": {"audio_tokens": 10, "image_tokens": 2},
                    "output_token_details": {"audio_tokens": 20, "text_tokens": 3},
                },
            },
        },
        {"type": "session.closed"},
    ]

    async def run():
        backend = DoubaoRealtimeBackend(api_key="k")
        backend._ws = FakeWS(messages)
        return [e async for e in backend.events()]

    events = asyncio.run(run())
    assert events[0] == LiveEvent("transcript_in", text="打开", final=False)
    assert events[1].kind == "transcript_in" and events[1].text == "打开计算器" and events[1].final is True
    assert events[2].kind == "transcript_out" and events[2].text == "好的"
    assert events[3].kind == "audio_out" and events[3].audio == b"\x01\x02"
    # output_text.done is not repeated when the deltas already streamed it.
    assert [e.kind for e in events[4:]] == ["usage", "turn_complete", "closed"]
    assert events[4].usage.in_audio == 10 and events[4].usage.out_audio == 20 and events[4].usage.in_image == 2
    assert events[4].usage.out_text == 3


def test_parallel_function_calls_are_aggregated_by_call_id():
    async def run():
        backend = DoubaoRealtimeBackend(api_key="k")
        ws = FakeWS()
        backend._ws = ws
        calls = [
            {"call_id": "c1", "name": "find", "arguments": json.dumps({"target": "计算器"})},
            {"call_id": "c2", "name": "act", "arguments": json.dumps({"lines": ["press enter"]})},
        ]
        events = backend._map_event({"type": "response.function_call_arguments.done", "items": calls})
        assert [(e.kind, e.call_id, e.name, e.args) for e in events] == [
            ("tool_call", "c1", "find", {"target": "计算器"}),
            ("tool_call", "c2", "act", {"lines": ["press enter"]}),
        ]
        await backend.send_tool_result("c1", "find", {"ok": True})
        assert ws.sent == []  # waits for the whole batch
        await backend.send_tool_result("c2", "act", {"ok": True})
        assert len(ws.sent) == 1
        msg = ws.sent[0]
        assert msg["type"] == "conversation.item.create"
        assert [i["call_id"] for i in msg["items"]] == ["c1", "c2"]
        assert all(i["role"] == "tool" and i["content"][0]["type"] == "input_text" for i in msg["items"])
        assert json.loads(msg["items"][0]["content"][0]["text"]) == {"ok": True}
        # A later single call is answered right away.
        await backend.send_tool_result("c3", "say", {"ok": True})
        assert len(ws.sent) == 2 and ws.sent[1]["items"][0]["call_id"] == "c3"

    asyncio.run(run())


def test_cancelled_response_interrupts_and_cancels_open_tool_calls():
    calls = [
        {"call_id": "c1", "name": "find", "arguments": "{}"},
        {"call_id": "c2", "name": "act", "arguments": "{}"},
    ]
    messages = [
        {"type": "response.created"},
        {"type": "response.function_call_arguments.done", "items": calls},
        {"type": "response.canceled"},
        {"type": "error", "error": {"code": "55000001", "message": "ServerError"}},
        {"type": "session.closed"},
    ]

    async def run():
        backend = DoubaoRealtimeBackend(api_key="k")
        ws = FakeWS(messages)
        backend._ws = ws
        events = []
        async for ev in backend.events():
            events.append(ev)
            if ev.kind == "tool_cancel":
                # The cancelled batch is dropped: a late answer is sent alone.
                await backend.send_tool_result("c1", "find", {"ok": False})
        return events, ws

    events, ws = asyncio.run(run())
    kinds = [e.kind for e in events]
    assert kinds[:2] == ["tool_call", "tool_call"]
    assert kinds[2] == "interrupted"
    assert events[3].kind == "tool_cancel" and events[3].args["ids"] == ["c1", "c2"]
    assert events[4].kind == "error" and "55000001" in events[4].text and "ServerError" in events[4].text
    assert kinds[-1] == "closed"
    assert ws.sent == [
        {
            "type": "conversation.item.create",
            "items": [{"role": "tool", "call_id": "c1", "content": [{"type": "input_text", "text": '{"ok": false}'}]}],
        }
    ]


def test_connection_closed_yields_error_and_closed():
    async def run():
        backend = DoubaoRealtimeBackend(api_key="k")
        backend._ws = FakeWS([])
        return [e async for e in backend.events()]

    events = asyncio.run(run())
    assert [e.kind for e in events] == ["error", "closed"]
    assert "closed (1000)" in events[0].text


def test_send_text_is_a_user_context_item():
    async def run():
        backend = DoubaoRealtimeBackend(api_key="k")
        ws = FakeWS()
        backend._ws = ws
        await backend.send_text("note")
        return ws.sent

    sent = asyncio.run(run())
    assert sent == [
        {
            "type": "conversation.item.create",
            "items": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "note"}]}],
        }
    ]


def test_doubao_backend_over_a_local_websocket():
    """Full protocol round trip against a local WebSocket server: header,
    session.create / session.created, events, parallel tool results, close."""
    from websockets.asyncio.server import serve

    async def run():
        received: list[dict] = []
        header: list[str | None] = []
        results_arrived = asyncio.Event()

        async def handler(ws):
            header.append(ws.request.headers.get("X-Api-Key"))
            create = json.loads(await ws.recv())
            received.append(create)
            await ws.send(json.dumps({"type": "session.created", "session": {"id": "dlg_1"}}))
            await ws.send(json.dumps({"type": "conversation.item.input_audio_transcription.delta", "delta": "打开"}))
            await ws.send(
                json.dumps(
                    {"type": "conversation.item.input_audio_transcription.completed", "transcript": "打开计算器"}
                )
            )
            await ws.send(json.dumps({"type": "response.created"}))
            await ws.send(json.dumps({"type": "response.output_text.delta", "delta": "好的"}))
            await ws.send(
                json.dumps({"type": "response.output_audio.delta", "delta": base64.b64encode(b"\x10\x20").decode()})
            )
            await ws.send(
                json.dumps(
                    {
                        "type": "response.function_call_arguments.done",
                        "items": [
                            {"call_id": "c1", "name": "find", "arguments": '{"target":"计算器"}'},
                            {"call_id": "c2", "name": "act", "arguments": '{"lines":["press enter"]}'},
                        ],
                    }
                )
            )
            while True:
                msg = json.loads(await ws.recv())
                received.append(msg)
                if msg.get("type") == "conversation.item.create" and msg.get("items", [{}])[0].get("role") == "tool":
                    break
            results_arrived.set()
            await ws.send(json.dumps({"type": "response.canceled"}))
            await ws.send(
                json.dumps(
                    {
                        "type": "response.done",
                        "response": {
                            "usage": {
                                "input_token_details": {"audio_tokens": 10},
                                "output_token_details": {"audio_tokens": 20},
                            }
                        },
                    }
                )
            )
            while True:
                msg = json.loads(await ws.recv())
                received.append(msg)
                if msg.get("type") == "session.close":
                    await ws.send(json.dumps({"type": "session.closed"}))
                    break

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            backend = DoubaoRealtimeBackend(
                api_key="local-key",
                base_url=f"http://127.0.0.1:{port}/api/v3/realtime",
                mute_after_s=60,
            )
            await backend.connect("sys", TOOLS)
            assert backend.session_id == "dlg_1"
            events = backend.events()
            seen = []

            async def next_event():
                ev = await anext(events)
                seen.append(ev)
                return ev

            assert (await next_event()).text == "打开"
            ev = await next_event()
            assert ev.kind == "transcript_in" and ev.text == "打开计算器" and ev.final
            assert (await next_event()).kind == "transcript_out"
            ev = await next_event()
            assert ev.kind == "audio_out" and ev.audio == b"\x10\x20"
            c1 = await next_event()
            c2 = await next_event()
            assert (c1.call_id, c1.name, c1.args) == ("c1", "find", {"target": "计算器"})
            assert (c2.call_id, c2.name, c2.args) == ("c2", "act", {"lines": ["press enter"]})
            await backend.send_tool_result("c1", "find", {"ok": True})
            await backend.send_tool_result("c2", "act", {"ok": True})
            await asyncio.wait_for(results_arrived.wait(), timeout=2)
            assert (await next_event()).kind == "interrupted"
            ev = await next_event()
            assert ev.kind == "usage" and ev.usage.in_audio == 10 and ev.usage.out_audio == 20
            assert (await next_event()).kind == "turn_complete"
            await backend.close()

        assert header == ["local-key"]
        assert received[0]["type"] == "session.create"
        assert received[0]["session"]["model"] == "1.3.0.0"
        tool_msgs = [m for m in received if m.get("type") == "conversation.item.create"]
        assert len(tool_msgs) == 1 and [i["call_id"] for i in tool_msgs[0]["items"]] == ["c1", "c2"]
        assert any(m.get("type") == "session.close" for m in received)
        assert backend._ws is None

    asyncio.run(run())


def test_connect_reports_session_create_errors_and_timeouts():
    from websockets.asyncio.server import serve

    async def run():
        async def refuse(ws):
            await ws.recv()
            await ws.send(json.dumps({"type": "error", "error": {"code": "45000001", "message": "invalid session"}}))

        async def silent(ws):
            await ws.recv()
            await asyncio.sleep(2)

        for handler, match in ((refuse, "45000001"), (silent, "timed out")):
            async with serve(handler, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                backend = DoubaoRealtimeBackend(
                    api_key="k",
                    base_url=f"http://127.0.0.1:{port}/api/v3/realtime",
                    connect_timeout_s=0.2,
                    close_timeout_s=0.2,
                )
                with pytest.raises(ProviderError, match=match):
                    await backend.connect("sys", TOOLS)
                await backend.close()

    asyncio.run(run())


def test_close_sends_session_close_without_a_live_event_loop():
    async def run():
        backend = DoubaoRealtimeBackend(api_key="k", close_timeout_s=0.2)
        ws = FakeWS([{"type": "session.closed"}])
        backend._ws = ws
        await backend.close()
        return ws.sent

    assert asyncio.run(run()) == [{"type": "session.close"}]


def test_doctor_reports_live_provider_and_key_status(monkeypatch):
    from freefall.cli import live_check

    monkeypatch.setenv("VOLC_API_KEY", "k")
    line = live_check(Config(live_provider="doubao:Doubao-Seed-Realtime-1.0"))
    assert "doubao:Doubao-Seed-Realtime-1.0" in line and "VOLC_API_KEY" in line and "missing" not in line
    monkeypatch.delenv("VOLC_API_KEY", raising=False)
    monkeypatch.delenv("DOUBAO_API_KEY", raising=False)
    line = live_check(Config(live_provider="doubao:Doubao-Seed-Realtime-1.0"))
    assert "key missing" in line and "VOLC_API_KEY" in line
    line = live_check(Config(live_provider="fake:fixture"))
    assert "needs no key" in line
