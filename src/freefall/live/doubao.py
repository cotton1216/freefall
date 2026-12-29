"""Doubao Seed-Realtime backend for the always-on session (Doubao-Seed-Realtime-1.0).

One persistent WebSocket to Volcengine's Realtime endpoint
(`wss://openspeech.bytedance.com/api/v3/realtime`, JSON text frames, auth
header `X-Api-Key`) carrying audio, screen frames and function calls.

Protocol notes that shape this module (Volcengine docs, 2026-12 revision):

- `session.create` fixes `session.model = "1.3.0.0"` (Doubao-Seed-Realtime-1.0,
  audio + video). The audio-only Seeduplex model `1.2.6.1` takes no video
  frames, so it is never used here.
- Input audio is PCM16LE mono 16 kHz in 20 ms frames (640 bytes), sent at
  real-time pace: the gateway rejects streams that rush ahead or lag behind.
  When the mic goes quiet the app must send `input_audio_mute.commit`, then
  `input_audio_unmute.commit` before resuming audio, or the server times out.
- Screen frames go in as `input_image_buffer.append` (base64 JPEG, <= 2 FPS,
  720p short side, JPEG q75, <= ~100 KB). Audio is paced independently.
- Output audio is `pcm_s16le` 24 kHz (matching the app's `VoicePlayer`),
  base64 in `response.output_audio.delta.delta`.
- Playback state is driven only by `response.created` / `response.canceled` /
  `response.done`. ASR events are subtitles; they never start or stop audio.
- Function calls arrive as `response.function_call_arguments.done` with an
  `items` array (several calls may share one event). Each result goes back as
  `conversation.item.create` with `items: [{role: "tool", call_id, content}]`;
  a parallel batch is aggregated and answered in one event.
"""

from __future__ import annotations

import asyncio
import base64
import json
import ssl
import time
from io import BytesIO
from typing import Any, AsyncIterator, Sequence

import certifi
from PIL import Image
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..config import ws_proxy
from ..providers.base import ProviderError
from ..types import Frame, ToolSpec
from .base import LiveEvent, Usage, resample_pcm16

# Doubao-Seed-Realtime-1.0. 1.2.6.1 is the audio-only Seeduplex model.
SESSION_MODEL = "1.3.0.0"
DEFAULT_MODEL = "Doubao-Seed-Realtime-1.0"
DEFAULT_BASE_URL = "https://openspeech.bytedance.com/api/v3/realtime"
DEFAULT_VOICE = "zh_female_vv_jupiter_bigtts"  # Vivi 2.0, the doc's example voice

AUDIO_RATE = 16_000  # input PCM16LE mono, only rate the API accepts
OUTPUT_RATE = 24_000  # output pcm_s16le mono, same rate as the app's voice player
FRAME_BYTES = 640  # 20 ms of 16 kHz PCM16LE
FRAME_S = 0.02
MAX_FRAME_SIDE = 720  # short side of the screen frame, as the docs recommend
MAX_FRAME_BYTES = 100 * 1024  # keep one JPEG frame around 100 KB or less


def error_text(ev: dict[str, Any]) -> str:
    """Readable text for an `error` event, whose shape varies (OpenAI-style
    `error` object or flat code/message fields)."""
    err = ev.get("error") if isinstance(ev.get("error"), dict) else ev
    parts = [str(err.get(k)) for k in ("code", "status_code", "message") if err.get(k) not in (None, "")]
    return " ".join(parts) or "error"


def _int(d: dict[str, Any], *keys: str) -> int:
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)) and v:
            return int(v)
    return 0


def usage_from(u: dict[str, Any] | None) -> Usage:
    """`response.done` usage -> Usage. Accepts OpenAI-style token details
    (`input_token_details` / `output_token_details`) and flat per-modality
    counters (`input_audio_tokens`, `output_audio_tokens`, ...)."""
    if not isinstance(u, dict):
        return Usage()
    i = u.get("input_token_details") or u.get("input_tokens_details") or {}
    o = u.get("output_token_details") or u.get("output_tokens_details") or {}
    i = i if isinstance(i, dict) else {}
    o = o if isinstance(o, dict) else {}
    out = Usage(
        in_text=_int(i, "text_tokens", "text") or _int(u, "input_text_tokens", "prompt_text_tokens"),
        in_audio=_int(i, "audio_tokens", "audio") or _int(u, "input_audio_tokens"),
        in_image=(
            _int(i, "image_tokens", "image", "video_tokens") or _int(u, "input_image_tokens", "input_video_tokens")
        ),
        out_text=_int(o, "text_tokens", "text") or _int(u, "output_text_tokens"),
        out_audio=_int(o, "audio_tokens", "audio") or _int(u, "output_audio_tokens"),
    )
    if not (out.in_text or out.in_audio or out.in_image):
        out.in_text = _int(u, "input_tokens", "prompt_tokens")
    if not (out.out_text or out.out_audio):
        out.out_text = _int(u, "output_tokens", "completion_tokens")
    return out


def prepare_frame(jpeg: bytes) -> bytes:
    """Screen frame -> JPEG for the video buffer: short side <= 720 px,
    quality 75, lowered further only while the frame is over ~100 KB."""
    with Image.open(BytesIO(jpeg)) as im:
        img = im.convert("RGB")
    w, h = img.size
    short = min(w, h)
    if short > MAX_FRAME_SIDE:
        scale = MAX_FRAME_SIDE / short
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    data = jpeg
    for _ in range(4):
        for quality in (75, 70, 65, 60, 55, 50, 45, 40):
            buf = BytesIO()
            img.save(buf, "JPEG", quality=quality)
            data = buf.getvalue()
            if len(data) <= MAX_FRAME_BYTES:
                return data
        # Still over the cap at q40 (very busy screen): shrink a step and retry.
        w, h = img.size
        img = img.resize((max(1, round(w * 0.8)), max(1, round(h * 0.8))), Image.Resampling.LANCZOS)
    return data


class DoubaoRealtimeBackend:
    max_fps = 2.0  # gateway cap for input_image_buffer.append, not adjustable
    burst_fps = 2.0
    audio_rate = AUDIO_RATE
    prefers_crops = False  # frames are whole; there is no crop item in the protocol
    vendor = "doubao"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None,
        base_url: str = DEFAULT_BASE_URL,
        voice: str = DEFAULT_VOICE,
        mute_after_s: float = 0.3,
        silence_ms: int | None = None,
        connect_timeout_s: float = 10.0,
        close_timeout_s: float = 1.0,
    ):
        if not api_key:
            raise ProviderError("no Doubao API key (set VOLC_API_KEY)")
        self.model = model or DEFAULT_MODEL
        self.name = f"{self.vendor}:{self.model}"
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self.voice = voice
        # The brain passes live_silence_ms: the quiet time before input is
        # muted and the model is told the user stopped talking.
        self.mute_after_s = silence_ms / 1000.0 if silence_ms is not None else mute_after_s
        self.connect_timeout_s = connect_timeout_s
        self.close_timeout_s = close_timeout_s
        self.frame_s = FRAME_S
        self._clock = time.monotonic
        self._ws = None
        self._cm = None
        self._lock = asyncio.Lock()
        self._audio: asyncio.Queue[bytes] = asyncio.Queue(maxsize=300)  # 6 s
        self._remainder = b""
        self._pacer_task: asyncio.Task | None = None
        self._last_frame_t = -1e9
        self._seq = 0
        self._got_closed = False
        self.session_id = ""
        self.speaking = False
        # Function-call batches: ids from the latest arguments.done event and
        # the answers collected so far (sent together once all ids answered).
        self._batch: list[str] = []
        self._results: dict[str, dict[str, Any]] = {}
        self._open_calls: list[str] = []
        self.frames_sent = 0
        self.audio_frames_sent = 0
        self.reconnects = 0
        self._text_streamed = False

    # ------------------------------------------------------------------ setup
    def url(self) -> str:
        if self.base_url.startswith("https://"):
            return "wss://" + self.base_url[len("https://") :]
        if self.base_url.startswith("http://"):
            return "ws://" + self.base_url[len("http://") :]
        return self.base_url

    def session_create(self, system: str, tools: Sequence[ToolSpec]) -> dict[str, Any]:
        session: dict[str, Any] = {
            "model": SESSION_MODEL,
            "instructions": system,
            "audio": {
                "input": {"format": {"type": "pcm", "rate": AUDIO_RATE}},
                "output": {
                    "format": {"type": "pcm_s16le", "rate": OUTPUT_RATE},
                    "voice": self.voice,
                    "speed": 0,
                    "loudness": 0,
                },
            },
        }
        if tools:
            session["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
                for t in tools
            ]
        return {
            "type": "session.create",
            "session": session,
            "extension": {"video": {"frame_format": "JPEG", "frame_rate": int(self.max_fps)}},
        }

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        url = self.url()
        headers = {"X-Api-Key": self._key}
        ssl_ctx = ssl.create_default_context(cafile=certifi.where()) if url.startswith("wss://") else None
        cm = connect(
            url,
            ssl=ssl_ctx,
            additional_headers=headers,
            max_size=16 << 20,
            proxy=ws_proxy(url),
        )
        try:
            self._ws = await cm.__aenter__()
        except Exception:
            self._cm = None
            raise
        self._cm = cm
        self._got_closed = False
        self._remainder = b""
        self._audio = asyncio.Queue(maxsize=300)
        self._last_frame_t = -1e9
        self._batch, self._results, self._open_calls = [], {}, []
        await self._send(self.session_create(system, tools))
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.connect_timeout_s
            while True:
                left = deadline - loop.time()
                if left <= 0:
                    raise ProviderError("Doubao session.created timed out")
                async with asyncio.timeout(left):
                    raw = await self._ws.recv()
                ev = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                kind = ev.get("type", "")
                if kind == "session.created":
                    self.session_id = str((ev.get("session") or {}).get("id", ""))
                    break
                if kind == "error":
                    raise ProviderError(f"Doubao session.create failed: {error_text(ev)}")
        except TimeoutError:
            raise ProviderError("Doubao session.create failed: session.created timed out") from None
        except ConnectionClosed as exc:
            code = exc.rcvd.code if exc.rcvd is not None else "lost"
            raise ProviderError(f"Doubao session.create failed: connection closed ({code})") from None
        self._pacer_task = asyncio.create_task(self._pacer())

    async def _send(self, payload: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None:
            raise ProviderError("Doubao Realtime WebSocket is not connected")
        text = json.dumps(payload, ensure_ascii=False)
        async with self._lock:
            await ws.send(text)

    # ------------------------------------------------------------------ audio
    def _split_frames(self, pcm16: bytes) -> list[bytes]:
        """Cut PCM16 into 640-byte (20 ms) frames, carrying the remainder to
        the next call so frame boundaries never drift."""
        buf = self._remainder + pcm16
        n = len(buf) // FRAME_BYTES
        frames = [buf[i * FRAME_BYTES : (i + 1) * FRAME_BYTES] for i in range(n)]
        self._remainder = buf[n * FRAME_BYTES :]
        return frames

    def _enqueue(self, frame: bytes) -> None:
        try:
            self._audio.put_nowait(frame)
        except asyncio.QueueFull:
            # The mic outran real time (or the socket stalled): drop the oldest
            # frame so the newest speech still gets through, never burst.
            try:
                self._audio.get_nowait()
            except asyncio.QueueEmpty:
                pass
            try:
                self._audio.put_nowait(frame)
            except asyncio.QueueFull:
                pass

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        """Queue mic audio (PCM16, any rate) as 16 kHz 20 ms frames; the pacer
        task sends them at real-time pace and handles mute keepalive."""
        if self._ws is None or self._pacer_task is None:
            raise ProviderError("Doubao Realtime WebSocket is not connected")
        chunk = resample_pcm16(pcm, rate, AUDIO_RATE)
        for frame in self._split_frames(chunk):
            self._enqueue(frame)

    async def _pacer(self) -> None:
        next_t = self._clock()
        last_audio = self._clock()
        muted = False
        while True:
            try:
                frame = self._audio.get_nowait()
            except asyncio.QueueEmpty:
                now = self._clock()
                if not muted and now - last_audio > self.mute_after_s:
                    muted = True
                    await self._send({"type": "input_audio_mute.commit"})
                try:
                    async with asyncio.timeout(0.02):
                        frame = await self._audio.get()
                except TimeoutError:
                    next_t = max(next_t, self._clock())
                    continue
            if muted:
                muted = False
                await self._send({"type": "input_audio_unmute.commit"})
            delay = next_t - self._clock()
            if delay > 0:
                await asyncio.sleep(delay)
            await self._send({"type": "input_audio_buffer.append", "audio": base64.b64encode(frame).decode("ascii")})
            self.audio_frames_sent += 1
            now = self._clock()
            next_t += self.frame_s
            if next_t < now - self.frame_s:
                next_t = now  # stalled: resync instead of bursting frames
            last_audio = now

    # ------------------------------------------------------------------ video
    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        if "crop" in frame.meta:
            return False  # crops are for per-image backends; this one takes whole frames
        if self._ws is None:
            return False
        gap = 1.0 / self.max_fps
        if self._clock() - self._last_frame_t < gap - 1e-3:
            return False  # gateway drops > 2 FPS; don't spend bandwidth on them
        try:
            jpeg = prepare_frame(frame.jpeg)
        except Exception:
            return False
        self._last_frame_t = self._clock()
        self._seq += 1
        await self._send(
            {
                "type": "input_image_buffer.append",
                "image": base64.b64encode(jpeg).decode("ascii"),
                "frame_id": f"frame_{self._seq}",
            }
        )
        self.frames_sent += 1
        return True

    # ------------------------------------------------------------------ input
    async def send_text(self, text: str) -> None:
        await self._send(
            {
                "type": "conversation.item.create",
                "items": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": text}],
                    }
                ],
            }
        )

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        """Answer one function call. Calls that arrived together in one
        `response.function_call_arguments.done` are answered together in one
        `conversation.item.create`; the server resumes once it has them all."""
        item = {
            "role": "tool",
            "call_id": call_id,
            "content": [{"type": "input_text", "text": json.dumps(result, ensure_ascii=False)}],
        }
        if call_id in self._open_calls:
            self._open_calls.remove(call_id)
        if self._batch and call_id in self._batch:
            self._results[call_id] = item
            if all(cid in self._results for cid in self._batch):
                items = [self._results.pop(cid) for cid in self._batch]
                self._batch = []
                await self._send({"type": "conversation.item.create", "items": items})
            return
        # A call from outside the current batch (or no batch): answer it now.
        self._results.pop(call_id, None)
        await self._send({"type": "conversation.item.create", "items": [item]})

    async def cancel(self) -> None:
        """Client-side interrupt: stop the current response on the server."""
        self.speaking = False
        await self._send({"type": "response.cancel"})

    # ------------------------------------------------------------------ output
    def _cancelled_calls(self) -> list[str]:
        ids = list(dict.fromkeys(self._open_calls + self._batch))
        for cid in ids:
            self._results.pop(cid, None)
        self._open_calls, self._batch = [], []
        return ids

    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            try:
                raw = await self._ws.recv()
            except ConnectionClosed as exc:
                code = exc.rcvd.code if exc.rcvd is not None else "lost"
                yield LiveEvent("error", text=f"closed ({code})")
                yield LiveEvent("closed")
                return
            try:
                ev = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
            except (ValueError, UnicodeDecodeError):
                continue
            for out in self._map_event(ev):
                yield out
                if out.kind == "closed":
                    return

    def _map_event(self, ev: dict[str, Any]) -> list[LiveEvent]:
        kind = ev.get("type", "")
        if kind == "response.output_text.delta":
            delta = ev.get("delta") or ev.get("text") or ""
            if delta:
                self._text_streamed = True
                return [LiveEvent("transcript_out", text=delta)]
            return []
        if kind == "response.output_text.done":
            # Some replies arrive only as the final text.
            text = ev.get("text") or ""
            if text and not self._text_streamed:
                return [LiveEvent("transcript_out", text=text)]
            return []
        if kind == "response.output_audio.delta":
            data = ev.get("delta") or ev.get("audio") or ""
            if not data:
                return []
            try:
                audio = base64.b64decode(data)
            except ValueError:
                return []
            return [LiveEvent("audio_out", audio=audio)] if audio else []
        if kind == "conversation.item.input_audio_transcription.delta":
            delta = ev.get("delta") or ev.get("text") or ""
            return [LiveEvent("transcript_in", text=delta)] if delta else []
        if kind == "conversation.item.input_audio_transcription.completed":
            text = ev.get("transcript") or ev.get("text") or ""
            return [LiveEvent("transcript_in", text=text, final=True)]
        if kind == "response.created":
            self.speaking = True
            self._text_streamed = False
            return []
        if kind == "response.canceled":
            self.speaking = False
            self._text_streamed = False
            out = [LiveEvent("interrupted")]
            ids = self._cancelled_calls()
            if ids:
                out.append(LiveEvent("tool_cancel", args={"ids": ids}))
            return out
        if kind == "response.done":
            self.speaking = False
            self._text_streamed = False
            out: list[LiveEvent] = []
            resp = ev.get("response") if isinstance(ev.get("response"), dict) else {}
            usage = ev.get("usage") or resp.get("usage")
            if isinstance(usage, dict):
                out.append(LiveEvent("usage", usage=usage_from(usage)))
            out.append(LiveEvent("turn_complete"))
            return out
        if kind == "response.function_call_arguments.done":
            return self._tool_calls(ev)
        if kind == "error":
            return [LiveEvent("error", text=error_text(ev))]
        if kind == "session.closed":
            self._got_closed = True
            return [LiveEvent("closed")]
        return []

    def _tool_calls(self, ev: dict[str, Any]) -> list[LiveEvent]:
        # The event carries `items` (several parallel calls may share one
        # event); accept a flat call_id/name/arguments shape too.
        raw_items = ev.get("items")
        items = raw_items if isinstance(raw_items, list) else [ev]
        batch: list[str] = []
        out: list[LiveEvent] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            call_id = str(item.get("call_id") or "")
            name = str(item.get("name") or "")
            if not call_id or not name:
                continue
            args = item.get("arguments")
            if args is None:
                args = item.get("output")
            if isinstance(args, str):
                try:
                    args = json.loads(args or "{}")
                except ValueError:
                    args = {"_raw": args}
            if not isinstance(args, dict):
                args = {}
            batch.append(call_id)
            if call_id not in self._open_calls:
                self._open_calls.append(call_id)
            out.append(LiveEvent("tool_call", call_id=call_id, name=name, args=args))
        if batch:
            self._batch = batch
            self._results = {}
        return out

    # ------------------------------------------------------------------- close
    async def close(self) -> None:
        task, self._pacer_task = self._pacer_task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        ws, self._ws = self._ws, None
        if ws is not None and not self._got_closed:
            try:
                async with asyncio.timeout(self.close_timeout_s):
                    await ws.send(json.dumps({"type": "session.close"}))
                loop = asyncio.get_running_loop()
                deadline = loop.time() + self.close_timeout_s
                while True:
                    left = deadline - loop.time()
                    if left <= 0:
                        break
                    async with asyncio.timeout(left):
                        raw = await ws.recv()
                    msg = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                    if msg.get("type") == "session.closed":
                        break
            except Exception:
                pass  # the graceful close is best effort; always release the socket
        cm, self._cm = self._cm, None
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass


def create(model: str, config, **kw) -> DoubaoRealtimeBackend:
    return DoubaoRealtimeBackend(
        model or DEFAULT_MODEL,
        api_key=config.api_key("doubao"),
        base_url=config.base_url("doubao") or DEFAULT_BASE_URL,
        **kw,
    )
