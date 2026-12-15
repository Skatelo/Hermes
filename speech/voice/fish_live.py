"""Fish Audio Realtime-1 Mini live voice engine (speech-to-speech, full duplex).

``voice.voice_chat_mode: fish-live`` gives the microphone and speaker to Fish Audio's
Realtime-1 Mini (wss://api.fish.audio/v1/realtime?model=realtime-1-mini). Hermes stays the
brain: the live model calls the same delegation tools as the other live engines, plus
``look_at_view`` for camera / shared-screen frames.

Server-authored, client-executed: Fish takes no per-user credential in the browser, so this
module resolves the profile's key and builds the exact ``session.update`` the backend bridge
sends to Fish once ``session.created`` arrives (see the ``/api/audio/voice-live/fish/stream``
WebSocket bridge). Format constants are the ones Fish locks on the first input append:
16 kHz PCM in, 24 kHz PCM out.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import secrets
import threading
import time
import urllib.parse
from typing import Any, Optional

import httpx
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import InvalidStatus

from agent.voice_turn_route import voice_instructions
from speech.voice.live_policy import (
    LIVE_PERSONA, gemini_function_declarations, history_brief, tool_guidance, voice_section,
)

logger = logging.getLogger(__name__)

FISH_LIVE_MODE = "fish-live"
DEFAULT_FISH_LIVE_MODEL = "realtime-1-mini"
FISH_WS_URL = "wss://api.fish.audio/v1/realtime?model=realtime-1-mini"
IN_RATE = 16000
OUT_RATE = 24000

NO_CREDENTIAL_REASON = "no Fish Audio API key (set FISH_API_KEY or voice.fish_live.api_key)"

_VISION_GUIDANCE = (
    "You can see the user's camera and shared screen, but only through the look_at_view tool. "
    "Whenever the user asks about what they are showing, what is on their screen, or refers to "
    "anything visible ('this', 'here', 'look'), call look_at_view with their question and the "
    "right source (camera or screen) before answering. Never read out markdown or URLs."
)

_RESULT_DELIVERY = (
    "The task's result arrives later as a \"[Task result]\" message; progress arrives as \"[Task "
    "status]\" and is for you only. Reply in plain conversational sentences in the user's language."
)

LOOK_AT_VIEW_TOOL = {
    "type": "function",
    "name": "look_at_view",
    "description": (
        "See what the user is showing right now: the latest camera frame or the latest shared-screen "
        "frame. Call this whenever the user asks about anything visible ('this', 'here', 'look', "
        "'what is on my screen') before answering."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "What to look at or answer about the image."},
            "source": {"type": "string", "enum": ["camera", "screen", "auto"],
                       "description": "camera = webcam, screen = shared screen, auto = newest frame."},
        },
        "required": ["question"],
    },
}


def _section(voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    section = (voice if voice is not None else voice_section()).get("fish_live")
    return section if isinstance(section, dict) else {}


def resolve_fish_api_key(section: Optional[dict[str, Any]] = None) -> tuple[str, str]:
    """``(api_key, source)`` from ``voice.fish_live.api_key`` then the profile secret scope."""
    cfg = section if section is not None else _section()
    inline = str(cfg.get("api_key") or "").strip() if isinstance(cfg, dict) else ""
    if inline:
        return inline, "voice.fish_live.api_key"
    from tools.tool_backend_helpers import resolve_provider_secret  # lazy: pulls the auth stack

    for name in ("FISH_API_KEY", "FISH_AUDIO_API_KEY"):
        if value := resolve_provider_secret(name, "fish"):
            return value, name
    return "", ""


def fish_live_status(voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Non-secret readiness verdict for the Fish live engine. Never returns the key."""
    section = _section(voice)
    api_key, _source = resolve_fish_api_key(section)
    return {
        "available": bool(api_key),
        "reason": None if api_key else NO_CREDENTIAL_REASON,
        "source": "Fish Audio API key" if api_key else None,
        "auth": "api_key",
        "credentials": {"subscription": False, "api_key": bool(api_key)},
        "model": str(section.get("model") or DEFAULT_FISH_LIVE_MODEL),
        "voice": str(section.get("voice") or ""),
    }


def _normalize_schema(node: Any) -> Any:
    """Lower-case every JSON-schema ``type`` (Gemini emits STRING/OBJECT/ARRAY; Fish wants lowercase)."""
    if isinstance(node, dict):
        return {k: (v.lower() if k == "type" and isinstance(v, str) else _normalize_schema(v))
                for k, v in node.items()}
    if isinstance(node, list):
        return [_normalize_schema(item) for item in node]
    return node


def fish_tools(include_vision: bool = True) -> list[dict[str, Any]]:
    """Delegation tools in OpenAI Realtime (Fish) shape, plus the vision tool."""
    declared = gemini_function_declarations()
    tools: list[dict[str, Any]] = []
    for decl in declared:
        name = str(decl.get("name") or "").strip()
        if not name:
            continue
        parameters = decl.get("parameters") or decl.get("parametersJsonSchema") or {"type": "object", "properties": {}}
        parameters = _normalize_schema(parameters if isinstance(parameters, dict) else {"type": "object", "properties": {}})
        parameters.setdefault("type", "object")
        parameters.setdefault("properties", {})
        tools.append({
            "type": "function",
            "name": name,
            "description": str(decl.get("description") or "")[:1024],
            "parameters": parameters,
        })
    if include_vision and not any(t["name"] == LOOK_AT_VIEW_TOOL["name"] for t in tools):
        tools.append(LOOK_AT_VIEW_TOOL)
    return tools


def build_fish_instructions(section: Optional[dict[str, Any]] = None,
                            history: Optional[list[Any]] = None, *,
                            include_vision: bool = True) -> str:
    cfg = section if section is not None else _section()
    extras = (
        voice_instructions(voice_section()),
        str(cfg.get("instructions") or "").strip() if isinstance(cfg, dict) else "",
    )
    parts = [LIVE_PERSONA, *([_VISION_GUIDANCE] if include_vision else []), tool_guidance(_RESULT_DELIVERY)]
    parts.extend(extra[:4000] for extra in extras if extra)
    prior = history_brief(history)
    if prior:
        parts.append(prior)
    return "\n\n".join(parts)


def build_fish_session_update(
    section: Optional[dict[str, Any]] = None,
    *,
    model: Optional[str] = None,
    voice: Optional[str] = None,
    history: Optional[list[Any]] = None,
    include_vision: bool = True,
) -> dict[str, Any]:
    """The ``session.update`` event the bridge sends after Fish's ``session.created``."""
    cfg = section if section is not None else _section()
    audio: dict[str, Any] = {
        "input": {
            "format": {"type": "audio/pcm", "rate": IN_RATE},
            # No turn_detection here: Fish's session.created default (semantic_vad, eagerness auto)
            # applies. Sending eagerness "low" made Realtime-1 Mini create a response and then never
            # stream it (verified live: response.created, then silence; default streams in ~0.5 s).
            "transcription": {},
        },
        "output": {"format": {"type": "audio/pcm", "rate": OUT_RATE}},
    }
    resolved_voice = str(voice or cfg.get("voice") or "").strip()
    if resolved_voice:
        audio["output"]["voice"] = resolved_voice
    return {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "instructions": build_fish_instructions(cfg, history=history, include_vision=include_vision),
            "tools": fish_tools(include_vision=include_vision),
            "audio": audio,
            "fish": {"no_backchannel": True},
        },
    }


def _vision_config(section: dict[str, Any]) -> tuple[str, str]:
    """(api_key, model) for server-side frame reading, resolved under the minting profile scope."""
    from speech.voice import gemini_live

    key, _source = gemini_live.resolve_gemini_live_api_key()
    model = str(section.get("vision_model") or "").strip() or _VISION_MODEL
    return key, model


def create_fish_live_session(history: Optional[list[Any]] = None, *,
                             model: Optional[str] = None, voice: Optional[str] = None) -> dict[str, Any]:
    """Connection descriptor for the renderer: stream through the Hermes backend bridge.

    The key never reaches the client; the renderer opens ``stream_path`` on the Hermes origin
    (mobile web and Desktop share it) and sends PCM per ``in_rate`` / plays ``out_rate``.
    """
    section = _section()
    api_key, _source = resolve_fish_api_key(section)
    if not api_key:
        from speech.voice.live_policy import MissingLiveCredential
        raise MissingLiveCredential(f"Fish Live needs a Fish Audio API key: {NO_CREDENTIAL_REASON}")
    update = build_fish_session_update(section, model=model, voice=voice, history=history)
    resolved_model = str(model or section.get("model") or DEFAULT_FISH_LIVE_MODEL).strip()
    resolved_voice = str((update["session"]["audio"]["output"] or {}).get("voice") or "")
    vision_key, vision_model = _vision_config(section)
    ticket = _mint_ticket(update, api_key, resolved_model, vision_key=vision_key, vision_model=vision_model)
    return {
        "ticket": ticket,
        "transport": "hermes-ws",
        "stream_path": "/api/audio/voice-live/fish/stream",
        "model": resolved_model,
        "voice": resolved_voice,
        "in_rate": IN_RATE,
        "out_rate": OUT_RATE,
    }


# --------------------------------------------------------------------------------------------
# Server-side bridge: the renderer never holds the Fish key. ``.../session`` mints a single-use
# ticket; the bridge redeems it, connects to Fish, sends the server-locked session.update on
# ``session.created`` and forwards events/audio.
# --------------------------------------------------------------------------------------------
_TICKETS: dict[str, dict[str, Any]] = {}
_TICKET_LOCK = threading.Lock()
_TICKET_TTL = 90.0
_MAX_TICKETS = 64


def _sweep_tickets(now: float) -> None:
    for key in [k for k, v in _TICKETS.items() if v["expires_at"] <= now]:
        _TICKETS.pop(key, None)


def fish_ws_url(model: str) -> str:
    """Upstream Fish WS URL for ``model`` (HERMES_LIVE_FISH_WS_BASE points tests at a fake server)."""
    base_url = os.environ.get("HERMES_LIVE_FISH_WS_BASE") or "wss://api.fish.audio/v1/realtime"
    return f"{base_url}?model={urllib.parse.quote(str(model or DEFAULT_FISH_LIVE_MODEL), safe='')}"


def _mint_ticket(session_update: dict[str, Any], api_key: str, model: str, *,
                 vision_key: str = "", vision_model: str = "") -> str:
    now = time.time()
    ticket = secrets.token_urlsafe(24)
    with _TICKET_LOCK:
        _sweep_tickets(now)
        if len(_TICKETS) >= _MAX_TICKETS:
            _TICKETS.pop(min(_TICKETS, key=lambda k: _TICKETS[k]["expires_at"]), None)
        _TICKETS[ticket] = {"session_update": session_update, "api_key": api_key, "model": model,
                            "vision_key": vision_key, "vision_model": vision_model or _VISION_MODEL,
                            "expires_at": now + _TICKET_TTL}
    return ticket


def _pop_ticket(ticket: str) -> Optional[dict[str, Any]]:
    with _TICKET_LOCK:
        _sweep_tickets(time.time())
        return _TICKETS.pop(ticket or "", None)


async def _safe_send(ws: Any, text: str) -> None:
    try:
        await ws.send_text(text)
    except Exception:
        pass


def _store_frame(frames: dict[str, dict[str, Any]], msg: dict[str, Any]) -> None:
    source = str(msg.get("source") or "").strip().lower()
    if source not in ("camera", "screen"):
        return
    image = str(msg.get("image") or "").strip()
    if not image or len(image) > 8 * 1024 * 1024:
        frames.pop(source, None)
        return
    mime = str(msg.get("mime_type") or "image/jpeg").strip().lower()
    if mime not in _ALLOWED_MIMES:
        return
    frames[source] = {"image": image, "mime_type": mime, "at": time.time()}


def _pick_frame(frames: dict[str, dict[str, Any]], source: str) -> Optional[dict[str, Any]]:
    if source in ("camera", "screen"):
        return frames.get(source)
    if not frames:
        return None
    return max(frames.values(), key=lambda frame: frame.get("at", 0.0))


def _is_vision_tool_item(item: Any) -> bool:
    return (isinstance(item, dict) and item.get("type") == "function_call"
            and item.get("name") == LOOK_AT_VIEW_TOOL["name"])


def compat_status(result: dict[str, Any]) -> dict[str, Any]:
    """Present Fish under the ``grok-live`` row for a Desktop build that has no fish-live engine."""
    fish = (result.get("engines") or {}).get("fish-live") or {}
    out = dict(result)
    out["selected"] = "grok-live" if result.get("selected") == "fish-live" else result.get("selected")
    out["mode"] = "grok-live"
    out["available"] = bool(fish.get("available"))
    out["reason"] = fish.get("reason")
    out["source"] = fish.get("source")
    out["model"] = fish.get("model") or DEFAULT_FISH_LIVE_MODEL
    out["voice"] = fish.get("voice") or ""
    out["engines"] = {**(result.get("engines") or {}), "grok-live": dict(fish)}
    return out


def create_compat_session(ws_base: str, history: Optional[list[Any]] = None) -> dict[str, Any]:
    """Legacy ``grok-live`` session shape backed by Fish (unmodified Desktop: token + url + session_update)."""
    from speech.voice.live_policy import MissingLiveCredential
    section = _section()
    api_key, _source = resolve_fish_api_key(section)
    if not api_key:
        raise MissingLiveCredential(f"Fish Live needs a Fish Audio API key: {NO_CREDENTIAL_REASON}")
    update = build_fish_session_update(section, history=history, include_vision=False)
    resolved_model = str(section.get("model") or DEFAULT_FISH_LIVE_MODEL).strip()
    resolved_voice = str((update["session"].get("audio") or {}).get("output", {}).get("voice") or "")
    ticket = _mint_ticket(update, api_key, resolved_model, vision_key="", vision_model="")
    return {
        "token": ticket,
        "url": f"{ws_base.rstrip('/')}/api/audio/voice-live/fish/compat-stream",
        "session_update": {"type": "session.update", "session": {}},
        "model": resolved_model,
        "voice": resolved_voice,
    }


async def bridge_fish_websocket(ws: Any, *, already_accepted: bool = False, compat: bool = False) -> None:
    """FastAPI WebSocket endpoint body: one authenticated Fish session per ticket.

    Client → bridge: Fish Realtime client events (forwarded), plus two Hermes-only control
    messages the bridge consumes and never forwards: ``hermes.view.frame`` (the newest camera or
    shared-screen image, ``source`` + ``image`` data URL) and ``hermes.view.clear``.
    The ``look_at_view`` tool call is answered here, server-side: the key-bearing bridge runs
    Gemini vision over the newest frame and returns the description to Fish as a tool result.
    """
    sub = ""
    if compat:
        protos = [x.strip() for x in (ws.headers.get("sec-websocket-protocol") or "").split(",") if x.strip()]
        sub = next((x for x in protos if x.startswith("xai-client-secret.")), "")
        entry = _pop_ticket(sub.split("xai-client-secret.", 1)[1]) if sub else None
        if not already_accepted:
            await ws.accept(subprotocol=sub or None)
    else:
        entry = _pop_ticket(ws.query_params.get("fish_ticket") or "")
        if not already_accepted:
            await ws.accept(subprotocol=getattr(ws, "_hermes_ws_subprotocol", None))

    async def _err(code: str, message: str) -> None:
        await _safe_send(ws, json.dumps({"type": "error", "error": {"code": code, "message": message}}))
    if entry is None:
        await _err("invalid_ticket", "missing, used or expired session ticket")
        await ws.close(code=4401)
        return
    api_key = str(entry.get("api_key") or "")
    if not api_key:
        await _err("missing_key", NO_CREDENTIAL_REASON)
        await ws.close(code=1011)
        return
    try:
        async with ws_connect(fish_ws_url(str(entry.get("model") or DEFAULT_FISH_LIVE_MODEL)),
                              additional_headers={"Authorization": f"Bearer {api_key}"},
                              open_timeout=15, ping_interval=20, max_size=8 * 1024 * 1024) as up:
            ready = asyncio.Event()
            pending: list[dict[str, Any]] = []  # bounded pre-ready control messages (greeting, notes)
            last_auto = [0.0]  # compat: when the bridge answered a force_message with its own response.create
            frames: dict[str, dict[str, Any]] = {}
            vision_calls: set[str] = set()
            pending_vision: dict[str, dict[str, Any]] = {}
            completed_vision: dict[str, dict[str, Any]] = {}
            answered_vision: set[str] = set()
            vision_tasks: set[asyncio.Task] = set()
            send_lock = asyncio.Lock()
            vision_key = str(entry.get("vision_key") or "")
            vision_model = str(entry.get("vision_model") or _VISION_MODEL)

            def spawn_vision(payload: dict[str, Any]) -> None:
                task = asyncio.create_task(answer_vision(payload))
                vision_tasks.add(task)
                task.add_done_callback(vision_tasks.discard)

            def maybe_answer_vision(call_id: str) -> None:
                """Run the vision tool once both its completed item and its arguments are in, once per call."""
                done = completed_vision.get(call_id)
                if not done or call_id in answered_vision:
                    return
                merged = {**pending_vision.get(call_id, {}), **done}
                if "arguments" not in merged:
                    return
                answered_vision.add(call_id)
                pending_vision.pop(call_id, None)
                spawn_vision(merged)

            async def send_up(payload: dict[str, Any]) -> None:
                async with send_lock:
                    await up.send(json.dumps(payload))

            async def answer_vision(event: dict[str, Any]) -> None:
                raw_args = event.get("arguments")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except ValueError:
                    parsed = {}
                if not isinstance(parsed, dict):
                    parsed = {}
                question = str(parsed.get("question") or "").strip()
                source = str(parsed.get("source") or "auto").strip().lower()
                frame = _pick_frame(frames, source)
                if frame is None:
                    output: dict[str, Any] = {
                        "error": "No camera or screen frame is being shared; ask the user to turn on the camera or share their screen.",
                    }
                elif not vision_key:
                    output = {"error": "Vision is not configured for this session (set GEMINI_API_KEY or GOOGLE_API_KEY)."}
                else:
                    try:
                        output = {"description": await describe_live_frame(
                            frame["image"], frame["mime_type"], question,
                            api_key=vision_key, model=vision_model)}
                    except Exception as exc:  # a failed read reaches Fish as a tool error, not a dead call
                        output = {"error": f"Could not read the shared view: {str(exc)[:200]}"}
                try:
                    await send_up({"type": "conversation.item.create", "item": {
                        "type": "function_call_output", "call_id": str(event.get("call_id") or ""),
                        "output": json.dumps(output)}})
                except Exception:
                    pass

            async def client_pump() -> None:
                try:
                    while True:
                        raw = await ws.receive_text()
                        try:
                            msg = json.loads(raw)
                        except ValueError:
                            continue
                        if not isinstance(msg, dict):
                            continue
                        kind = msg.get("type")
                        if kind == "hermes.view.frame":
                            _store_frame(frames, msg)
                            continue
                        if kind == "hermes.view.clear":
                            frames.pop(str(msg.get("source") or "").strip().lower(), None)
                            continue
                        if compat and kind == "conversation.item.create":
                            item = msg.get("item") if isinstance(msg.get("item"), dict) else {}
                            if item.get("type") == "force_message":
                                text = ""
                                for part in item.get("content") or []:
                                    if isinstance(part, dict) and part.get("text"):
                                        text = str(part["text"])
                                        break
                                body = {"type": "conversation.item.create", "item": {
                                    "type": "message", "role": "user",
                                    "content": [{"type": "input_text",
                                                 "text": f"<system>Say this to the user now, word for word, then stop: {text}</system>"}]}}
                                create = {"type": "response.create"}
                                if ready.is_set():
                                    await send_up(body)
                                    await send_up(create)
                                elif len(pending) < 6:
                                    pending.extend([body, create])
                                last_auto[0] = time.time()
                                continue
                            if item.get("type") == "message" and str(item.get("role") or "").lower() == "system":
                                parts = item.get("content") or []
                                txt = " ".join(str(x.get("text") or "") for x in parts if isinstance(x, dict))
                                msg = {"type": "conversation.item.create", "item": {
                                    "type": "message", "role": "user",
                                    "content": [{"type": "input_text", "text": f"<system>{txt}</system>"}]}}
                        if compat and kind == "response.create" and time.time() - last_auto[0] < 2.0:
                            continue  # already answered this turn on the client's behalf
                        if kind == "session.update":
                            continue  # session is locked server-side
                        if not ready.is_set():
                            # Audio would lock Fish's input format before session.updated; drop it.
                            # Control messages (greeting, earlier notes) are buffered and flushed once ready.
                            if kind != "input_audio_buffer.append" and len(pending) < 8:
                                pending.append(msg)
                            continue
                        await send_up(msg)
                except Exception:
                    return

            async def upstream_pump() -> None:
                try:
                    async for raw in up:
                        try:
                            ev = json.loads(raw)
                        except ValueError:
                            continue
                        if not isinstance(ev, dict):
                            continue
                        kind = ev.get("type")
                        if kind == "session.created":
                            await send_up(entry["session_update"])
                            continue
                        if kind == "session.updated":
                            while pending:  # drain before opening the gate so buffered items keep their order
                                await send_up(pending.pop(0))
                            ready.set()
                            # falls through: the renderer waits for session.updated to start the call
                        if kind == "response.output_item.added" and _is_vision_tool_item(ev.get("item")):
                            call_id = str(ev["item"].get("call_id") or "")
                            if call_id:
                                vision_calls.add(call_id)
                            continue
                        if kind == "response.function_call_arguments.delta" and (
                                ev.get("name") == LOOK_AT_VIEW_TOOL["name"]
                                or str(ev.get("call_id") or "") in vision_calls):
                            continue
                        if kind == "response.function_call_arguments.done" and ev.get("name") == LOOK_AT_VIEW_TOOL["name"]:
                            call_id = str(ev.get("call_id") or "")
                            if call_id:
                                vision_calls.add(call_id)
                                pending_vision[call_id] = ev
                                maybe_answer_vision(call_id)
                            continue
                        if kind == "response.output_item.done" and _is_vision_tool_item(ev.get("item")):
                            item = ev["item"]
                            call_id = str(item.get("call_id") or "")
                            if call_id:
                                vision_calls.add(call_id)
                            # Only a completed function call runs; an interrupted one is dropped.
                            if call_id and str(item.get("status") or "") in ("", "completed"):
                                completed_vision[call_id] = item
                                maybe_answer_vision(call_id)
                            continue
                        if kind in ("conversation.item.added", "conversation.item.done") and _is_vision_tool_item(ev.get("item")):
                            continue
                        if kind == "response.done":
                            response = ev.get("response")
                            if isinstance(response, dict) and isinstance(response.get("output"), list):
                                response_ok = str(response.get("status") or "") in ("", "completed")
                                for item in response["output"]:
                                    if response_ok and _is_vision_tool_item(item) and item.get("call_id") \
                                            and str(item.get("status") or "completed") in ("", "completed"):
                                        completed_vision.setdefault(str(item["call_id"]), item)
                                        maybe_answer_vision(str(item["call_id"]))
                                response["output"] = [item for item in response["output"]
                                                      if not _is_vision_tool_item(item)]
                            raw = json.dumps(ev)
                        await _safe_send(ws, raw if isinstance(raw, str) else raw.decode("utf-8", "replace"))
                except Exception:
                    return

            tasks = [asyncio.create_task(client_pump()), asyncio.create_task(upstream_pump())]
            try:
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in tasks:
                    task.cancel()
                pending_tasks = list(vision_tasks)
                for task in pending_tasks:
                    task.cancel()
                await asyncio.gather(*tasks, *pending_tasks, return_exceptions=True)
    except InvalidStatus as exc:
        status = exc.response.status_code
        code = {402: "insufficient_balance", 403: "insufficient_scope", 401: "invalid_key",
                429: "concurrency_limit"}.get(status, f"http_{status}")
        msg = ("Fish Audio API credit is empty (add credit to the Fish Audio wallet)"
               if status == 402 else f"Fish Audio refused the connection (HTTP {status})")
        await _err(code, msg)
    except Exception as exc:
        with contextlib.suppress(Exception):
            await _err("upstream_error", f"{type(exc).__name__}: {str(exc)[:200]}")
    finally:
        try:
            await ws.close()
        except Exception:
            pass


_ALLOWED_MIMES = ("image/jpeg", "image/png", "image/webp")
_MAX_FRAME_BYTES = 4 * 1024 * 1024
_VISION_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
_VISION_MODEL = "gemini-3-flash-preview"


async def describe_live_frame(image_b64: str, mime_type: str = "image/jpeg", question: str = "",
                              api_key: Optional[str] = None, model: Optional[str] = None) -> str:
    """Validate one camera/screen frame and describe it with Gemini vision (key in a header)."""
    from speech.voice.live_policy import MissingLiveCredential

    raw = str(image_b64 or "").strip()
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    if not raw:
        raise ValueError("image_b64 is required")
    mime = str(mime_type or "image/jpeg").strip().lower()
    if mime not in _ALLOWED_MIMES:
        raise ValueError(f"unsupported mime_type: {mime[:30]}")
    try:
        data = base64.b64decode(raw, validate=True)
    except Exception:
        raise ValueError("image_b64 is not valid base64") from None
    if not data:
        raise ValueError("image_b64 is empty")
    if len(data) > _MAX_FRAME_BYTES:
        raise ValueError("image is too large (max 4 MiB)")

    if api_key is None:
        from speech.voice import gemini_live
        api_key, _source = gemini_live.resolve_gemini_live_api_key()
    if not api_key:
        raise MissingLiveCredential("Gemini vision is not configured (GOOGLE_API_KEY / GEMINI_API_KEY)")

    body = {
        "contents": [{"role": "user", "parts": [
            {"inline_data": {"mime_type": mime, "data": raw}},
            {"text": str(question or "").strip() or "Describe what you see in one or two short sentences."},
        ]}],
        "generationConfig": {"maxOutputTokens": 600, "temperature": 0.2, "thinkingConfig": {"thinkingBudget": 0}},
    }
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(_VISION_URL.format(model=model or _VISION_MODEL), json=body,
                                     headers={"x-goog-api-key": api_key})
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Gemini vision request failed: {type(exc).__name__}") from None
    try:
        payload = resp.json()
    except ValueError:
        raise RuntimeError(f"Gemini vision returned a non-JSON body (HTTP {resp.status_code})") from None
    if resp.status_code != 200:
        err = (payload.get("error") or {}).get("message") or f"HTTP {resp.status_code}"
        raise RuntimeError(f"Gemini vision failed: {str(err)[:200]}")
    parts = ((payload.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    return " ".join(str(p.get("text") or "") for p in parts).strip() or "Vision returned no description."
