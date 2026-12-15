"""Fish Audio Realtime-1 Mini engine: status, session payload, tools, vision hook."""
from __future__ import annotations

import json

import pytest

from speech.voice import fish_live
from speech.voice.live_policy import LIVE_PERSONA, MissingLiveCredential


def test_status_reports_missing_key_without_raising(monkeypatch):
    monkeypatch.setattr(fish_live, "resolve_fish_api_key", lambda _s=None: ("", ""))
    st = fish_live.fish_live_status()
    assert st["available"] is False and "FISH_API_KEY" in st["reason"]
    assert st["model"] == "realtime-1-mini" and st["auth"] == "api_key"


def test_status_reports_key_and_model(monkeypatch):
    monkeypatch.setattr(fish_live, "resolve_fish_api_key", lambda _s=None: ("sk-fish-test", "FISH_API_KEY"))
    st = fish_live.fish_live_status({"fish_live": {"model": "realtime-1-mini", "voice": "v1"}})
    assert st["available"] is True and st["reason"] is None and st["voice"] == "v1"
    assert "sk-fish-test" not in str(st)


def test_session_update_has_fish_rates_tools_and_persona():
    upd = fish_live.build_fish_session_update()
    assert upd["type"] == "session.update"
    sess = upd["session"]
    assert sess["type"] == "realtime"
    assert sess["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 16000}
    assert sess["audio"]["output"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert "voice" not in sess["audio"]["output"]
    names = [t["name"] for t in sess["tools"]]
    for want in ("ask_hermes", "steer_hermes", "cancel_hermes", "look_at_view"):
        assert want in names
    assert all(t["type"] == "function" and t["parameters"]["type"] == "object" for t in sess["tools"])
    assert LIVE_PERSONA in sess["instructions"]
    assert "look_at_view" in sess["instructions"]


def test_voice_override_and_greeting_contract(monkeypatch):
    upd = fish_live.build_fish_session_update({"fish_live": {"voice": "cfg-voice"}}, voice="explicit-voice")
    assert upd["session"]["audio"]["output"]["voice"] == "explicit-voice"
    monkeypatch.setattr(fish_live, "resolve_fish_api_key", lambda _s=None: ("sk-fish-test", "FISH_API_KEY"))
    desc = fish_live.create_fish_live_session()
    assert desc["stream_path"] == "/api/audio/voice-live/fish/stream"
    assert desc["in_rate"] == 16000 and desc["out_rate"] == 24000
    assert desc["model"] == "realtime-1-mini" and desc["ticket"]
    assert "session_update" not in desc and "sk-fish-test" not in str(desc)


def test_session_creation_requires_a_key(monkeypatch):
    monkeypatch.setattr(fish_live, "resolve_fish_api_key", lambda _s=None: ("", ""))
    with pytest.raises(MissingLiveCredential):
        fish_live.create_fish_live_session()


def test_ticket_is_single_use_and_expires(monkeypatch):
    import time as _time
    from speech.voice import fish_live as fl

    monkeypatch.setattr(fl, "resolve_fish_api_key", lambda _s=None: ("sk-fish-test", "FISH_API_KEY"))
    fl._TICKETS.clear()
    desc = fl.create_fish_live_session()
    ticket = desc["ticket"]
    entry = fl._TICKETS[ticket]
    assert entry["api_key"] == "sk-fish-test" and entry["model"] == "realtime-1-mini"
    assert entry["session_update"]["type"] == "session.update"
    assert fl._pop_ticket(ticket) is not None
    assert fl._pop_ticket(ticket) is None  # second use refused
    assert fl._pop_ticket("nope") is None
    old = fl._mint_ticket({"type": "session.update"}, "k", "m")
    fl._TICKETS[old]["expires_at"] = _time.time() - 1
    assert fl._pop_ticket(old) is None
    assert fl.fish_ws_url("realtime-1-mini") == "wss://api.fish.audio/v1/realtime?model=realtime-1-mini"


def test_bridge_buffers_pre_ready_control_and_drops_pre_ready_audio(monkeypatch):
    import asyncio, json
    import websockets
    from websockets.asyncio.server import serve

    seen = {}

    async def handler(up):
        await up.send(json.dumps({"type": "session.created"}))
        seen["update"] = json.loads(await up.recv())
        await up.send(json.dumps({"type": "session.updated"}))
        seen["after_update"] = [json.loads(await up.recv()), json.loads(await up.recv())]
        await up.close()

    class _Client:
        def __init__(self):
            self.query_params = {"fish_ticket": "t1"}
            self.sent = []
            self.closed = False

        async def accept(self, subprotocol=None):
            return None

        async def receive_text(self):
            await asyncio.sleep(0.05)
            return json.dumps({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}})

        async def send_text(self, t):
            self.sent.append(json.loads(t))

        async def close(self, code=1000):
            self.closed = True

    async def run():
        async with serve(handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            monkeypatch.setenv("HERMES_LIVE_FISH_WS_BASE", f"ws://127.0.0.1:{port}/v1/realtime")
            fish_live._TICKETS["t1"] = {"session_update": {"type": "session.update", "session": {}},
                                        "api_key": "sk-test", "model": "realtime-1-mini",
                                        "expires_at": 9e18}
            c = _Client()
            await fish_live.bridge_fish_websocket(c, already_accepted=True)
            return c

    asyncio.run(run())
    assert seen["update"]["type"] == "session.update"
    types = [m["type"] for m in seen["after_update"]]
    assert "input_audio_buffer.append" not in types


def test_store_frame_keeps_latest_and_pick_prefers_source_or_newest():
    frames = {}
    fish_live._store_frame(frames, {"source": "camera", "image": "data:image/jpeg;base64,AAAA",
                                    "mime_type": "image/jpeg"})
    fish_live._store_frame(frames, {"source": "screen", "image": "data:image/png;base64,BBBB",
                                    "mime_type": "image/png"})
    frames["camera"]["at"] = 1.0
    frames["screen"]["at"] = 2.0
    assert fish_live._pick_frame(frames, "camera")["image"].endswith("AAAA")
    assert fish_live._pick_frame(frames, "screen")["image"].endswith("BBBB")
    assert fish_live._pick_frame(frames, "auto")["image"].endswith("BBBB")
    fish_live._store_frame(frames, {"source": "other", "image": "x", "mime_type": "image/jpeg"})
    assert "other" not in frames and set(frames) == {"camera", "screen"}
    fish_live._store_frame(frames, {"source": "camera", "image": "", "mime_type": "image/jpeg"})
    assert "camera" not in frames


def test_bridge_forwards_session_updated_and_answers_look_at_view(monkeypatch):
    import asyncio
    import json
    from websockets.asyncio.server import serve

    calls = []

    async def fake_describe(image_b64, mime_type="image/jpeg", question="", api_key=None, model=None):
        calls.append((image_b64, mime_type, question))
        return "A red mug on a desk."

    monkeypatch.setattr(fish_live, "describe_live_frame", fake_describe)
    seen = {"upstream_types": []}

    async def handler(up):
        await up.send(json.dumps({"type": "session.created"}))
        first = json.loads(await up.recv())
        seen["first"] = first
        await up.send(json.dumps({"type": "session.updated"}))
        # A normal delegation call alongside the vision call: only the vision call is consumed here.
        await up.send(json.dumps({"type": "response.output_item.added", "item": {
            "type": "function_call", "name": "ask_hermes", "call_id": "ah1"}}))
        await up.send(json.dumps({"type": "response.function_call_arguments.done", "call_id": "ah1",
                                  "name": "ask_hermes", "arguments": json.dumps({"request": "fix it"})}))
        await up.send(json.dumps({"type": "response.output_item.done", "item": {
            "type": "function_call", "name": "ask_hermes", "call_id": "ah1", "status": "completed"}}))
        await up.send(json.dumps({"type": "response.output_item.added", "item": {
            "type": "function_call", "name": "look_at_view", "call_id": "cv1"}}))
        await up.send(json.dumps({"type": "response.function_call_arguments.done", "call_id": "cv1",
                                  "name": "look_at_view",
                                  "arguments": json.dumps({"question": "what is this?", "source": "camera"})}))
        await up.send(json.dumps({"type": "response.output_item.done", "item": {
            "type": "function_call", "name": "look_at_view", "call_id": "cv1", "status": "completed"}}))
        while True:
            msg = json.loads(await up.recv())
            seen["upstream_types"].append(msg.get("type"))
            if msg.get("type") == "conversation.item.create" and msg.get("item", {}).get("call_id") == "cv1":
                seen["tool_output"] = json.loads(msg["item"]["output"])
                break
        await up.send(json.dumps({"type": "response.done", "response": {
            "id": "r1", "status": "completed",
            "output": [{"type": "function_call", "name": "ask_hermes", "call_id": "ah1"},
                       {"type": "function_call", "name": "look_at_view", "call_id": "cv1"}]}}))
        await up.close()

    class _Client:
        def __init__(self):
            self.query_params = {"fish_ticket": "t1"}
            self.sent = []
            self.closed = None
            self._release = asyncio.Event()
            self._n = 0

        async def accept(self, subprotocol=None):
            return None

        async def receive_text(self):
            self._n += 1
            if self._n == 1:
                return json.dumps({"type": "hermes.view.frame", "source": "camera",
                                   "image": "data:image/jpeg;base64,AAAA", "mime_type": "image/jpeg"})
            await self._release.wait()
            raise RuntimeError("closed")

        async def send_text(self, t):
            self.sent.append(json.loads(t))

        async def close(self, code=1000):
            self.closed = code
            self._release.set()

    async def run():
        async with serve(handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            monkeypatch.setenv("HERMES_LIVE_FISH_WS_BASE", f"ws://127.0.0.1:{port}/v1/realtime")
            fish_live._TICKETS.clear()
            fish_live._TICKETS["t1"] = {"session_update": {"type": "session.update", "session": {}},
                                        "api_key": "sk-test", "model": "realtime-1-mini",
                                        "vision_key": "gemini-test", "vision_model": "gemini-test-model",
                                        "expires_at": 9e18}
            c = _Client()
            await fish_live.bridge_fish_websocket(c, already_accepted=True)
            return c

    client = asyncio.run(run())
    sent_types = [m.get("type") for m in client.sent]
    assert seen["first"]["type"] == "session.update"
    assert "session.updated" not in seen["upstream_types"]
    assert "session.updated" in sent_types
    assert calls == [("data:image/jpeg;base64,AAAA", "image/jpeg", "what is this?")]
    assert seen["tool_output"] == {"description": "A red mug on a desk."}
    assert not any("look_at_view" in json.dumps(m) for m in client.sent)
    assert any(m.get("item", {}).get("name") == "ask_hermes" for m in client.sent)
    done = [m for m in client.sent if m.get("type") == "response.done"][-1]
    assert [i["name"] for i in done["response"]["output"]] == ["ask_hermes"]


def test_bridge_look_at_view_without_frame_returns_tool_error(monkeypatch):
    import asyncio
    import json
    from websockets.asyncio.server import serve

    async def fake_describe(*_a, **_kw):
        raise AssertionError("no frame: describe_live_frame must not be called")

    monkeypatch.setattr(fish_live, "describe_live_frame", fake_describe)
    seen = {}

    async def handler(up):
        await up.send(json.dumps({"type": "session.created"}))
        await up.recv()
        await up.send(json.dumps({"type": "session.updated"}))
        await up.send(json.dumps({"type": "response.function_call_arguments.done", "call_id": "cv2",
                                  "name": "look_at_view",
                                  "arguments": json.dumps({"question": "what?", "source": "auto"})}))
        await up.send(json.dumps({"type": "response.output_item.done", "item": {
            "type": "function_call", "name": "look_at_view", "call_id": "cv2", "status": "completed"}}))
        while True:
            msg = json.loads(await up.recv())
            if msg.get("type") == "conversation.item.create" and msg.get("item", {}).get("call_id") == "cv2":
                seen["output"] = json.loads(msg["item"]["output"])
                break
        await up.close()

    class _Client:
        def __init__(self):
            self.query_params = {"fish_ticket": "t2"}
            self.sent = []
            self.closed = None
            self._release = asyncio.Event()

        async def accept(self, subprotocol=None):
            return None

        async def receive_text(self):
            await self._release.wait()
            raise RuntimeError("closed")

        async def send_text(self, t):
            self.sent.append(json.loads(t))

        async def close(self, code=1000):
            self.closed = code
            self._release.set()

    async def run():
        async with serve(handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            monkeypatch.setenv("HERMES_LIVE_FISH_WS_BASE", f"ws://127.0.0.1:{port}/v1/realtime")
            fish_live._TICKETS.clear()
            fish_live._TICKETS["t2"] = {"session_update": {"type": "session.update", "session": {}},
                                        "api_key": "sk-test", "model": "realtime-1-mini", "expires_at": 9e18}
            c = _Client()
            await fish_live.bridge_fish_websocket(c, already_accepted=True)
            return c

    asyncio.run(run())
    assert "error" in seen["output"] and "camera" in seen["output"]["error"].lower()


def test_bridge_refuses_bad_ticket_and_closes_4401():
    import asyncio
    import json

    class _Client:
        def __init__(self):
            self.query_params = {"fish_ticket": "nope"}
            self.sent = []
            self.closed = None

        async def accept(self, subprotocol=None):
            return None

        async def receive_text(self):
            raise AssertionError("no upstream should be dialled")

        async def send_text(self, t):
            self.sent.append(json.loads(t))

        async def close(self, code=1000):
            self.closed = code

    c = _Client()
    fish_live._TICKETS.clear()
    asyncio.run(fish_live.bridge_fish_websocket(c, already_accepted=True))
    assert c.closed == 4401
    assert c.sent and c.sent[0]["error"]["code"] == "invalid_ticket"


def test_bridge_without_vision_key_reports_tool_error(monkeypatch):
    import asyncio
    import json
    from websockets.asyncio.server import serve

    async def fake_describe(*_a, **_kw):
        raise AssertionError("no vision credential: describe_live_frame must not be called")

    monkeypatch.setattr(fish_live, "describe_live_frame", fake_describe)
    seen = {}

    async def handler(up):
        await up.send(json.dumps({"type": "session.created"}))
        await up.recv()
        await up.send(json.dumps({"type": "session.updated"}))
        await up.send(json.dumps({"type": "response.function_call_arguments.done", "call_id": "cv4",
                                  "name": "look_at_view",
                                  "arguments": json.dumps({"question": "what?", "source": "camera"})}))
        await up.send(json.dumps({"type": "response.output_item.done", "item": {
            "type": "function_call", "name": "look_at_view", "call_id": "cv4", "status": "completed"}}))
        while True:
            msg = json.loads(await up.recv())
            if msg.get("type") == "conversation.item.create" and msg.get("item", {}).get("call_id") == "cv4":
                seen["output"] = json.loads(msg["item"]["output"])
                break
        await up.close()

    class _Client:
        def __init__(self):
            self.query_params = {"fish_ticket": "t4"}
            self.sent = []
            self._release = asyncio.Event()
            self._n = 0

        async def accept(self, subprotocol=None):
            return None

        async def receive_text(self):
            self._n += 1
            if self._n == 1:
                return json.dumps({"type": "hermes.view.frame", "source": "camera",
                                   "image": "data:image/jpeg;base64,AAAA", "mime_type": "image/jpeg"})
            await self._release.wait()
            raise RuntimeError("closed")

        async def send_text(self, t):
            self.sent.append(json.loads(t))

        async def close(self, code=1000):
            self._release.set()

    async def run():
        async with serve(handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            monkeypatch.setenv("HERMES_LIVE_FISH_WS_BASE", f"ws://127.0.0.1:{port}/v1/realtime")
            fish_live._TICKETS.clear()
            fish_live._TICKETS["t4"] = {"session_update": {"type": "session.update", "session": {}},
                                        "api_key": "sk-test", "model": "realtime-1-mini", "expires_at": 9e18}
            c = _Client()
            await fish_live.bridge_fish_websocket(c, already_accepted=True)
            return c

    asyncio.run(run())
    assert "Vision is not configured" in seen["output"]["error"]


def test_session_update_leaves_fish_turn_detection_at_its_default():
    """Fish Realtime-1 Mini stalls (response.created, no stream) with eagerness=low; keep its default."""
    upd = fish_live.build_fish_session_update()
    assert "turn_detection" not in upd["session"]["audio"]["input"]
    assert upd["session"]["audio"]["input"]["transcription"] == {}


def test_bridge_sends_the_turn_detection_free_session_update(monkeypatch):
    """The update the bridge actually puts on the wire (from POST /session's ticket) has no turn_detection."""
    import asyncio
    import json
    from websockets.asyncio.server import serve

    seen = {}

    async def handler(up):
        await up.send(json.dumps({"type": "session.created"}))
        seen["first"] = json.loads(await up.recv())
        await up.send(json.dumps({"type": "session.updated"}))
        await up.close()

    class _Client:
        def __init__(self, ticket: str):
            self.query_params = {"fish_ticket": ticket}
            self.sent = []

        async def accept(self, subprotocol=None):
            return None

        async def receive_text(self):
            await asyncio.sleep(5)
            raise RuntimeError("closed")

        async def send_text(self, t):
            self.sent.append(json.loads(t))

        async def close(self, code=1000):
            return None

    async def run():
        monkeypatch.setattr(fish_live, "resolve_fish_api_key", lambda _s=None: ("sk-fish-test", "FISH_API_KEY"))
        desc = fish_live.create_fish_live_session()
        async with serve(handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            monkeypatch.setenv("HERMES_LIVE_FISH_WS_BASE", f"ws://127.0.0.1:{port}/v1/realtime")
            await fish_live.bridge_fish_websocket(_Client(desc["ticket"]), already_accepted=True)

    asyncio.run(run())
    first = seen["first"]
    assert first["type"] == "session.update"
    sess = first["session"]
    assert "turn_detection" not in sess["audio"]["input"]
    assert sess["audio"]["input"] == {"format": {"type": "audio/pcm", "rate": 16000}, "transcription": {}}
    assert sess["audio"]["output"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert [t["name"] for t in sess["tools"]] == ["ask_hermes", "steer_hermes", "cancel_hermes", "look_at_view"]


def test_compat_status_presents_fish_under_grok_live():
    result = {
        "selected": "fish-live", "mode": "fish-live", "available": True, "reason": None,
        "model": "realtime-1-mini", "voice": "",
        "engines": {"fish-live": {"available": True, "reason": None, "model": "realtime-1-mini", "voice": "",
                                  "auth": "api_key", "credentials": {"subscription": False, "api_key": True},
                                  "source": "Fish Audio API key"},
                    "grok-live": {"available": False, "reason": "no xAI key", "model": "", "voice": ""}},
    }
    out = fish_live.compat_status(result)
    assert out["mode"] == "grok-live" and out["selected"] == "grok-live"
    assert out["engines"]["grok-live"]["available"] is True
    assert out["engines"]["grok-live"]["model"] == "realtime-1-mini"
    assert out["available"] is True and out["model"] == "realtime-1-mini"


def test_compat_session_is_grok_shaped_and_hides_vision_tool(monkeypatch):
    monkeypatch.setattr(fish_live, "resolve_fish_api_key", lambda _s=None: ("sk-fish-test", "FISH_API_KEY"))
    fish_live._TICKETS.clear()
    out = fish_live.create_compat_session("ws://hermes.test:9119")
    assert out["url"] == "ws://hermes.test:9119/api/audio/voice-live/fish/compat-stream"
    assert out["token"] and out["session_update"] == {"type": "session.update", "session": {}}
    assert "sk-fish-test" not in json.dumps(out)
    entry = fish_live._TICKETS[out["token"]]
    assert entry["api_key"] == "sk-fish-test"
    names = [t["name"] for t in entry["session_update"]["session"]["tools"]]
    assert "look_at_view" not in names and "ask_hermes" in names
    assert "look_at_view" not in entry["session_update"]["session"]["instructions"]


def test_compat_bridge_accepts_xai_subprotocol_and_translates_force_message(monkeypatch):
    import asyncio
    from websockets.asyncio.server import serve

    monkeypatch.setattr(fish_live, "resolve_fish_api_key", lambda _s=None: ("sk-fish-test", "FISH_API_KEY"))
    fish_live._TICKETS.clear()
    desc = fish_live.create_compat_session("ws://hermes.test:9119")
    ticket = desc["token"]
    seen = {"upstream": []}

    async def handler(up):
        await up.send(json.dumps({"type": "session.created"}))
        seen["update"] = json.loads(await up.recv())
        await up.send(json.dumps({"type": "session.updated"}))
        while True:
            try:
                seen["upstream"].append(json.loads(await asyncio.wait_for(up.recv(), 3)))
            except Exception:
                break

    class _WS:
        def __init__(self):
            self.headers = {"sec-websocket-protocol": f"xai-client-secret.{ticket}"}
            self.query_params = {}
            self.subprotocol = None
            self.sent = []
            self.msgs = [
                json.dumps({"type": "session.update", "session": {"instructions": "x"}}),
                json.dumps({"type": "conversation.item.create", "item": {
                    "type": "force_message", "role": "assistant", "interruptible": True,
                    "content": [{"type": "output_text", "text": "Say exactly: hi"}]}}),
                json.dumps({"type": "response.create"}),
                json.dumps({"type": "conversation.item.create", "item": {
                    "type": "message", "role": "system", "content": [{"type": "input_text", "text": "note"}]}}),
            ]
            self.i = 0

        async def accept(self, subprotocol=None):
            self.subprotocol = subprotocol

        async def receive_text(self):
            if self.i < len(self.msgs):
                self.i += 1
                if self.i == 2:
                    await asyncio.sleep(0.3)
                return self.msgs[self.i - 1]
            await asyncio.sleep(5)
            raise RuntimeError("closed")

        async def send_text(self, t):
            self.sent.append(json.loads(t))

        async def close(self, code=1000):
            return None

    async def run():
        async with serve(handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            monkeypatch.setenv("HERMES_LIVE_FISH_WS_BASE", f"ws://127.0.0.1:{port}/v1/realtime")
            ws = _WS()
            await fish_live.bridge_fish_websocket(ws, compat=True)
            return ws

    ws = asyncio.run(run())
    assert ws.subprotocol == f"xai-client-secret.{ticket}"
    sent = seen["upstream"]
    assert sent, "nothing reached the upstream"
    kinds = [m.get("type") for m in sent]
    created = [m for m in sent if m.get("type") == "conversation.item.create"]
    assert any("<system>Say this to the user now" in json.dumps(m) and "Say exactly: hi" in json.dumps(m) for m in created)
    assert any(m.get("type") == "response.create" for m in sent)
    # the client's own response.create right after the force_message was suppressed
    assert kinds.count("response.create") == 1
    # a system note is translated to a <system>-tagged user message
    assert any(m.get("item", {}).get("role") == "user" and "<system>note</system>" in json.dumps(m) for m in created)
