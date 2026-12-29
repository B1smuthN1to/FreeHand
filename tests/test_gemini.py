"""Google Gemini Developer API (/v1beta generateContent / streamGenerateContent?alt=sse) against scripted fakes."""
from __future__ import annotations

import base64
import io
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest

from fake_providers import FakeGemini
from fakes import SERVER_POLL_INTERVAL, load_runtime, make_session, meta, transcript
from freehand import cli, session, ui
from freehand.runtime import compaction, imagefiles, providers

PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def gemini_session(tmp_path, url, monkeypatch, **cfg):
    monkeypatch.setenv("FH_GEMINI_KEY", "gem-secret-test")
    cfg = {"model": "gemini-4-neon", **cfg}
    return make_session(
        tmp_path,
        url + "/v1beta",
        provider="gemini",
        api_key_env="FH_GEMINI_KEY",
        pricing_per_token=None,
        **cfg,
    )


def _stub_agent(model="gemini-4-neon", api_base="https://generativelanguage.googleapis.com/v1beta",
                items=None, effort="high", summary=None, extra=None, send_reasoning="auto",
                max_output_tokens=None):
    events = []
    return SimpleNamespace(
        cfg={
            "model": model,
            "api_base": api_base,
            "reasoning_effort": effort,
            "reasoning_summary": summary,
            "request_extra": extra,
            "send_reasoning": send_reasoning,
            "max_output_tokens": max_output_tokens,
        },
        prompt="system rules",
        tools=[{
            "name": "bash",
            "description": "run bash",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
                "additionalProperties": False,
            },
        }],
        items=items if items is not None else [{"role": "user", "parts": [{"text": "hi"}]}],
        _on_stream=lambda kind, data: events.append((kind, data)),
        events=events,
        h=None,
    )


def test_gemini_loop_streams_thought_signatures_parallel_tools_and_usage(tmp_path, monkeypatch):
    def check_second(body):
        assert body["systemInstruction"] == {"parts": [{"text": body["systemInstruction"]["parts"][0]["text"]}]}
        assert body["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["additionalProperties"] is False
        contents = body["contents"]
        model_turn = next(c for c in contents if c["role"] == "model")
        assert model_turn["parts"][0] == {"text": "Let me inspect.", "thought": True, "thoughtSignature": "sig-t"}
        assert model_turn["parts"][1]["thoughtSignature"] == "sig-1"
        assert model_turn["parts"][2]["functionCall"]["id"] == "fc-2"
        # Parallel tool results stored as separate transcript items must merge into one user turn on the wire.
        idx = contents.index(model_turn)
        fr_turn = contents[idx + 1]
        assert fr_turn["role"] == "user"
        assert [p["functionResponse"]["id"] for p in fr_turn["parts"]] == ["fc-1", "fc-2"]
        assert [p["functionResponse"]["name"] for p in fr_turn["parts"]] == ["bash", "bash"]
        assert "one" in fr_turn["parts"][0]["functionResponse"]["response"]["output"]
        assert "two" in fr_turn["parts"][1]["functionResponse"]["response"]["output"]
        return {"parts": [{"text": "both printed"}]}

    srv = FakeGemini([
        {"parts": [
            {"text": "Let me inspect.", "thought": True, "thoughtSignature": "sig-t"},
            {"functionCall": {"id": "fc-1", "name": "bash", "args": {"command": "echo one"}},
             "thoughtSignature": "sig-1"},
            {"functionCall": {"id": "fc-2", "name": "bash", "args": {"command": "echo two"}}},
        ]},
        check_second,
    ])
    try:
        h = gemini_session(tmp_path, srv.url, monkeypatch, reasoning_effort="xhigh", reasoning_summary="auto")
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()

    assert srv.paths[0] == "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse"
    assert srv.headers[0]["x-goog-api-key"] == "gem-secret-test"
    assert "authorization" not in srv.headers[0]
    assert "key=" not in srv.paths[0]
    assert srv.requests[0]["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "XHIGH",
        "includeThoughts": True,
    }
    m = meta(h)
    assert m["status"] == "done" and m["finish_summary"] == "both printed"
    assert m["input_tokens"] == 2001 and m["cached_tokens"] == 1600
    assert m["output_tokens"] == 60 and m["reasoning_tokens"] == 20
    # Transcript keeps separate tool result items and the original thought signature.
    items = transcript(h)
    assert len([i for i in items if i["role"] == "user"
                and all("functionResponse" in p for p in i["parts"])]) == 2
    assert cli._tool_outputs(items, providers.GEMINI) == [
        p["functionResponse"]["response"]["output"]
        for i in items if i["role"] == "user" for p in i["parts"] if "functionResponse" in p
    ]


def test_gemini_non_stream_and_fallback_json(tmp_path, monkeypatch):
    srv = FakeGemini([("json", {"parts": [{"text": "json ok"}]})])
    try:
        h = gemini_session(tmp_path, srv.url, monkeypatch, stream=False, reasoning_effort="low")
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert srv.paths[0] == "/v1beta/models/gemini-4-neon:generateContent"
    assert srv.requests[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}
    assert meta(h)["finish_summary"] == "json ok"


def test_gemini_25_uses_thinking_budget_and_strips_call_ids_on_wire(tmp_path, monkeypatch):
    def check_no_ids(body):
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 8192}
        model_turn = next(c for c in body["contents"] if c["role"] == "model")
        fr_turn = next(c for c in body["contents"] if c["role"] == "user"
                       and all("functionResponse" in p for p in c["parts"]))
        assert "id" not in model_turn["parts"][0]["functionCall"]
        assert "id" not in fr_turn["parts"][0]["functionResponse"]
        assert fr_turn["parts"][0]["functionResponse"]["name"] == "bash"
        return {"parts": [{"text": "2.5 ok"}]}

    srv = FakeGemini([
        {"parts": [{"functionCall": {"name": "bash", "args": {"command": "echo hi"}}}]},
        check_no_ids,
    ], model="gemini-2.5-pro")
    try:
        h = gemini_session(tmp_path, srv.url, monkeypatch, model="models/gemini-2.5-pro", reasoning_effort="medium")
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert srv.paths[0] == "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    assert meta(h)["finish_summary"] == "2.5 ok"


def test_gemini_thinking_config_modes_and_request_extra_merge():
    p = providers.Gemini()
    assert "thinkingConfig" not in p.body(_stub_agent("gemini-2.0-flash", effort="high")).get("generationConfig", {})
    assert "thinkingConfig" not in p.body(_stub_agent("gemini-4-neon", effort="none")).get("generationConfig", {})
    assert p.body(_stub_agent("gemini-2.5-flash", effort="none"))["generationConfig"]["thinkingConfig"] == {
        "thinkingBudget": 0,
    }
    assert "thinkingConfig" not in p.body(_stub_agent("gemini-2.5-pro", effort="none")).get("generationConfig", {})
    assert p.body(_stub_agent("gemini-4-carbon", effort="max"))["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "HIGH",
    }
    merged = p.body(_stub_agent("gemini-4-neon", effort="high", max_output_tokens=2048,
                                extra={"generationConfig": {"temperature": 0.2}}))
    assert merged["generationConfig"] == {
        "maxOutputTokens": 2048,
        "thinkingConfig": {"thinkingLevel": "HIGH"},
        "temperature": 0.2,
    }


def test_gemini_stream_coalesces_text_keeps_empty_signature_part_and_detects_errors():
    p = providers.Gemini()
    agent = _stub_agent()
    stream = io.BytesIO(b"".join(
        f"data: {json.dumps(c)}\n\n".encode()
        for c in [
            {"candidates": [{"content": {"parts": [{"text": "think ", "thought": True}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "more", "thought": True, "thoughtSignature": "sig-r"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "hel"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "lo"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "", "thoughtSignature": "sig-end"}]}}]},
            {"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}],
             "modelVersion": "gemini-4-neon",
             "usageMetadata": {"promptTokenCount": 10, "toolUsePromptTokenCount": 5,
                               "cachedContentTokenCount": 3, "candidatesTokenCount": 7, "thoughtsTokenCount": 4}},
        ]
    ))
    out = p.read_stream(stream, agent)
    assert out["output"] == [
        {"text": "think more", "thought": True, "thoughtSignature": "sig-r"},
        {"text": "hello", "thoughtSignature": "sig-end"},
    ]
    assert out["usage"] == {
        "input_tokens": 15,
        "input_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 0},
        "output_tokens": 11,
        "output_tokens_details": {"reasoning_tokens": 4},
    }
    assert any(k == "response.reasoning_summary_text.delta" for k, _ in agent.events)
    assert any(k == "response.output_text.delta" and d["delta"] == "hel" for k, d in agent.events)

    # An empty signed part following a signed part must remain its own part.
    parts = [{"text": "a", "thoughtSignature": "s1"}]
    p._append_part(parts, {"text": "", "thoughtSignature": "s2"})
    assert parts == [{"text": "a", "thoughtSignature": "s1"}, {"text": "", "thoughtSignature": "s2"}]

    with pytest.raises(providers.StreamFailure):
        p.read_stream(io.BytesIO(b'data: {"error": {"code": 500, "status": "INTERNAL", "message": "boom"}}\n\n'),
                      agent)
    with pytest.raises(providers.StreamInterrupted):
        p.read_stream(io.BytesIO(b'data: {"candidates": [{"content": {"parts": [{"text": "half"}]}}]}\n\n'), agent)


def test_gemini_refusal_and_max_tokens_do_not_run_tools(tmp_path, monkeypatch):
    srv = FakeGemini([{"block_reason": "SAFETY"}])
    try:
        h = gemini_session(tmp_path / "b", srv.url, monkeypatch)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert meta(h)["status"] == "stopped_refusal" and "SAFETY" in meta(h)["finish_summary"]

    marker = tmp_path / "should-not-exist"
    srv = FakeGemini([
        {"parts": [{"functionCall": {"id": "c1", "name": "bash", "args": {"command": f"touch {marker}"}}}],
         "finish": "MAX_TOKENS"},
        {"parts": [{"text": "recovered"}]},
    ])
    try:
        h2 = gemini_session(tmp_path / "t", srv.url, monkeypatch)
        assert load_runtime(h2).Agent(h2).run() == 0
    finally:
        srv.close()
    assert not marker.exists() and meta(h2)["finish_summary"] == "recovered"


def test_gemini_key_stays_with_its_service_and_requires_key_at_official_base(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gem-own-key")
    gem = providers.Gemini()
    assert providers.key_env({}, gem) == "GEMINI_API_KEY"
    assert providers.key_env({"api_base": "https://generativelanguage.googleapis.com/v1beta"}, gem) == "GEMINI_API_KEY"
    assert providers.key_env({"api_base": "https://proxy.example/v1beta"}, gem) is None

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    agent = _stub_agent()
    with pytest.raises(providers.HTTPStatusError) as exc:
        gem.send(agent, None, "none")
    assert exc.value.status == 401 and "GEMINI_API_KEY" in exc.value.body


def test_gemini_images_reasoning_repair_and_compaction(tmp_path):
    p = providers.Gemini()
    data_url = "data:image/png;base64," + base64.b64encode(PNG_1PX).decode("ascii")
    msg = p.user([{"type": "input_text", "text": "see"}, {"type": "input_image", "image_url": data_url}])
    agent = SimpleNamespace(h=tmp_path, cfg={"workdir": str(tmp_path)}, provider=p, items=[msg])
    frozen = imagefiles.capture(agent, pending=msg)
    assert frozen[0]["parts"][1]["fileData"]["fileUri"].startswith(imagefiles.PREFIX)
    agent.items = frozen
    expanded = imagefiles.outgoing(agent, p.name)
    assert expanded[0]["parts"][1]["inlineData"]["mimeType"] == "image/png"
    assert expanded[0]["parts"][1]["inlineData"]["data"] == base64.b64encode(PNG_1PX).decode("ascii")

    # Strip images & reasoning; repair unpaired call; fill empty functionResponse name from earlier call.
    items = [
        frozen[0],
        {"role": "model", "parts": [
            {"text": "plan", "thought": True},
            {"text": "go", "thoughtSignature": "sig-a"},
            {"functionCall": {"id": "c1", "name": "bash", "args": {"command": "ls"}}},
        ]},
    ]
    assert p.open_calls(items) == ["c1"]
    assert p.pair_calls(items, "repaired") == 1
    assert items[2] == {"role": "user", "parts": [
        {"functionResponse": {"id": "c1", "name": "bash", "response": {"output": "repaired"}}}
    ]}
    assert p.strip_images(items) == 1
    assert items[0]["parts"][1] == {"text": providers.IMAGE_REMOVED}
    assert p.strip_reasoning(items) == 2
    assert items[1]["parts"] == [
        {"text": "go"},
        {"functionCall": {"id": "c1", "name": "bash", "args": {"command": "ls"}}},
    ]

    # send_reasoning=False strips on the wire without mutating transcript.
    wired_items = [
        {"role": "user", "parts": [{"text": "hi"}]},
        {"role": "model", "parts": [
            {"text": "secret", "thought": True},
            {"text": "", "thoughtSignature": "sig-only"},
            {"functionCall": {"id": "c1", "name": "bash", "args": {}}},
        ]},
        {"role": "user", "parts": [{"functionResponse": {"id": "c1", "name": "", "response": {"output": "ok"}}}]},
    ]
    stub = _stub_agent(items=wired_items, send_reasoning=False)
    stub.h = tmp_path
    body = p.body(stub)
    assert body["contents"][1]["parts"] == [{"functionCall": {"id": "c1", "name": "bash", "args": {}}}]
    assert body["contents"][2]["parts"][0]["functionResponse"]["name"] == "bash"
    assert len(wired_items[1]["parts"]) == 3

    # Compaction helpers understand Gemini parts, model role, thoughtSignature and inlineData.
    assert compaction.calls_and_results(wired_items[1]) == (["c1"], [])
    assert compaction.calls_and_results(wired_items[2]) == ([], ["c1"])
    assert compaction.user_start({"role": "user", "parts": [{"text": "start"}]}) is True
    assert compaction.user_start({"role": "user", "parts": [{"text": "[harness] note"}]}) is False
    assert compaction.estimate({"inlineData": {"mimeType": "image/png", "data": "AA"}}) == 1200
    assert compaction.estimate({"text": "hi", "thoughtSignature": "x" * 4000}) == 1
    assert "[Assistant tool call]: bash({})" in compaction.serialize(wired_items, p)
    assert compaction.prepare(wired_items, 0) is not None


def test_gemini_transcript_conversion_round_trip():
    img = "data:image/png;base64,QUJD"
    responses = [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "look"},
                                                        {"type": "input_image", "image_url": img}]},
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "enc", "summary": []},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
        {"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": '{"command": "ls"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "a.txt"},
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "[harness] turn 1"}]},
    ]
    gem = providers.convert(responses, providers.RESPONSES, providers.GEMINI)
    assert gem == [
        {"role": "user", "parts": [{"text": "look"}, {"inlineData": {"mimeType": "image/png", "data": "QUJD"}}]},
        {"role": "model", "parts": [
            {"text": "Checking."},
            {"functionCall": {"id": "call_1", "name": "bash", "args": {"command": "ls"}}},
        ]},
        {"role": "user", "parts": [
            {"functionResponse": {"id": "call_1", "name": "bash", "response": {"output": "a.txt"}}},
        ]},
        {"role": "user", "parts": [{"text": "[harness] turn 1"}]},
    ]
    gem[1]["parts"].insert(0, {"text": "hmm", "thought": True, "thoughtSignature": "sig"})
    back = providers.convert(gem, providers.GEMINI, providers.RESPONSES)
    assert back == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "look"},
                                                        {"type": "input_image", "image_url": img}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
        {"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": '{"command": "ls"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "a.txt"},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "[harness] turn 1"}]},
    ]
    assert providers.convert(gem, providers.GEMINI, providers.CHAT)[1]["tool_calls"][0]["id"] == "call_1"
    assert providers.convert(gem, providers.GEMINI, providers.ANTHROPIC)[1]["content"][1]["type"] == "tool_use"


def test_gemini_model_listing_and_preset(tmp_path, monkeypatch, capsys):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append((self.path, self.headers.get("x-goog-api-key"), self.headers.get("Authorization")))
            q = parse_qs(urlparse(self.path).query)
            if not q.get("pageToken"):
                body = {
                    "models": [
                        {"name": "models/gemini-4-neon", "displayName": "Gemini 4 Neon",
                         "inputTokenLimit": 1048576, "supportedGenerationMethods": ["generateContent"]},
                        {"name": "models/text-embedding-004", "displayName": "Embed",
                         "supportedGenerationMethods": ["embedContent"]},
                    ],
                    "nextPageToken": "p2",
                }
            else:
                body = {
                    "models": [
                        {"name": "models/gemini-3.8-flash", "displayName": "Gemini 3.8 Flash",
                         "inputTokenLimit": 1048576, "supportedGenerationMethods": ["generateContent"]},
                    ],
                }
            raw = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/v1beta"
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": SERVER_POLL_INTERVAL}, daemon=True)
    t.start()
    try:
        listed = providers.gemini_list_models("gem-key-1", url)
        assert [m["slug"] for m in listed] == ["gemini-4-neon", "gemini-3.8-flash"]
        assert seen == [("/v1beta/models", "gem-key-1", None),
                        ("/v1beta/models?pageToken=p2", "gem-key-1", None)]
        monkeypatch.setenv("CUSTOM_GEM_KEY", "gem-key-2")
        assert ui._fetch_models({"provider": "gemini", "api_base": url, "api_key_env": "CUSTOM_GEM_KEY"}) == [
            "gemini-4-neon", "gemini-3.8-flash",
        ]
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2)

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert "gemini-native" in (session.credentials_problem({"provider": "gemini"}) or "")
    monkeypatch.setattr(sys, "stdin", io.StringIO("gem-saved-key\n"))
    assert cli.main(["login", "gemini-native", "--default"]) == 0
    assert "Google Gemini (/v1beta)" in capsys.readouterr().out
    cfg = json.loads((session.create(tmp_path, interactive=True) / "config.json").read_text())
    assert cfg["provider"] == "gemini"
    assert cfg["api_base"] == "https://generativelanguage.googleapis.com/v1beta"
    assert cfg["api_key_env"] == "GEMINI_API_KEY"
    assert cfg["model"] == "gemini-4-neon"
    assert session.service_of("gemini", cfg["api_base"]) == "gemini-native"
    assert session.service_of("openai-chat", "https://generativelanguage.googleapis.com/v1beta/openai") == "gemini"
    assert ui.service_text(cfg) == "Google Gemini API"
    assert ui.said_item("gemini", "partial") == {"role": "model", "parts": [{"text": "partial"}]}
    assert ui.user_item_text({"role": "user", "parts": [{"text": "hello"}]}) == "hello"
