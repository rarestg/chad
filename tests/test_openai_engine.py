"""Offline unit tests for the OpenAI `/v1/chat/completions` backend (`openai_engine.OpenAIEngine`).

Every test runs without a live server or Hugging Face network access: generation streams
are stubbed via instance method `_stream_chat`, model discovery via `_fetch_models`, and
HTTP error handling is verified against a real loopback `http.server.HTTPServer`."""

import http.server
import json
import threading

import pytest

from chad.agent import Agent
from chad.base_engine import BackendError, BaseEngine, ChatEngine, is_chat_engine
from chad.cli import _compute_ctx_limit
from chad.openai_engine import (
    OpenAIEngine,
    build_chat_body,
    coerce_schema_ints,
    normalize_chat_url,
    normalize_tool_name,
    translate_messages,
)
from chad.tools import SCHEMAS, JsonValue


def _sse(*chunks: dict[str, JsonValue]) -> list[str]:
    return [f"data: {json.dumps(c)}\n" for c in chunks] + ["data: [DONE]\n"]


def _engine_with_stream(lines: list[str], model_id: str = "Muse-Glimmer-1.5-30B") -> OpenAIEngine:
    eng = OpenAIEngine(model_id=model_id, base_url="http://127.0.0.1:8000", effective_ctx=262144)
    eng._stream_chat = lambda body: (line for line in lines)
    return eng


def test_protocol_conformance():
    eng = OpenAIEngine(model_id="m", base_url="http://127.0.0.1:8000")
    assert isinstance(eng, BaseEngine)
    assert isinstance(eng, ChatEngine)
    assert is_chat_engine(eng)
    assert eng.warm_prefix([1, 2]) == ("skip", 0)
    assert eng.save_kv() is None
    assert eng.restore_kv(None, [1, 2]) is False  # type: ignore[arg-type]  # SAFETY: testing stateless no-op return regardless of ref


def test_normalize_chat_url():
    assert normalize_chat_url("http://127.0.0.1:8000") == (
        "http://127.0.0.1:8000/v1/chat/completions",
        "http://127.0.0.1:8000/v1/models",
    )
    assert normalize_chat_url("http://127.0.0.1:8000/v1/") == (
        "http://127.0.0.1:8000/v1/chat/completions",
        "http://127.0.0.1:8000/v1/models",
    )
    assert normalize_chat_url("http://127.0.0.1:8000/v1/chat/completions") == (
        "http://127.0.0.1:8000/v1/chat/completions",
        "http://127.0.0.1:8000/v1/models",
    )


def test_normalize_tool_name_repairs_dotted_suffixes():
    known = {"bash", "write", "edit", "done", "write_todos"}
    assert normalize_tool_name("bash", known) == "bash"
    assert normalize_tool_name("bash.command", known) == "bash"
    assert normalize_tool_name("write.write", known) == "write"
    assert normalize_tool_name("edit.", known) == "edit"
    assert normalize_tool_name("unknown.tool", known) == "unknown.tool"


def test_coerce_schema_ints_converts_whole_floats():
    bash_schema = next(t["function"]["parameters"] for t in SCHEMAS if t["function"]["name"] == "bash")
    got = coerce_schema_ints({"command": "ls", "timeout": 120.0}, bash_schema)
    assert got == {"command": "ls", "timeout": 120}
    assert isinstance(got, dict) and type(got["timeout"]) is int
    # Non-integer float stays untouched so validate.py can reject it explicitly.
    kept = coerce_schema_ints({"command": "ls", "timeout": 12.5}, bash_schema)
    assert kept == {"command": "ls", "timeout": 12.5}


def test_translate_messages_pairs_tools_and_converts_orphan_nudges():
    msgs: list[dict[str, JsonValue]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix bug"},
        {
            "role": "assistant",
            "content": 'plan step\n</think>\n\n<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>',
        },
        {"role": "tool", "name": "bash", "content": "app.py"},
        {"role": "tool", "name": "nudge", "content": "[governor nudge]"},
        {"role": "tool", "name": "steer", "content": "[user steering]"},
    ]
    out = translate_messages(msgs)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[1] == {"role": "user", "content": "fix bug"}
    assert out[2]["role"] == "assistant"
    assert out[2]["reasoning_content"] == "plan step"
    assert out[2]["content"] is None
    tcs = out[2]["tool_calls"]
    assert isinstance(tcs, list) and len(tcs) == 1
    assert out[3] == {"role": "tool", "tool_call_id": "call_1_1", "name": "bash", "content": "app.py"}
    # Both orphan tool nudges become a single merged user turn.
    assert out[4] == {"role": "user", "content": "[governor nudge]\n\n[user steering]"}


def test_build_chat_body_flags_and_efforts():
    body = build_chat_body(
        model_id="Muse-Glimmer-1.5-30B",
        messages=[{"role": "user", "content": "hi"}],
        tools=SCHEMAS,
        max_tokens=1024,
        temp=0.6,
        top_p=0.95,
        reasoning_effort="medium",
        thinking=True,
    )
    assert body["model"] == "Muse-Glimmer-1.5-30B"
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["top_p"] == 0.95
    assert body["reasoning_effort"] == "medium"
    assert isinstance(body["tools"], list) and len(body["tools"]) == len(SCHEMAS)

    no_think = build_chat_body("m", [{"role": "user", "content": "hi"}], [], 64, 0.0, thinking=False)
    assert no_think["reasoning_effort"] == "none"


def test_generate_streams_reasoning_content_tool_calls_and_splash_timings():
    lines = _sse(
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"index": 0, "delta": {"reasoning_content": "checking files"}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "tc_1", "type": "function",
             "function": {"name": "bash.command", "arguments": '{"command": "ls", '}},
        ]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": '"timeout": 60.0}'}},
        ]}}]},
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "timings": {
                "prompt_n": 40,
                "cache_n": 160,
                "prompt_ms": 120.0,
                "predicted_n": 25,
                "predicted_ms": 500.0,
                "draft_n": 32,
                "draft_n_accepted": 20,
            },
        },
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 25,
                "prompt_tokens_details": {"cached_tokens": 160},
            },
            "metrics": {"speculation": {"cycles": 4}},
        },
    )
    eng = _engine_with_stream(lines)
    eng.prepare_chat([{"role": "user", "content": "hi"}], SCHEMAS, thinking=True, reasoning_effort="medium")
    seen: list[str] = []
    text, stats = eng.generate([1, 2, 3], max_tokens=256, on_token=seen.append)

    assert text.startswith("checking files\n</think>\n\n")
    assert '<tool_call>{"name": "bash", "arguments": {"command": "ls", "timeout": 60}}</tool_call>' in text
    assert stats.approximate is False
    assert stats.prompt_tokens == 40
    assert stats.cached_tokens == 160
    assert stats.prompt_total_tokens == 200
    assert stats.generated_tokens == 25
    assert stats.prefill_s == pytest.approx(0.12)
    assert stats.gen_s == pytest.approx(0.5)
    assert stats.draft_proposed == 32
    assert stats.draft_accepted == 20
    assert stats.forwards == 4


def test_generate_closes_think_when_only_content_arrives():
    lines = _sse(
        {"choices": [{"index": 0, "delta": {"content": "All done."}}]},
        {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 3}},
    )
    eng = _engine_with_stream(lines)
    eng.prepare_chat([{"role": "user", "content": "hi"}], [], thinking=True, reasoning_effort=None)
    text, stats = eng.generate([1, 2])
    assert text == "\n</think>\n\nAll done."
    assert stats.prompt_tokens == 50
    assert stats.generated_tokens == 3


def test_load_discovers_model_ctx_and_efforts_from_v1_models():
    eng = OpenAIEngine(model_id="auto", base_url="http://127.0.0.1:8000")
    eng._fetch_models = lambda required=False: {
        "data": [{
            "id": "Muse-Glimmer-1.5-30B",
            "context_length": 262144,
            "reasoning": {"efforts": ["low", "medium", "high", "xhigh"]},
        }],
    }
    eng.load()
    assert eng.model_id == "Muse-Glimmer-1.5-30B"
    assert eng.effective_ctx == 262144
    assert eng.reasoning_efforts == ("low", "medium", "high", "xhigh")
    # Chat engines with a server-advertised 256K window use the full window minus margin.
    assert _compute_ctx_limit(eng) == 262144 - 2048


def test_http_5xx_is_transient_and_4xx_is_not():
    for code, transient in ((503, True), (400, False)):
        class _Status(http.server.BaseHTTPRequestHandler):
            def do_POST(self, _code: int = code) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(_code)
                self.end_headers()
                self.wfile.write(b"server detail")

            def log_message(self, *args: object) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), _Status)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            eng = OpenAIEngine(model_id="m", base_url=f"http://127.0.0.1:{server.server_port}")
            eng.prepare_chat([{"role": "user", "content": "hi"}], [], thinking=True, reasoning_effort=None)
            with pytest.raises(BackendError) as ei:
                eng.generate([1])
            assert ei.value.transient is transient
            assert "server detail" in str(ei.value)
        finally:
            server.shutdown()
            server.server_close()


def test_agent_e2e_turn_with_openai_engine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hello.txt").write_text("world\n", encoding="utf-8")

    turns = [
        _sse(
            {"choices": [{"index": 0, "delta": {"reasoning_content": "read hello.txt"}}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "id": "c1", "type": "function",
                 "function": {"name": "bash", "arguments": '{"command": "cat hello.txt"}'}},
            ]}}]},
            {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 12}},
        ),
        _sse(
            {"choices": [{"index": 0, "delta": {"reasoning_content": "saw world"}}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "id": "c2", "type": "function",
                 "function": {"name": "done", "arguments": '{"summary": "read world"}'}},
            ]}}]},
            {"choices": [], "usage": {
                "prompt_tokens": 140,
                "completion_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 100},
            }},
        ),
    ]
    bodies: list[dict[str, JsonValue]] = []

    def fake_stream(body: dict[str, JsonValue]):
        bodies.append(body)
        chunk_lines = turns.pop(0)
        return (line for line in chunk_lines)

    eng = OpenAIEngine(model_id="Muse-Glimmer-1.5-30B", base_url="http://127.0.0.1:8000",
                       effective_ctx=262144)
    eng._stream_chat = fake_stream
    agent = Agent(eng, mode="yolo", thinking=True, ctx_limit=260000)
    out = agent.run_turn("read hello.txt", stream=False)

    assert "read world" in out
    assert len(bodies) == 2
    # Second request sends structured tool_calls + matched tool result.
    msgs2 = bodies[1]["messages"]
    assert isinstance(msgs2, list)
    roles = [m["role"] for m in msgs2 if isinstance(m, dict)]
    assert roles == ["system", "user", "assistant", "tool"]
    assert agent.prefill_tokens == 140  # 100 on turn 1 + 40 newly prefilled on turn 2
