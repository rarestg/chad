"""OpenAI `/v1/chat/completions` backend adapter (behind `--backend openai`).

WHAT THIS IS
------------
Drives chad's full agent harness (validate/repair, guardrails, syntaxgate, ambient
annotations, spill, shadow-git `/undo`, seatbelt, compaction) against any local or
remote server exposing an OpenAI-compatible `/v1/chat/completions` endpoint — such as
Splash (Muse Glimmer 1.5 + DFlash-2), oMLX, vLLM, or llama-server.

HOW IT BRIDGES THE SEAM
-----------------------
`Agent` stores messages in chad's canonical format (assistant turns carrying inline
`...\\n</think>\\n\\n` reasoning plus `<tool_call>` blocks) and drives `BaseEngine.generate`.
Right before `generate()`, `Agent` calls `prepare_chat(messages, tools, thinking, effort)`:

1. OUTBOUND (`translate_messages`, `build_chat_body`):
   - Splits each assistant turn into `reasoning_content`, clean visible `content` (with
     tool-call syntax removed), and structured OpenAI `tool_calls`.
   - Pairs following `role: "tool"` messages to the preceding `tool_calls` IDs.
   - Translates chad's synthetic `role: "tool"` nudges (governor, no-call, repeat-stop,
     thrash, steering) that have no matching tool call into `role: "user"` messages and
     merges adjacent user turns so strict chat templates never reject them.
2. INBOUND (`generate`):
   - Streams SSE deltas (`delta.reasoning_content` / `delta.reasoning`, `delta.content`,
     `delta.tool_calls`), reconstructing chad's canonical stream (`...\\n</think>\\n\\n`
     followed by prose and `<tool_call>{...}</tool_call>`) so `_StreamView`,
     `parse_tool_calls`, `validate.py`, and every downstream harness lever run unchanged.
   - Normalizes dotted/suffixed tool names (e.g. `bash.command` → `bash`, `edit.` → `edit`)
     against the active tool set and coerces whole-number float arguments (`120.0` → `120`)
     for `"integer"` schema fields.
   - Adopts exact server telemetry (`timings` / `usage` / `metrics`) when reported, obeying
     `GenStats`'s `prompt_tokens = new tokens only` contract and calibrating the local
     prefix-preserving token estimator for compaction.
"""

import http.client
import json
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Generator, Optional, Union

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

from . import atif, config
from .base_engine import (
    BackendError,
    GenStats,
    KVCheckpointRef,
    TailWatch,
    think_ceiling_hit,
)
from .completion_engine import common_prefix_len, parse_sse_chunk
from .diag import log
from .render import _drop_tool_syntax
from .toolcall_parse import parse_tool_calls
from .tools import JsonValue, ToolSchema, is_json_array, is_json_object, is_text


def normalize_chat_url(base_url: str) -> tuple[str, str]:
    """Return `(chat_completions_url, models_url)` for an OpenAI-compatible base URL.

    Accepts a server origin (`http://127.0.0.1:8000`), a `/v1` root
    (`http://127.0.0.1:8000/v1`), or the full `/v1/chat/completions` path."""
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        chat_url = base
        root = base[: -len("/chat/completions")]
        return chat_url, root + "/models"
    if base.endswith("/v1"):
        return base + "/chat/completions", base + "/models"
    return base + "/v1/chat/completions", base + "/v1/models"


def _is_number(value: JsonValue) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _as_int(value: JsonValue, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return default


def _as_float(value: JsonValue, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    return default


def normalize_tool_name(name: str, known_names: set[str]) -> str:
    """Repair dotted/suffixed tool names (e.g. `bash.command` or `edit.`) when their
    base name matches an active tool. Unknown names pass through untouched so chad's
    own unknown-tool repair handles them."""
    if not known_names or name in known_names:
        return name
    stripped = name.rstrip(".")
    if stripped in known_names:
        return stripped
    if "." in stripped:
        head = stripped.split(".", 1)[0]
        if head in known_names:
            return head
    return name


def _coerce_value_by_schema(value: JsonValue, schema: Mapping[str, JsonValue]) -> JsonValue:
    kind = schema.get("type")
    if kind == "integer":
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value
    if kind == "object" and is_json_object(value):
        props = schema.get("properties")
        if is_json_object(props):
            out: dict[str, JsonValue] = {}
            for k, v in value.items():
                prop_schema = props.get(k)
                if is_json_object(prop_schema):
                    out[k] = _coerce_value_by_schema(v, prop_schema)
                else:
                    out[k] = v
            return out
        return value
    if kind == "array" and is_json_array(value):
        items = schema.get("items")
        if is_json_object(items):
            return [_coerce_value_by_schema(item, items) for item in value]
        return value
    return value


def coerce_schema_ints(
    args: JsonValue,
    schema: Optional[Mapping[str, JsonValue]],
) -> JsonValue:
    """Coerce whole-number floats (`120.0` -> `120`) wherever a tool's JSON Schema
    declares `"type": "integer"` (guards against servers that serialize integer params
    as floats)."""
    if schema is None or not is_json_object(args):
        return args
    return _coerce_value_by_schema(args, schema)


def _msg_text(msg: Mapping[str, JsonValue]) -> str:
    raw = msg.get("content")
    return raw if is_text(raw) else ""


def _append_user(out: list[dict[str, JsonValue]], text: str) -> None:
    if out and out[-1].get("role") == "user":
        prev = out[-1].get("content")
        prev_text = prev if is_text(prev) else ""
        out[-1] = {"role": "user", "content": (prev_text + "\n\n" + text) if prev_text else text}
    else:
        out.append({"role": "user", "content": text})


def translate_messages(
    messages: Sequence[Mapping[str, JsonValue]],
    *,
    include_reasoning_history: bool = True,
) -> list[dict[str, JsonValue]]:
    """Translate chad's internal `Agent.messages` into OpenAI Chat Completions format.

    - Assistant turns split inline `</think>` reasoning into `reasoning_content` (when
      `include_reasoning_history` is True) and `<tool_call>` blocks into `tool_calls`.
    - `role: "tool"` turns pair positionally with the immediately preceding assistant's
      `tool_calls`; surplus or orphan `role: "tool"` turns (chad's synthetic nudges and
      steering messages) become `role: "user"` messages, merged if consecutive."""
    out: list[dict[str, JsonValue]] = []
    pending_ids: list[str] = []
    turn_idx = 0

    def _flush_pending() -> None:
        while pending_ids:
            cid = pending_ids.pop(0)
            out.append({"role": "tool", "tool_call_id": cid, "content": "[interrupted]"})

    for msg in messages:
        role = msg.get("role")
        text = _msg_text(msg)
        if role == "system":
            _flush_pending()
            out.append({"role": "system", "content": text})
            continue
        if role == "user":
            _flush_pending()
            _append_user(out, text)
            continue
        if role == "tool":
            if pending_ids:
                cid = pending_ids.pop(0)
                item: dict[str, JsonValue] = {
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": text,
                }
                name = msg.get("name")
                if is_text(name) and name:
                    item["name"] = name
                out.append(item)
            else:
                _append_user(out, text)
            continue
        if role == "assistant":
            _flush_pending()
            turn_idx += 1
            reasoning, visible = atif.split_think(text)
            calls = parse_tool_calls(text)
            clean_visible = _drop_tool_syntax(visible).strip()
            assistant: dict[str, JsonValue] = {
                "role": "assistant",
                "content": clean_visible if (clean_visible or not calls) else None,
            }
            if include_reasoning_history and reasoning.strip():
                assistant["reasoning_content"] = reasoning.strip()
            if calls:
                tc_list: list[JsonValue] = []
                for k, (fn_name, args_val) in enumerate(calls, 1):
                    cid = f"call_{turn_idx}_{k}"
                    pending_ids.append(cid)
                    if is_text(args_val):
                        args_json = args_val
                    else:
                        args_json = json.dumps(args_val if args_val is not None else {},
                                               ensure_ascii=False)
                    tc_list.append({
                        "id": cid,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": args_json},
                    })
                assistant["tool_calls"] = tc_list
            out.append(assistant)
            continue
    _flush_pending()
    return out


def build_chat_body(
    model_id: str,
    messages: Sequence[Mapping[str, JsonValue]],
    tools: Sequence[ToolSchema],
    max_tokens: int,
    temp: float,
    *,
    top_p: float = 0.0,
    presence_penalty: float = 0.0,
    reasoning_effort: Optional[str] = None,
    thinking: bool = True,
    include_reasoning_history: bool = True,
    stream: bool = True,
) -> dict[str, JsonValue]:
    """Build the `/v1/chat/completions` JSON request body (pure — unit-tested)."""
    body: dict[str, JsonValue] = {
        "model": model_id,
        "messages": translate_messages(
            messages, include_reasoning_history=include_reasoning_history),
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    if tools:
        body["tools"] = [
            {
                "type": t["type"],
                "function": {
                    "name": t["function"]["name"],
                    "description": t["function"]["description"],
                    "parameters": t["function"]["parameters"],
                },
            }
            for t in tools
        ]
    if 0.0 < top_p < 1.0:
        body["top_p"] = top_p
    if presence_penalty:
        body["presence_penalty"] = presence_penalty
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    elif not thinking:
        body["reasoning_effort"] = "none"
    return body


class _ApproxTokenizer:
    """Zero-dependency, prefix-preserving token estimator for `--backend openai`.

    Compaction (`len(prompt_ids) > ctx_limit`) and `/ctx` (`_stable_prefix_ids`) need
    token-id lists whose length approximates real tokens and whose leading IDs match
    across shared prefixes. Fixed-stride UTF-8 slices hashed with `adler32` satisfy both,
    and `calibrate()` refines the stride from the server's reported `usage.prompt_tokens`."""

    def __init__(self, chars_per_token: float = 3.6):
        self._cpt: float = chars_per_token
        self._last_chars: int = 0

    def calibrate(self, prompt_chars: int, prompt_tokens: int) -> None:
        if prompt_chars <= 0 or prompt_tokens <= 0:
            return
        measured = prompt_chars / float(prompt_tokens)
        clamped = max(2.0, min(6.0, measured))
        # Smoothly converge without oscillating across compaction steps.
        self._cpt = 0.5 * self._cpt + 0.5 * clamped

    def _render_text(
        self,
        messages: Sequence[Mapping[str, JsonValue]],
        tools: Optional[Sequence[ToolSchema]] = None,
    ) -> str:
        parts: list[str] = []
        if tools:
            parts.append("TOOLS:" + json.dumps(list(tools), ensure_ascii=False, sort_keys=True))
        for m in messages:
            role = m.get("role")
            role_s = role if is_text(role) else ""
            content = _msg_text(m)
            parts.append(f"\n<{role_s}>\n{content}")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        stride = max(2, int(round(self._cpt)))
        raw = text.encode("utf-8", "replace")
        return [zlib.adler32(raw[i:i + stride]) for i in range(0, len(raw), stride)]

    def decode(self, ids: Sequence[int]) -> str:
        return f"<{len(ids)} approx tokens>"

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, JsonValue]],
        tools: Optional[Sequence[ToolSchema]] = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        tokenize: bool = True,
        reasoning_effort: Optional[str] = None,
    ) -> Union[list[int], str]:
        rendered = self._render_text(messages, tools=tools)
        if reasoning_effort:
            rendered = f"EFFORT:{reasoning_effort}\n" + rendered
        if not enable_thinking:
            rendered = "NO_THINK\n" + rendered
        self._last_chars = len(rendered)
        if not tokenize:
            return rendered
        return self.encode(rendered)


@dataclass
class _ToolCallAcc:
    call_id: str = ""
    name: str = ""
    arg_parts: list[str] = field(default_factory=list)


TokenizerLike = Union[_ApproxTokenizer, "PreTrainedTokenizerBase"]


def _default_load_tokenizer(tokenizer_id: str) -> TokenizerLike:
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(tokenizer_id)


def _extract_model_meta(
    payload: Mapping[str, JsonValue],
    requested_model: str,
) -> tuple[Optional[str], int, Optional[tuple[str, ...]]]:
    """Pick `(model_id, context_length, reasoning_efforts)` from a `/v1/models` body."""
    data = payload.get("data")
    if not is_json_array(data) or not data:
        return None, 0, None
    entries = [item for item in data if is_json_object(item)]
    if not entries:
        return None, 0, None

    chosen = entries[0]
    if requested_model and requested_model.lower() != "auto":
        for entry in entries:
            eid = entry.get("id")
            if is_text(eid) and eid == requested_model:
                chosen = entry
                break

    cid = chosen.get("id")
    resolved_id = cid if is_text(cid) and cid else None

    ctx = 0
    for key in ("context_length", "max_model_len", "n_ctx"):
        val = chosen.get(key)
        if _is_number(val):
            n = _as_int(val)
            if n > 0:
                ctx = n
                break

    efforts: Optional[tuple[str, ...]] = None
    reasoning = chosen.get("reasoning")
    if is_json_object(reasoning):
        raw_efforts = reasoning.get("efforts")
        if is_json_array(raw_efforts):
            names = [e for e in raw_efforts if is_text(e) and e]
            if names:
                efforts = tuple(names)
    return resolved_id, ctx, efforts


class OpenAIEngine:
    """A `BaseEngine` + `ChatEngine` targeting OpenAI `/v1/chat/completions`."""

    def __init__(
        self,
        model_id: str,
        base_url: str,
        api_key: str = "",
        tokenizer_id: Optional[str] = None,
        effective_ctx: int = 0,
        temp: float = 0.0,
        timeout: float = 600.0,
        include_reasoning_history: Optional[bool] = None,
        load_tokenizer: Optional[Callable[[str], TokenizerLike]] = None,
    ):
        self.model_id = model_id
        self.url, self._models_url = normalize_chat_url(base_url)
        self.api_key = api_key
        self.temp: float = temp
        self.top_p: float = 0.0
        self.top_k: int = 0
        self.min_p: float = 0.0
        self.presence_penalty: float = 0.0
        self.timeout = timeout
        self.effective_ctx = effective_ctx
        self._tokenizer_id = tokenizer_id
        self._load_tokenizer_fn = load_tokenizer
        if include_reasoning_history is None:
            self.include_reasoning_history = not config.flag("CHAD_OPENAI_NO_REASONING_HISTORY")
        else:
            self.include_reasoning_history = include_reasoning_history

        # BaseEngine surface
        self.tok: TokenizerLike = _ApproxTokenizer()
        self._approx_tok: Optional[_ApproxTokenizer] = self.tok
        self._cached_ids: list[int] = []
        self.cache_dir: Optional[str] = None
        self.kv_bytes_per_token: float = 0.0
        self.reasoning_effort_default: Optional[str] = None
        self.reasoning_efforts: Optional[tuple[str, ...]] = None
        self.load_note: str = ""

        # Stashed per-step chat inputs (populated by prepare_chat right before generate)
        self._pending_messages: list[Mapping[str, JsonValue]] = []
        self._pending_tools: list[ToolSchema] = []
        self._pending_thinking: bool = True
        self._pending_effort: Optional[str] = None

    def load(self) -> float:
        """Discover served model ID & context length from `/v1/models` and initialize
        the tokenizer (approximate zero-download estimator by default, or HF tokenizer
        when `--tokenizer` is given)."""
        t0 = time.time()
        if self._tokenizer_id:
            loader = self._load_tokenizer_fn or _default_load_tokenizer
            self.tok = loader(self._tokenizer_id)
            self._approx_tok = None
        else:
            self.tok = _ApproxTokenizer()
            self._approx_tok = self.tok

        need_model = not self.model_id or self.model_id.strip().lower() == "auto"
        need_ctx = not self.effective_ctx
        if need_model or need_ctx:
            models_payload = self._fetch_models(required=need_model)
            if models_payload is not None:
                found_id, found_ctx, found_efforts = _extract_model_meta(
                    models_payload, self.model_id)
                if need_model:
                    if not found_id:
                        raise BackendError(
                            f"OpenAI server at {self._models_url} returned no models; "
                            "pass --model NAME explicitly.",
                            transient=False,
                        )
                    self.model_id = found_id
                if need_ctx and found_ctx:
                    self.effective_ctx = found_ctx
                if found_efforts:
                    self.reasoning_efforts = found_efforts

        if not self.effective_ctx:
            self.effective_ctx = 131072
        log.info("openai backend ready: url=%s model=%s effective_ctx=%d efforts=%s",
                 self.url, self.model_id, self.effective_ctx, self.reasoning_efforts)
        return time.time() - t0

    @property
    def resident_tokens(self) -> int:
        return len(self._cached_ids)

    def reset(self) -> None:
        self._cached_ids = []
        self._pending_messages = []
        self._pending_tools = []

    _reset_cache = reset

    def warm_prefix(
        self,
        prefix_ids: list,
        should_stop: Optional[Callable[[], bool]] = None,
        head_ids: Optional[list] = None,
    ) -> tuple[str, int]:
        return ("skip", 0)

    def save_kv(self) -> Optional[KVCheckpointRef]:
        return None

    def restore_kv(self, ref: KVCheckpointRef, prefix_ids: list) -> bool:
        return False

    def prepare_chat(
        self,
        messages: Sequence[Mapping[str, JsonValue]],
        tools: Sequence[ToolSchema],
        thinking: bool,
        reasoning_effort: Optional[str],
    ) -> None:
        self._pending_messages = list(messages)
        self._pending_tools = list(tools)
        self._pending_thinking = thinking
        self._pending_effort = reasoning_effort

    # -- HTTP (isolated so unit tests can stub without module mocking) -----

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _fetch_models(self, *, required: bool = False) -> Optional[dict[str, JsonValue]]:
        req = urllib.request.Request(
            self._models_url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                parsed: JsonValue = json.loads(resp.read().decode("utf-8", "replace"))
                return parsed if is_json_object(parsed) else None
        except urllib.error.HTTPError as e:
            if not required:
                return None
            detail = e.read().decode("utf-8", "replace")[:2000]
            raise BackendError(
                f"openai-server HTTP {e.code} on {self._models_url}: {detail}",
                transient=e.code >= 500,
            ) from e
        except (http.client.HTTPException, OSError, ValueError) as e:
            if not required:
                return None
            raise BackendError(
                f"openai-server connection failed ({self._models_url}): "
                f"{type(e).__name__}: {e}",
                transient=True,
            ) from e

    def _stream_chat(self, body: dict[str, JsonValue]) -> Generator[str, None, None]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.url, data=data, headers=self._headers(), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw in resp:
                    yield raw.decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:2000]
            raise BackendError(
                f"openai-server HTTP {e.code}: {detail}",
                transient=e.code >= 500,
            ) from e
        except (http.client.HTTPException, OSError) as e:
            raise BackendError(
                f"openai-server connection failed: {type(e).__name__}: {e}",
                transient=True,
            ) from e

    # -- generation --------------------------------------------------------

    def _schema_by_name(self) -> dict[str, Mapping[str, JsonValue]]:
        out: dict[str, Mapping[str, JsonValue]] = {}
        for tool in self._pending_tools:
            fn = tool["function"]
            out[fn["name"]] = fn["parameters"]
        return out

    def _serialize_tool_calls(self, tool_calls: dict[int, _ToolCallAcc]) -> str:
        schemas = self._schema_by_name()
        known = set(schemas)
        blocks: list[str] = []
        for idx in sorted(tool_calls):
            acc = tool_calls[idx]
            name = normalize_tool_name(acc.name, known)
            raw_args = "".join(acc.arg_parts).strip()
            parsed_args: JsonValue
            if not raw_args:
                parsed_args = {}
            else:
                try:
                    loaded: JsonValue = json.loads(raw_args)
                    parsed_args = coerce_schema_ints(loaded, schemas.get(name))
                except ValueError:
                    # Keep raw string so toolcall_parse.repair_json + validate.py repair it.
                    parsed_args = raw_args
            payload: dict[str, JsonValue] = {"name": name, "arguments": parsed_args}
            blocks.append(f"<tool_call>{json.dumps(payload, ensure_ascii=False)}</tool_call>")
        return "\n".join(blocks)

    def generate(
        self,
        prompt_ids: list,
        max_tokens: int = 2048,
        on_token: Optional[Callable[[str], None]] = None,
        stop_texts: Optional[list] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        on_prefill: Optional[Callable[[int, int], None]] = None,
        on_prefill_progress: Optional[Callable[[int, int], None]] = None,
        stop_condition: Optional[Callable[[str, int], bool]] = None,
        think_ceiling: Optional[int] = None,
    ) -> tuple[str, GenStats]:
        prompt_ids = list(prompt_ids)
        est_cached = common_prefix_len(self._cached_ids, prompt_ids)
        stats = GenStats(
            prompt_tokens=len(prompt_ids) - est_cached,
            cached_tokens=est_cached,
        )
        if on_prefill:
            on_prefill(stats.prompt_tokens, stats.cached_tokens)

        messages: Sequence[Mapping[str, JsonValue]] = self._pending_messages
        if not messages:
            # Direct generate() call without prepare_chat() (e.g. standalone tests).
            messages = [{"role": "user", "content": self.tok.decode(prompt_ids)}]

        body = build_chat_body(
            model_id=self.model_id,
            messages=messages,
            tools=self._pending_tools,
            max_tokens=max_tokens,
            temp=self.temp,
            top_p=self.top_p,
            presence_penalty=self.presence_penalty,
            reasoning_effort=self._pending_effort,
            thinking=self._pending_thinking,
            include_reasoning_history=self.include_reasoning_history,
            stream=True,
        )

        text = ""
        n_out = 0
        thinking_mode = self._pending_thinking
        think_closed = not thinking_mode
        saw_content = False
        saw_reasoning = False
        tool_calls: dict[int, _ToolCallAcc] = {}
        usage: Optional[dict[str, JsonValue]] = None
        timings: Optional[dict[str, JsonValue]] = None
        metrics: Optional[dict[str, JsonValue]] = None

        stop_watch = TailWatch(stop_texts or [])
        think_watch = TailWatch(["</think>"])
        t0 = time.time()
        first_at: Optional[float] = None
        halted = False

        def _emit_seg(seg: str) -> None:
            nonlocal text
            text += seg
            if on_token:
                on_token(seg)

        stream = self._stream_chat(body)
        try:
            for raw in stream:
                if halted or (should_stop and should_stop()):
                    break
                for sub in raw.splitlines():
                    chunk = parse_sse_chunk(sub)
                    if chunk is None or not is_json_object(chunk):
                        continue
                    err = chunk.get("error")
                    if err:
                        code = _as_int(err.get("code"), 0) if is_json_object(err) else 0
                        raise BackendError(
                            f"openai-server error: {err}", transient=code >= 500)

                    raw_prog = chunk.get("prompt_progress")
                    if on_prefill_progress and is_json_object(raw_prog):
                        done = _as_int(raw_prog.get("processed"), 0)
                        total = _as_int(raw_prog.get("total"), 0)
                        if total > 0:
                            on_prefill_progress(done, total)

                    raw_usage = chunk.get("usage")
                    if is_json_object(raw_usage):
                        usage = raw_usage
                    raw_timings = chunk.get("timings")
                    if is_json_object(raw_timings):
                        timings = raw_timings
                    raw_metrics = chunk.get("metrics")
                    if is_json_object(raw_metrics):
                        metrics = raw_metrics

                    choices = chunk.get("choices")
                    if not is_json_array(choices) or not choices:
                        continue
                    choice0 = choices[0]
                    if not is_json_object(choice0):
                        continue
                    delta = choice0.get("delta")
                    if not is_json_object(delta):
                        continue

                    r_raw = delta.get("reasoning_content")
                    if not is_text(r_raw):
                        r_raw = delta.get("reasoning")
                    if is_text(r_raw) and r_raw:
                        if first_at is None:
                            first_at = time.time()
                            stats.prefill_s = first_at - t0
                        saw_reasoning = True
                        _emit_seg(r_raw)
                        stop_hit = stop_watch.feed(r_raw)
                        if think_watch.feed(r_raw):
                            think_closed = True
                        n_out += 1
                        if stop_hit:
                            halted = True
                            break
                        if think_ceiling_hit(text, n_out, think_ceiling,
                                             think_closed=think_closed):
                            stats.stop_condition_fired = True
                            halted = True
                            break
                        if stop_condition is not None and stop_condition(text, n_out):
                            stats.stop_condition_fired = True
                            halted = True
                            break

                    c_raw = delta.get("content")
                    if is_text(c_raw) and c_raw:
                        if first_at is None:
                            first_at = time.time()
                            stats.prefill_s = first_at - t0
                        cseg = c_raw
                        if thinking_mode and not think_closed:
                            # Handle servers that inline `<think>...</think>` inside `content`
                            # vs structured servers that separate `reasoning_content`.
                            stripped_lead = cseg.lstrip()
                            if not saw_content and not saw_reasoning and stripped_lead.startswith("<think>"):
                                idx_open = cseg.find("<think>")
                                cseg = cseg[idx_open + len("<think>"):]
                            else:
                                close_marker = "\n</think>\n\n"
                                _emit_seg(close_marker)
                                think_watch.feed(close_marker)
                                stop_watch.feed(close_marker)
                                think_closed = True
                        saw_content = True
                        if cseg:
                            _emit_seg(cseg)
                            stop_hit = stop_watch.feed(cseg)
                            if think_watch.feed(cseg):
                                think_closed = True
                            n_out += 1
                            if stop_hit:
                                halted = True
                                break
                            if think_ceiling_hit(text, n_out, think_ceiling,
                                                 think_closed=think_closed):
                                stats.stop_condition_fired = True
                                halted = True
                                break
                            if stop_condition is not None and stop_condition(text, n_out):
                                stats.stop_condition_fired = True
                                halted = True
                                break

                    tc_deltas = delta.get("tool_calls")
                    if is_json_array(tc_deltas) and tc_deltas:
                        if first_at is None:
                            first_at = time.time()
                            stats.prefill_s = first_at - t0
                        for item in tc_deltas:
                            if not is_json_object(item):
                                continue
                            idx = _as_int(item.get("index"), 0)
                            acc = tool_calls.setdefault(idx, _ToolCallAcc())
                            cid = item.get("id")
                            if is_text(cid) and cid:
                                acc.call_id = cid
                            fn = item.get("function")
                            if is_json_object(fn):
                                fn_name = fn.get("name")
                                if is_text(fn_name) and fn_name:
                                    acc.name += fn_name
                                fn_args = fn.get("arguments")
                                if is_text(fn_args) and fn_args:
                                    acc.arg_parts.append(fn_args)
                                    n_out += 1
                if halted or (should_stop and should_stop()):
                    break
        finally:
            stream.close()

        # Reconstruct structured OpenAI tool calls as `<tool_call>` blocks after `</think>`
        # so chad's `parse_tool_calls`, `validate.py`, `guardrails`, and `atif` see them.
        if tool_calls:
            if thinking_mode and not think_closed:
                close_marker = "\n</think>\n\n"
                _emit_seg(close_marker)
                think_closed = True
            serialized = self._serialize_tool_calls(tool_calls)
            if serialized:
                prefix = "\n" if text and not text.endswith("\n") else ""
                _emit_seg(prefix + serialized)

        # Populate exact server telemetry where available; fall back honestly otherwise.
        have_exact = False
        if usage is not None:
            prompt_total = _as_int(usage.get("prompt_tokens"), 0)
            cached = 0
            details = usage.get("prompt_tokens_details")
            if is_json_object(details):
                cached = _as_int(details.get("cached_tokens"), 0)
            elif _is_number(usage.get("cached_tokens")):
                cached = _as_int(usage.get("cached_tokens"), 0)
            if prompt_total > 0:
                stats.prompt_total_tokens = prompt_total
                stats.cached_tokens = min(cached, prompt_total)
                stats.prompt_tokens = max(0, prompt_total - stats.cached_tokens)
                if self._approx_tok is not None and self._approx_tok._last_chars > 0:
                    self._approx_tok.calibrate(self._approx_tok._last_chars, prompt_total)
                have_exact = True
            comp_toks = _as_int(usage.get("completion_tokens"), 0)
            if comp_toks > 0:
                stats.generated_tokens = comp_toks

        if timings is not None:
            if _is_number(timings.get("prompt_n")):
                stats.prompt_tokens = _as_int(timings.get("prompt_n"), stats.prompt_tokens)
                have_exact = True
            if _is_number(timings.get("cache_n")):
                stats.cached_tokens = _as_int(timings.get("cache_n"), stats.cached_tokens)
            if _is_number(timings.get("prompt_ms")):
                stats.prefill_s = _as_float(timings.get("prompt_ms"), 0.0) / 1000.0
            if _is_number(timings.get("predicted_n")):
                pred_n = _as_int(timings.get("predicted_n"), 0)
                if pred_n > 0:
                    stats.generated_tokens = pred_n
            if _is_number(timings.get("predicted_ms")):
                pred_ms = _as_float(timings.get("predicted_ms"), 0.0)
                if pred_ms > 0:
                    stats.gen_s = pred_ms / 1000.0
            if _is_number(timings.get("draft_n")):
                stats.draft_proposed = _as_int(timings.get("draft_n"), 0)
            if _is_number(timings.get("draft_n_accepted")):
                stats.draft_accepted = _as_int(timings.get("draft_n_accepted"), 0)

        if metrics is not None:
            spec = metrics.get("speculation")
            if is_json_object(spec) and _is_number(spec.get("cycles")):
                stats.forwards = _as_int(spec.get("cycles"), 0)

        if stats.generated_tokens == 0:
            stats.generated_tokens = n_out
        if stats.gen_s <= 0.0:
            stats.gen_s = max(0.0, time.time() - (first_at or t0))
        if not have_exact or (timings is None and usage is None):
            stats.approximate = True

        self._cached_ids = prompt_ids
        return text, stats
