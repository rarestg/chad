"""Unit tests for template-probed `THINK_CLOSE`, whitespace deferral, and rewind stats."""

from __future__ import annotations

import os

from chad.agent import split_inline_reasoning
from chad.base_engine import (
    THINK_CLOSE,
    ThinkCloseSpec,
    probe_think_close,
    think_ceiling_hit,
)
from chad.engine import Engine


class _Qwen4LikeTok:
    """Mimics Qwen4's chat_template.jinja: trims reasoning/content, bare </think>."""

    def apply_chat_template(
        self, msgs: list[dict[str, str]], **_kwargs: object
    ) -> str:
        parts = []
        for m in msgs:
            if m["role"] == "assistant":
                r = str(m.get("reasoning_content", "")).strip()
                c = str(m.get("content", "")).strip()
                parts.append(f"<|im_start|>assistant\n<think>{r}</think>{c}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n")
        return "".join(parts)


class _Qwen38LikeTok:
    """Mimics Qwen3.8's chat template: preserves reasoning whitespace, '\\n</think>\\n\\n'."""

    def apply_chat_template(
        self, msgs: list[dict[str, str]], **_kwargs: object
    ) -> str:
        parts = []
        for m in msgs:
            if m["role"] == "assistant":
                r = str(m.get("reasoning_content", ""))
                c = str(m.get("content", ""))
                parts.append(f"<|im_start|>assistant\n<think>\n{r}\n</think>\n\n{c}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n")
        return "".join(parts)


class _NoThinkTok:
    """Non-thinking template that drops reasoning_content."""

    def apply_chat_template(
        self, msgs: list[dict[str, str]], **_kwargs: object
    ) -> str:
        return "".join(str(m.get("content", "")) for m in msgs)


class _BrokenTok:
    def apply_chat_template(self, *_args: object, **_kwargs: object) -> str:
        raise RuntimeError("boom")


def test_probe_think_close_detects_qwen4_and_qwen38() -> None:
    q4 = probe_think_close(_Qwen4LikeTok())
    assert q4 == ThinkCloseSpec(delimiter="</think>", trims_reasoning=True)

    q38 = probe_think_close(_Qwen38LikeTok())
    assert q38 == ThinkCloseSpec(delimiter="\n</think>\n\n", trims_reasoning=False)


def test_probe_think_close_fallbacks() -> None:
    default = ThinkCloseSpec(delimiter=THINK_CLOSE, trims_reasoning=False)
    assert probe_think_close(None) == default
    assert probe_think_close(_NoThinkTok()) == default
    assert probe_think_close(_BrokenTok()) == default


def test_think_ceiling_whitespace_deferral() -> None:
    # Default (trims_reasoning=False): fires immediately at ceiling even on trailing newline.
    assert think_ceiling_hit("thinking\n", 2048, 2048) is True

    # trims_reasoning=True: defers while trailing char is whitespace, up to +8 tokens.
    assert think_ceiling_hit("thinking\n", 2048, 2048, trims_reasoning=True) is False
    assert think_ceiling_hit("thinking ", 2055, 2048, trims_reasoning=True) is False
    # Fires immediately as soon as a non-whitespace token lands.
    assert think_ceiling_hit("thinking\nok", 2049, 2048, trims_reasoning=True) is True
    # Hard cap after 8 deferred tokens prevents hanging on a whitespace loop.
    assert think_ceiling_hit("thinking\n\n\n", 2056, 2048, trims_reasoning=True) is True
    # Never fires once already closed.
    assert think_ceiling_hit("a</think>b", 2048, 2048, trims_reasoning=True) is False


def test_sync_stats_includes_rewind_prefill() -> None:
    eng = Engine()
    eng._scr_last = (0, 0)
    eng._scr_s = 0.0
    eng._rewind_last = (2048, 2.05)

    prompt_ids = list(range(10551))
    stats = eng._sync_stats(prompt_ids, common=10016)
    assert stats.prompt_tokens == (10551 - 10016) + 2048
    assert stats.cached_tokens == 10016 - 2048
    assert stats.prefill_s == 2.05

    prog: list[tuple[int, int]] = []
    wrapped = eng._progress_after_sync(lambda d, t: prog.append((d, t)))
    assert wrapped is not None
    wrapped(100, 500)
    assert prog == [(2148, 2548)]


def test_probe_think_close_on_cached_qwen4_tokenizer() -> None:
    """If the 4-bit Qwen4 snapshot is present locally, verify exact prefix reuse."""
    hub_root = os.path.expanduser(
        "~/.cache/huggingface/hub/models--rapid-mlx--Qwen4-35B-A3B-4bit-MTP/snapshots"
    )
    if not os.path.isdir(hub_root):
        return
    snaps = [os.path.join(hub_root, d) for d in os.listdir(hub_root)]
    snaps = [s for s in snaps if os.path.isfile(os.path.join(s, "chat_template.jinja"))]
    if not snaps:
        return
    from mlx_lm.utils import load_tokenizer

    tok = load_tokenizer(snaps[0])
    spec = probe_think_close(tok)
    assert spec == ThinkCloseSpec(delimiter="</think>", trims_reasoning=True)

    user = {"role": "user", "content": "hi"}
    p1 = tok.apply_chat_template([user], add_generation_prompt=True, enable_thinking=True)
    raw = "Let me think." + spec.delimiter + "I will run bash now."
    cache = p1 + tok.encode(raw, add_special_tokens=False)
    p2 = tok.apply_chat_template(
        [
            user,
            split_inline_reasoning({"role": "assistant", "content": raw}),
            {"role": "tool", "name": "bash", "content": "ok"},
        ],
        add_generation_prompt=True,
        enable_thinking=True,
    )
    assert p2[: len(cache)] == cache
