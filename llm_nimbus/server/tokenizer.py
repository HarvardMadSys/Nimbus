"""The model's tokenizer and chat template, loaded from the files the engine uses,
without weights, and what a chat request renders through the template: its
variables, its tools, and its messages as the template expects them. The server
renders and tokenizes each chat prompt itself, since the policy needs its exact
length at arrival. It reads no reply: the engine's chat endpoint splits a reply
into its reasoning, its answer, and its tool calls, in the model's own format."""

from __future__ import annotations

import json
import sys
from bisect import bisect_left, insort
from collections import OrderedDict
from collections.abc import Callable, Mapping
from importlib import import_module
from string import punctuation
from threading import Lock
from typing import Any, NamedTuple

import numpy as np

from llm_nimbus.engines.sglang import HASH_SEED, PromptIds, prefix_hashes


def template_kwargs(body: Mapping[str, Any]) -> dict[str, Any]:
    """The template variables a chat request sets: its chat_template_kwargs, as
    SGLang and vLLM take them, such as Qwen's enable_thinking, and OpenAI's
    reasoning_effort. A chat_template_kwargs that is not an object raises
    TypeError."""
    kwargs = body.get("chat_template_kwargs") or {}
    if not isinstance(kwargs, dict):
        raise TypeError("chat_template_kwargs must be an object")
    effort = body.get("reasoning_effort")
    return kwargs if effort is None else {"reasoning_effort": effort, **kwargs}


def template_tools(body: Mapping[str, Any]) -> list[Any] | None:
    """The tools a chat request's template renders, and its reply may call, as the
    client sent them: none when the request has none, or with tool_choice none,
    which forbids a call. The engine's adapter says how its chat endpoint hands
    them to the template (Engine.rendered_tools)."""
    tools = body.get("tools")
    if not tools or body.get("tool_choice") == "none":
        return None
    return list(tools)


def described(tool: Any) -> Any:
    """A tool with a description: one without, which OpenAI's schema allows, gets
    an empty one, since GPT-OSS's template writes every tool's."""
    function = tool.get("function") if isinstance(tool, dict) else None
    if isinstance(function, dict) and function.get("description") is None:
        return {**tool, "function": {**function, "description": ""}}
    return tool


def template_messages(messages: list[Any]) -> list[Any]:
    """A chat request's messages as the templates expect them. OpenAI clients send
    a tool call's arguments as a JSON string and null content beside tool calls,
    which Qwen's and GPT-OSS's templates fail on, so each call's arguments are read
    into an object and null content becomes empty, as an engine's chat endpoint
    does. Arguments that are not JSON raise ValueError, and JSON that is not an
    object TypeError."""
    out = []
    for message in messages:
        if not isinstance(message, dict):
            out.append(message)
            continue
        message = dict(message)
        if message.get("content") is None:
            message["content"] = ""
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            message["tool_calls"] = [call_arguments(call) for call in calls]
        out.append(message)
    return out


def call_arguments(call: Any) -> Any:
    """A tool call with its arguments read from JSON text into an object."""
    if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
        return call
    arguments = call["function"].get("arguments")
    if not isinstance(arguments, str):
        return call
    try:
        parsed = json.loads(arguments) if arguments.strip() else {}
    except ValueError as error:
        raise ValueError(f"tool call arguments are not JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise TypeError("tool call arguments must be a JSON object")
    return {**call, "function": {**call["function"], "arguments": parsed}}


class Boundary(NamedTuple):
    text: str
    raw: bytes
    token_id: int
    overlaps: tuple[bytes, ...]


def message_boundary(tokenizer: Any) -> Boundary | None:
    """A literal delimiter isolated before normalization and pre-tokenization.
    A longer added token spanning the cut could change how it was matched."""
    from jinja2 import TemplateError
    from tokenizers import models, normalizers, pre_tokenizers, processors

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not tokenizer.is_fast:
        return None
    normalizer, post = backend.normalizer, backend.post_processor
    if isinstance(normalizer, normalizers.Sequence) and len(normalizer) == 0:
        normalizer = None
    # Turning off special tokens alone does not make a template an identity:
    # e.g. "$A $A" duplicates the input. Accept only the exact passthrough.
    if isinstance(post, processors.TemplateProcessing):
        if (
            post.__getstate__()
            != processors.TemplateProcessing(single="$A").__getstate__()
        ):
            return None
    elif not isinstance(post, (processors.ByteLevel, type(None))):
        return None
    if (
        not isinstance(backend.model, models.BPE)
        or backend.model.dropout
        or not isinstance(normalizer, (normalizers.NFC, type(None)))
        or getattr(tokenizer, "split_special_tokens", False)
        or getattr(backend, "encode_special_tokens", False)
    ):
        return None
    # A pre-tokenizer such as Metaspace can treat a standalone suffix
    # differently at offset zero. Only split each isolated span locally.
    pre = backend.pre_tokenizer
    parts = pre if isinstance(pre, pre_tokenizers.Sequence) else [pre]
    if not all(
        isinstance(p, (pre_tokenizers.Split, pre_tokenizers.ByteLevel)) for p in parts
    ):
        return None
    # Probe the rendered template, not the model name or the Jinja source.
    # The probe only orders candidates. Isolation must hold for every input.
    tokens = tokenizer.added_tokens_decoder
    candidates = []
    if getattr(tokenizer, "chat_template", None):
        try:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": "Hi"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            tail = prompt.rpartition("Hi")[2]
            candidates = tokenizer(tail, add_special_tokens=False)["input_ids"]
        except (TemplateError, TypeError, ValueError, KeyError, IndexError):
            return None
    for index in dict.fromkeys([*candidates, tokenizer.eos_token_id]):
        token = tokens.get(index)
        if token is None or not token.special or token.normalized:
            continue
        if token.single_word or token.lstrip or token.rstrip:
            continue
        text = token.content
        # An adjacent single_word token must see the same word boundary
        # as at the start of a suffix, even under Rust's Unicode rules.
        if not text or text[-1] not in punctuation or text[-1] == "_":
            continue
        prefixes = tuple(text[:i] for i in range(1, len(text)))
        if any(
            text in other.content or other.content.endswith(prefixes)
            for i, other in tokens.items()
            if i != index
        ):
            continue
        # "aba" appears twice in "ababa". rfind would select the second
        # while the tokenizer consumes the first. Never cache such a key.
        overlaps = tuple(
            (text + text[len(p) :]).encode() for p in prefixes if text.endswith(p)
        )
        return Boundary(text, text.encode(), index, overlaps)
    return None


def shared_end(text: bytes, old: bytes, marker: bytes) -> int:
    """Last complete marker in the common prefix. A new user turn can
    rewrite earlier reasoning, so the last message need not still match."""
    if text.startswith(old):
        return len(old)
    lo, hi = 0, min(len(text), len(old))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if text.startswith(old[lo:mid], lo):
            lo = mid
        else:
            hi = mid - 1
    pos = old.rfind(marker, 0, lo)
    return 0 if pos < 0 else pos + len(marker)


class PromptCache:
    """Recent rendered prompts, ordered by recency for eviction and by text
    for lookup. One of the two lexical neighbors has the longest common
    prefix. Keep only text through a complete delimiter, in UTF-8 so one
    emoji in a long ASCII prompt doesn't quadruple its stored size."""

    def __init__(self, marker: bytes, budget: int) -> None:
        self.marker = marker
        self.budget = budget
        self.used = 0
        self.lock = Lock()
        self.keys: list[bytes] = []
        self.entries: OrderedDict[bytes, tuple[PromptIds, np.ndarray, int]] = (
            OrderedDict()
        )

    def match(self, text: bytes) -> tuple[int, PromptIds | None, np.ndarray]:
        """Return the byte cut, the cached prompt and the token offsets just
        past each shared boundary. A segment can contain any number of IDs."""
        with self.lock:
            i = bisect_left(self.keys, text)
            neighbors = [
                (key, self.entries[key]) for key in self.keys[max(0, i - 1) : i + 1]
            ]
        best, match = 0, None
        for key, entry in neighbors:
            cut = shared_end(text, key, self.marker)
            if cut > best:
                best, match = cut, (key, entry)
        if match is None:
            return 0, None, np.empty(0, dtype=np.intp)
        key, (ids, ends, _) = match
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
        # Count back from the end, so an append scans no history.
        shared = len(ends) - key.count(self.marker, best)
        return best, ids, ends[:shared]

    def remember(self, text: bytes, ids: PromptIds, ends: np.ndarray) -> None:
        size = (
            sys.getsizeof(text) + sys.getsizeof(ids.tokens) + sys.getsizeof(ids.hashes)
        )
        if size > self.budget:
            return
        if not len(ends) or len(ends) != text.count(self.marker):
            return
        size += ends.nbytes + 512  # Boundary array and per-entry bookkeeping.
        if size > self.budget:
            return
        with self.lock:
            # A longer key covers every boundary of a shorter one. Keep
            # only the longer key, whichever worker finishes first. In this
            # order only an immediate neighbor can cover or be covered.
            i = bisect_left(self.keys, text)
            if i < len(self.keys) and self.keys[i].startswith(text):
                self.entries.move_to_end(self.keys[i])
                return
            if i and text.startswith(self.keys[i - 1]):
                _, _, cost = self.entries.pop(self.keys.pop(i - 1))
                self.used -= cost
            # Bound sorted list shifts even with many tiny prompts.
            while self.used + size > self.budget or len(self.keys) >= 4096:
                key, (_, _, cost) = self.entries.popitem(last=False)
                self.keys.pop(bisect_left(self.keys, key))
                self.used -= cost
            insort(self.keys, text)
            self.entries[text] = ids, ends, size
            self.used += size


# A byte that UTF-8 cannot contain, even in a literal control-token spelling.
SEGMENT_END = b"\xff"


def load_tokenizer(
    model: str, factory: str | None = None
) -> tuple[Any, Callable | None]:
    """A trusted factory supplies the tokenizer and optionally a segment
    renderer. No model profile or request can select executable code."""
    if factory is not None:
        module, _, name = factory.partition(":")
        if not module or not name.isidentifier():
            raise ValueError("--tokenizer-factory expects module:function")
        tokenizer, render = getattr(import_module(module), name)(model)
        if render is not None and not (
            callable(render) and callable(getattr(tokenizer, "tokenize_segment", None))
        ):
            raise TypeError("segment rendering needs a renderer and tokenize_segment")
        return tokenizer, render

    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, trust_remote_code=False), None


class Tokenizer:
    """The model's tokenizer and chat template, loaded from its files; encoding runs
    off the event loop."""

    def __init__(
        self,
        model: str,
        *,
        cache_bytes: int = 128 * 1024**2,
        precompute_hashes: bool = True,
        factory: str | None = None,
    ) -> None:
        self.tokenizer, self.render_segments = load_tokenizer(model, factory)
        self.native = factory is not None
        self.precompute_hashes = precompute_hashes
        self.boundary = None
        self.cache = None
        if cache_bytes > 0:
            if self.render_segments is not None:
                self.cache = PromptCache(SEGMENT_END, cache_bytes)
            elif not self.native and (boundary := message_boundary(self.tokenizer)):
                self.boundary = boundary
                self.cache = PromptCache(boundary.raw, cache_bytes)

    def chat_ids(
        self,
        messages: list[dict[str, Any]],
        kwargs: Mapping[str, Any] | None = None,
        tools: list[Any] | None = None,
    ) -> PromptIds:
        if not self.native:
            text = self.tokenizer.apply_chat_template(
                template_messages(messages),
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                **(kwargs or {}),
            )
            return self.text_ids(text)

        # The provider owns message normalization, including tool arguments.
        try:
            if self.render_segments is not None:
                segments = self.render_segments(
                    messages, tools=tools, add_generation_prompt=True, **(kwargs or {})
                )
                return self._segment_ids(segments)
            if kwargs and kwargs.keys() & {
                "truncation",
                "padding",
                "max_length",
                "return_tensors",
                "tokenizer_kwargs",
            }:
                raise ValueError("chat template variables cannot set encoding options")
            ids = self.tokenizer.apply_chat_template(
                messages,
                tools=tools,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
                **(kwargs or {}),
            )
            return self._assemble(ids)
        except (KeyError, AttributeError, IndexError) as error:
            # A native renderer may index message and tool fields directly.
            raise ValueError(f"invalid chat message: {error}") from error

    def _segment_ids(self, segments: list[Any]) -> PromptIds:
        if any(not isinstance(s.allow_special, bool) for s in segments):
            raise ValueError("each segment needs a boolean allow_special")
        cache = self.cache
        old = None
        count = start = 0
        ends = np.empty(len(segments), dtype=np.intp)
        if cache:
            # Preserve both segmentation and literal vs control mode.
            key = b"".join(
                (b"\x01" if s.allow_special else b"\x00")
                + s.text.encode()
                + SEGMENT_END
                for s in segments
            )
            _, old, shared = cache.match(key)
            start = len(shared)
            if start:
                count = int(shared[-1])
                ends[:start] = shared
        suffix = []
        for i in range(start, len(segments)):
            s = segments[i]
            suffix.extend(
                self.tokenizer.tokenize_segment(s.text, allow_special=s.allow_special)
            )
            ends[i] = count + len(suffix)
        ids = self._assemble(suffix, old, count)
        if cache:
            cache.remember(key, ids, ends)
        return ids

    def text_ids(self, text: str) -> PromptIds:
        cache, boundary = self.cache, self.boundary
        old = key = None
        count = 0
        if cache and boundary and (end := text.rfind(boundary.text)) >= 0:
            stop = end + len(boundary.text)
            key = text[:stop].encode()
            cut, old, shared = cache.match(key)
            if old is not None:
                text = key[cut:].decode() + text[stop:]
                count = int(shared[-1])
        suffix = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        ids = self._assemble(suffix, old, count)
        if key is not None and not any(pair in key for pair in boundary.overlaps):
            ends = np.flatnonzero(ids.tokens == boundary.token_id) + 1
            cache.remember(key, ids, ends)
        return ids

    def _assemble(
        self, suffix: list[int], old: PromptIds | None = None, count: int = 0
    ) -> PromptIds:
        if self.native:
            # Validate before narrowing, without a Python loop over long prompts.
            values = np.asarray(suffix)
            if (
                not isinstance(suffix, list)
                or values.ndim != 1
                or (values.size and values.dtype.kind not in "iu")
                or values.min(initial=0) < 0
                or values.max(initial=0) >= 2**32
            ):
                raise ValueError(
                    "native encoding must return a flat list of uint32 token IDs"
                )
            tokens = values.astype(np.uint32, copy=False)
        else:
            tokens = np.asarray(suffix, dtype=np.uint32)
        hashes = None
        if self.precompute_hashes:
            previous = old.hashes if old is not None else None
            seed = (
                int(previous[count - 1])
                if previous is not None and count
                else HASH_SEED
            )
            hashes = prefix_hashes(tokens, seed)
            if previous is not None:
                hashes = np.concatenate((previous[:count], hashes))
        if old is not None:
            tokens = np.concatenate((old.tokens[:count], tokens))
        return PromptIds(tokens, hashes)
