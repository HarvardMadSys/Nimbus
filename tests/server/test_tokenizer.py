"""What a chat request renders through the template: its tools as it sent them,
unless it forbids a call, and its messages as the templates expect them."""

from __future__ import annotations

import copy
import unittest
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from types import SimpleNamespace
from unittest import mock

import numpy as np
from tokenizers import (
    AddedToken,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)
from tokenizers import (
    Tokenizer as Backend,
)

from llm_nimbus.engines.sglang import prefix_hashes
from llm_nimbus.server.tokenizer import (
    Tokenizer,
    template_messages,
    template_tools,
)

END = "<|im_end|>"
TOOL = {
    "type": "function",
    "function": {"name": "read_file", "description": "Read.", "parameters": {}},
}
# An OpenAI client's history: a call's arguments as JSON text, null content beside.
HISTORY = [
    {"role": "user", "content": "Read main.py."},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "main.py"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "print('hello'"},
]


class Messages(unittest.TestCase):
    def test_a_calls_arguments_become_an_object_and_null_content_empty(self) -> None:
        """Qwen's template fails on arguments as text and GPT-OSS's on null
        content, so both take the shapes the templates expect; the client's own
        messages, which the provider receives, stay as sent."""
        sent = copy.deepcopy(HISTORY)
        rendered = template_messages(sent)
        self.assertEqual(rendered[1]["content"], "")
        self.assertEqual(
            rendered[1]["tool_calls"][0]["function"]["arguments"], {"path": "main.py"}
        )
        self.assertEqual(rendered[0], HISTORY[0])
        self.assertEqual(sent, HISTORY)

    def test_arguments_that_are_not_a_json_object_are_refused(self) -> None:
        for arguments in ('{"path": ', '["main.py"]'):
            with self.subTest(arguments=arguments):
                history = copy.deepcopy(HISTORY)
                history[1]["tool_calls"][0]["function"]["arguments"] = arguments
                with self.assertRaises((ValueError, TypeError)):
                    template_messages(history)


class Tools(unittest.TestCase):
    def test_the_tools_render_unless_the_request_forbids_a_call(self) -> None:
        self.assertEqual(template_tools({"tools": [TOOL]}), [TOOL])
        self.assertEqual(
            template_tools({"tools": [TOOL], "tool_choice": "auto"}), [TOOL]
        )
        self.assertIsNone(template_tools({"tools": [TOOL], "tool_choice": "none"}))
        self.assertIsNone(template_tools({}))


def tokenizer(
    budget=128 * 1024**2,
    *,
    markers=(END,),
    template=None,
    extra=None,
    pre=None,
    post=None,
    normalizer=None,
    precompute_hashes=True,
    **flags,
):
    """A real byte-level BPE with split UTF-8 characters and an NFC normalizer.
    The tiny vocabulary and the template stay offline."""
    from transformers import PreTrainedTokenizerFast

    vocab = {c: i for i, c in enumerate(pre_tokenizers.ByteLevel.alphabet())}
    vocab["ab"] = len(vocab)
    backend = Backend(models.BPE(vocab, [("a", "b")]))
    backend.normalizer = normalizers.NFC() if normalizer is None else normalizer
    backend.pre_tokenizer = pre or pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.add_special_tokens(
        [
            AddedToken(text, special=True, **{"normalized": False, **flags})
            for text in markers
        ]
    )
    if extra:
        backend.add_tokens(
            [AddedToken(extra, normalized=False) if isinstance(extra, str) else extra]
        )
    fast = PreTrainedTokenizerFast(tokenizer_object=backend)
    fast.eos_token = markers[0]
    fast.chat_template = template
    fast.backend_tokenizer.post_processor = post
    with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=fast):
        return Tokenizer(
            "offline", cache_bytes=budget, precompute_hashes=precompute_hashes
        )


class Incremental(unittest.TestCase):
    def check(self, tok, text):
        ids = tok.text_ids(text)
        expected = tok.tokenizer(text, add_special_tokens=False)["input_ids"]
        self.assertEqual(list(ids), expected)
        np.testing.assert_array_equal(ids.hashes, prefix_hashes(expected))
        self.assertIs(prefix_hashes(ids), ids.hashes)
        return ids

    def test_reuse_stops_before_rewritten_reasoning(self):
        tok = tokenizer()
        system = "schema" * 2000 + END
        prompt = system + "user" + END
        old = prompt + "<think>work</think>answer" + END
        new = prompt + "answer" + END + "new question" + END
        self.check(tok, old)
        # Check what actually reaches the encoder, including a second
        # conversation that shares only the system and tool declarations.
        full = tok.tokenizer
        tok.tokenizer = mock.Mock(wraps=full)
        for text, cut in [(new, prompt), (system + "other user" + END, system)]:
            tok.tokenizer.apply_chat_template.return_value = text
            ids = tok.chat_ids(HISTORY, tools=[TOOL])
            self.assertEqual(tok.tokenizer.call_args.args, (text[len(cut) :],))
            expected = full(text, add_special_tokens=False)["input_ids"]
            self.assertEqual(ids, expected)
            np.testing.assert_array_equal(ids.hashes, prefix_hashes(expected))

    def test_assistant_boundary_even_with_a_reserved_end_token(self):
        assistant = "<|assistant|>"
        template = {
            "default": "{{ messages[0].content }}<|{{ 'assistant' }}|><think>",
            "unused": END,
        }
        for markers in [(assistant,), (END, assistant)]:
            with self.subTest(markers=markers):
                tok = tokenizer(markers=markers, template=template)
                prefix = "问题 👀" + assistant
                tok.chat_ids([{"role": "user", "content": "问题 👀"}])
                self.assertEqual(tok.cache.keys, [prefix.encode()])
                full = tok.tokenizer
                tok.tokenizer = mock.Mock(wraps=full)
                suffix = "answer<|user|>next" + assistant
                self.check(tok, prefix + suffix)
                self.assertEqual(tok.tokenizer.call_args_list[0].args, (suffix,))

    def test_discovery_skips_unsafe_and_overlapping_markers(self):
        reserved, marker = "[stop[", "]go]"
        tok = tokenizer(
            markers=(reserved, marker),
            extra="x[",
            template="{{ messages[0].content }}[stop[]go]next",
            post=processors.TemplateProcessing(single="$A"),
        )
        self.assertEqual(tok.boundary.text, marker)
        # rfind sees the second "]go]" but the tokenizer matched the first.
        collision = "user]go]go]"
        self.check(tok, collision)
        self.assertFalse(tok.cache.entries)
        self.check(tok, collision + "more" + marker)
        self.check(tok, "user" + marker)
        self.assertEqual(tok.cache.keys, [b"user]go]"])

    def test_eos_fallback_only_with_a_safe_backend(self):
        marker = "<utterance>"
        tok = tokenizer(markers=(marker,), normalizer=normalizers.Sequence([]))
        self.check(tok, "a" + marker)
        self.assertEqual(tok.cache.keys, [b"a<utterance>"])
        tok = tokenizer(
            markers=(marker,),
            normalizer=normalizers.Sequence([normalizers.Lowercase()]),
        )
        self.assertIsNone(tok.cache)
        tok = tokenizer(template="{{ raise_exception('need tools') }}")
        self.assertIsNone(tok.cache)

    def test_a_combining_mark_can_change_the_following_word_boundary(self):
        word = AddedToken("foo", single_word=True, normalized=False)
        for marker in ("X\u0301", "X\u203f", "X\u200c", "X_"):
            with self.subTest(marker=marker):
                tok = tokenizer(markers=(marker,), extra=word)
                self.assertIsNone(tok.cache)
                self.check(tok, marker)
                self.check(tok, marker + "foo" + marker)

    def test_nfc_can_change_a_token_far_before_the_append(self):
        tok = tokenizer()
        prefix = "first" + END
        old = prefix + "a" + "\u0327" * 347
        before = self.check(tok, old + END)
        after = self.check(tok, old + "\u0301" + END)
        self.assertNotEqual(before[:-128], after[: len(before) - 128])
        for text in ("", "   ", "no delimiter", END, END * 2, "before<|im_en"):
            self.check(tok, text)

    def test_appends_and_compact_arrays(self):
        tok = tokenizer()
        text = "系统" + END
        for i in range(50):
            text += f"工具 {i} 👩‍💻 é  \r\n" + ("ab" * 10) + END
            ids = self.check(tok, text + "\nassistant")
            self.assertEqual(tok.cache.keys, [text.encode()])
        self.assertEqual(ids.tokens.itemsize, 4)
        self.assertEqual(ids.hashes.itemsize, 8)
        self.assertFalse(ids.tokens.flags.writeable)
        self.assertFalse(ids.hashes.flags.writeable)
        self.assertIsInstance(ids[0], int)
        self.assertEqual(ids[:2], list(ids)[:2])
        np.testing.assert_array_equal(np.asarray(ids, dtype=np.int64), list(ids))
        np.testing.assert_array_equal(
            prefix_hashes(ids, 99), prefix_hashes(list(ids), 99)
        )

    def test_unsafe_delimiters_and_position_sensitive_splits_disable_reuse(self):
        for options in (
            {"budget": 0},
            {"markers": ("<|assistant|>",), "extra": "<|assistant|>_more"},
            {"post": processors.TemplateProcessing(single="$A $A")},
            {"extra": END + "_more"},
            {"extra": "a" + END + "b"},
            {"extra": "x<|im_"},
            {"rstrip": True},
            {"lstrip": True},
            {"normalized": True},
            {"single_word": True},
            {"pre": pre_tokenizers.Metaspace()},
        ):
            with self.subTest(options=options):
                tok = tokenizer(**options)
                self.assertIsNone(tok.cache)
                self.check(tok, "a" + END)
                self.check(tok, "a" + END + "_more")

    def test_an_engine_without_the_mirror_reuses_only_tokens(self):
        tok = tokenizer(precompute_hashes=False)
        tok.text_ids("👀" + END)
        text = "👀" + END + "more" + END
        with mock.patch("llm_nimbus.server.tokenizer.prefix_hashes") as hash_fn:
            ids = tok.text_ids(text)
            hash_fn.assert_not_called()
        self.assertIsNone(ids.hashes)
        expected = tok.tokenizer(text, add_special_tokens=False)["input_ids"]
        self.assertEqual(ids, expected)
        np.testing.assert_array_equal(prefix_hashes(ids), prefix_hashes(expected))

    def test_a_late_prefix_and_two_branches(self):
        tok = tokenizer()
        prefix = "user" + END
        left, right = prefix + "one" + END, prefix + "two" + END
        self.check(tok, left)
        self.check(tok, prefix)  # A shorter request finishes after a longer one.
        self.assertEqual(tok.cache.keys, [left.encode()])
        self.check(tok, right)
        self.assertEqual(tok.cache.keys, [left.encode(), right.encode()])
        for text in (left, right):
            key = text.encode()
            self.assertEqual(tok.cache.match(key)[0], len(key))

    def test_an_append_frees_its_prefix_before_evicting_other_chats(self):
        tok = tokenizer()
        cache = tok.cache
        other = "x" + END + "y" + END
        prefix = "z" + END
        longer = prefix + "w" + END
        self.check(tok, other)
        cache.budget = cache.used * 2  # Just enough for both two-message chats.
        self.check(tok, prefix)
        self.check(tok, longer)
        self.assertEqual(cache.keys, [other.encode(), longer.encode()])
        self.assertEqual(cache.used, cache.budget)

    def test_eviction_and_oversized_entries(self):
        tok = tokenizer()
        cache = tok.cache
        self.assertEqual(cache.budget, 128 * 1024**2)
        keys = [ch * 200 + END for ch in "xyz"]
        self.check(tok, keys[0])
        cache.budget = cache.used * 2
        for i in (1, 0, 2):
            self.check(tok, keys[i])
        self.check(tok, keys[0] + "too large" * 1000 + END)
        self.assertEqual(cache.keys, [keys[0].encode(), keys[2].encode()])
        self.assertLessEqual(cache.used, cache.budget)

    def test_concurrent_branches_and_eviction(self):
        tok = tokenizer(16 * 1024)
        prompts = [
            "shared" + END + str(i % 5) + END + ("上海😀" + END) * (i % 20)
            for i in range(160)
        ]
        with ThreadPoolExecutor(max_workers=8) as threads:
            list(threads.map(lambda text: self.check(tok, text), prompts))
        cache = tok.cache
        self.assertLessEqual(cache.used, cache.budget)
        self.assertEqual(cache.used, sum(cost for _, _, cost in cache.entries.values()))
        self.assertEqual(cache.keys, sorted(cache.entries))
        for left, right in pairwise(cache.keys):
            self.assertFalse(right.startswith(left))


class NativeSegments(unittest.TestCase):
    """A tiny segment tokenizer merges 'ab' and recognizes END only as control
    text. Neither property survives flattening segments into one string."""

    @staticmethod
    def encode(text, *, allow_special):
        if text == END and allow_special:
            return [1]
        if text == "ab":
            return [2]
        return list(text.encode())

    def tokenizer(self, **options):
        native = mock.Mock()
        native.tokenize_segment.side_effect = self.encode
        with mock.patch(
            "llm_nimbus.server.tokenizer.load_tokenizer",
            return_value=(native, mock.Mock()),
        ):
            return Tokenizer("served-name", factory="local:load", **options)

    def check(self, tok, *parts):
        tok.render_segments.return_value = [
            SimpleNamespace(text=s, allow_special=mode) for s, mode in parts
        ]
        ids = tok.chat_ids(HISTORY, {"preserve_thinking": False}, [TOOL])
        expected = [t for s, mode in parts for t in self.encode(s, allow_special=mode)]
        self.assertEqual(ids, expected)
        if tok.precompute_hashes:
            np.testing.assert_array_equal(ids.hashes, prefix_hashes(expected))
        else:
            self.assertIsNone(ids.hashes)
        return ids

    def test_reuse_only_through_identical_segments_and_modes(self):
        tok = self.tokenizer()
        first = ("问题 👩‍💻\x00", False)
        self.check(tok, first, (END, True), ("ab", False))
        tok.render_segments.assert_called_once_with(
            HISTORY, tools=[TOOL], add_generation_prompt=True, preserve_thinking=False
        )
        encode = tok.tokenizer.tokenize_segment
        encode.reset_mock()
        self.check(tok, first, (END, True), ("a", False), ("b", False))
        self.assertEqual(
            encode.call_args_list,
            [mock.call("a", allow_special=False), mock.call("b", allow_special=False)],
        )
        encode.reset_mock()
        self.check(tok, first, (END, False), ("ab", False))
        self.assertEqual(encode.call_args_list[0], mock.call(END, allow_special=False))
        encode.reset_mock()
        self.check(tok, first, (END, True))
        encode.assert_not_called()
        self.assertLessEqual(tok.cache.used, tok.cache.budget)

    def test_native_encoding_without_reuse_or_hashes(self):
        for options in (
            {"cache_bytes": 0},
            {"cache_bytes": 1},
            {"precompute_hashes": False},
        ):
            tok = self.tokenizer(**options)
            for _ in range(2):
                self.check(tok, (END, False), (END, True))
            if tok.precompute_hashes:
                self.assertFalse(tok.cache and tok.cache.entries)
            tok.tokenizer.return_value = {"input_ids": [42]}
            self.assertEqual(tok.text_ids(END), [42])

    def test_invalid_native_message(self):
        tok = self.tokenizer()
        with self.assertRaisesRegex(ValueError, "allow_special"):
            self.check(tok, (END, "false"))
        tok.render_segments.side_effect = KeyError("role")
        with self.assertRaisesRegex(ValueError, "role"):
            tok.chat_ids([{"content": "missing role"}])

    def test_full_native_encoding_owns_the_original_arguments(self):
        native = mock.Mock()
        native.apply_chat_template.return_value = [1, 2, 3]
        with mock.patch("llm_nimbus.server.tokenizer.import_module") as load:
            load.return_value.build.return_value = native, None
            tok = Tokenizer("served-name", factory="local:build")
            load.assert_called_once_with("local")
            load.return_value.build.assert_called_once_with("served-name")
        self.assertIsNone(tok.cache)
        ids = tok.chat_ids(HISTORY, tools=[TOOL])
        self.assertEqual(ids, [1, 2, 3])
        np.testing.assert_array_equal(ids.hashes, prefix_hashes([1, 2, 3]))
        native.apply_chat_template.assert_called_once_with(
            HISTORY,
            tools=[TOOL],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        for invalid in ([[1, 2]], [1, 2.5], [1, -1], [2**32], {"input_ids": [1]}):
            native.apply_chat_template.return_value = invalid
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "token IDs"),
            ):
                tok.chat_ids(HISTORY)
        native.apply_chat_template.reset_mock()
        with self.assertRaisesRegex(ValueError, "encoding options"):
            tok.chat_ids(HISTORY, {"truncation": True, "max_length": 1})
        native.apply_chat_template.assert_not_called()

    def test_only_an_explicit_factory_loads_code(self):
        for factory in ("local", "local:", ":build", "local:build()"):
            with self.assertRaisesRegex(ValueError, "module:function"):
                Tokenizer("model", factory=factory)
        with mock.patch("transformers.AutoTokenizer.from_pretrained") as auto:
            Tokenizer("local", cache_bytes=0)
            auto.assert_called_once_with("local", trust_remote_code=False)


if __name__ == "__main__":
    unittest.main()
