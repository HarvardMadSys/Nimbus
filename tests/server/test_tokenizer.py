"""What a chat request renders through the template: its tools as it sent them,
unless it forbids a call, and its messages as the templates expect them."""

from __future__ import annotations

import copy
import unittest

from llm_nimbus.server.tokenizer import template_messages, template_tools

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


if __name__ == "__main__":
    unittest.main()
