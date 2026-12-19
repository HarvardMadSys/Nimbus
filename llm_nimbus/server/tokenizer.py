"""The model's tokenizer and chat template, loaded from the files the engine uses,
without weights, and what a chat request renders through the template: its
variables, its tools, and its messages as the template expects them. The server
renders and tokenizes each chat prompt itself, since the policy needs its exact
length at arrival. It reads no reply: the engine's chat endpoint splits a reply
into its reasoning, its answer, and its tool calls, in the model's own format."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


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


class Tokenizer:
    """The model's tokenizer and chat template, loaded from its files; encoding runs
    off the event loop."""

    def __init__(self, model: str) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model)

    def chat_ids(
        self,
        messages: list[dict[str, Any]],
        kwargs: Mapping[str, Any] | None = None,
        tools: list[Any] | None = None,
    ) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            template_messages(messages),
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            **(kwargs or {}),
        )
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def text_ids(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])
